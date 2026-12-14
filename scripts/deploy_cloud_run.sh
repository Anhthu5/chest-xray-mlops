#!/usr/bin/env bash
set -euo pipefail

image="${1:?provide an Artifact Registry image by digest}"
[[ "$image" =~ @sha256:[0-9a-f]{64}$ ]] || { echo "An immutable image digest is required." >&2; exit 1; }
: "${GCP_PROJECT:?}" "${GCP_REGION:?}" "${XRAY_SERVICE:?}" "${XRAY_SECRET_NAME:?}"
: "${XRAY_RUNTIME_SA:?}" "${XRAY_SMOKE_SA:?}" "${XRAY_SECRET_VERSION:?}"
[[ "$XRAY_SECRET_VERSION" =~ ^[0-9]+$ ]] || { echo "Pin a numeric secret version." >&2; exit 1; }

scope=(--project "$GCP_PROJECT" --region "$GCP_REGION")
read_service() {
  gcloud run services describe "$XRAY_SERVICE" "${scope[@]}" --format=json
}
resolve_traffic() {
  jq -r '[.status.traffic[] | select(.percent > 0) | "\(.revisionName)=\(.percent)"] | join(",")'
}

previous=""
deployment_flags=()
existing="$(gcloud run services list "${scope[@]}" --format='value(metadata.name)')"
if grep -Fxq "$XRAY_SERVICE" <<< "$existing"; then
  previous="$(read_service | resolve_traffic)"
  test -n "$previous"
  deployment_flags=(--no-traffic)
fi
revision_seed="${GITHUB_SHA:-manual000}"
tag="candidate-${revision_seed:0:8}"
gcloud run deploy "$XRAY_SERVICE" "${scope[@]}" --image="$image" --tag="$tag" \
  --no-allow-unauthenticated --port=8080 --service-account="$XRAY_RUNTIME_SA" \
  --set-secrets="XRAY_API_KEY=$XRAY_SECRET_NAME:$XRAY_SECRET_VERSION" \
  --set-env-vars=XRAY_THREADS=2 --cpu=2 --memory=512Mi --min=0 --max=2 \
  --concurrency=4 --timeout=30 --quiet "${deployment_flags[@]}"

description="$(read_service)"
service_url="$(jq -er '.status.url' <<< "$description")"
candidate_url="$(jq -er --arg tag "$tag" '.status.traffic[] | select(.tag==$tag) | .url' <<< "$description")"
candidate="$(jq -er --arg tag "$tag" '.status.traffic[] | select(.tag==$tag) | .revisionName' <<< "$description")"
expected="$(jq -er .model_version release/manifest.json)"
XRAY_ID_TOKEN="$(gcloud auth print-identity-token --impersonate-service-account="$XRAY_SMOKE_SA" --audiences="$service_url")"
XRAY_API_KEY="$(gcloud secrets versions access "$XRAY_SECRET_VERSION" --secret="$XRAY_SECRET_NAME" --project="$GCP_PROJECT")"
echo "::add-mask::$XRAY_ID_TOKEN"
echo "::add-mask::$XRAY_API_KEY"
export XRAY_ID_TOKEN XRAY_API_KEY

python scripts/smoke.py "$candidate_url" --expect-model "$expected"
gcloud run services update-traffic "$XRAY_SERVICE" "${scope[@]}" --to-revisions="$candidate=100" --quiet
if ! python scripts/smoke.py "$service_url" --expect-model "$expected"; then
  if [[ -n "$previous" ]]; then
    gcloud run services update-traffic "$XRAY_SERVICE" "${scope[@]}" --to-revisions="$previous" --quiet
    echo "Restored prior traffic allocation: $previous" >&2
  fi
  exit 1
fi
echo "Serving $candidate using $image"
