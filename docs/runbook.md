# Operations runbook

## Service and rollback

The preferred health screen checks `/readyz`, then runs an authenticated request with a synthetic picture and a negative authentication check. Start with HTTP count, p95 latency, 5xx share and model version. The application writes one JSON request event per line to stdout. The built-in Cloud Run request metrics can show latency, 4xx/5xx and volume. Compare runtime spend through Cloud Billing, set a budget alert and keep the demo at min instances 0 and max instances 2. For model quality rerun labeled evaluations and compare sensitivity and average precision under the documented threshold.

To repeat the local rollback after training, run `python scripts/verify_local.py`. It starts the selected model on a staging port, verifies the previous model on a separate production port, replaces it with the selected model, then returns to the previous model and tests it again. The measured time includes service restart and smoke checks. To calculate request counts, server error rate and server-side p95 from the rehearsal, run `python scripts/summarize_logs.py artifacts/prod-promoted.log`.

For Compose, copy `.env.example` to `.env` and use different keys in each environment. Build the current release into the local Docker image and set `XRAY_STAGING_IMAGE` and `XRAY_PROD_IMAGE` to image tags or digests as appropriate. Use `docker compose -f compose.demo.yml up -d`. To revert production, assign the previous image digest to `XRAY_PROD_IMAGE`, run `docker compose -f compose.demo.yml up -d production` and smoke test port 8082.

## GitHub Actions and Cloud Run

For the default GitHub flow, pushing to `main` runs tests and Docker smoke checks, then publishes the exact tested Linux image to GHCR using `GITHUB_TOKEN`. Pull requests build and test with a synthetic image. In the GitHub package settings, set package visibility to public if reviewers should pull without authenticating.

Cloud is opt-in. Create or provision two private Cloud Run services, an Artifact Registry Docker repository, Secret Manager entries containing distinct keys, and a Workload Identity Federation provider restricted to the intended repo/ref. Configure repository variable `ENABLE_CLOUD=true` for staging and `ENABLE_PRODUCTION=true` when production is ready. Configure staging and production GitHub Environments and use required review for production if available.

| Environment variable | Value |
| --- | --- |
| `GCP_PROJECT`, `GCP_REGION` | Cloud project and region |
| `GAR_REPO` | Artifact Registry Docker repo in staging |
| `GCP_WIF_PROVIDER`, `GCP_DEPLOY_SA` | Full Workload Identity provider resource name and deploy service account email |
| `XRAY_SERVICE`, `XRAY_RUNTIME_SA` | Cloud Run service name and runtime service account email per environment |
| `XRAY_SECRET_NAME`, `XRAY_SECRET_VERSION` | API key secret name and pinned numeric version |
| `XRAY_SMOKE_SA` | Service account whose short-lived ID token invokes the private service |

The runtime service account reads the environment's API key secret. The deploy account needs only the required Cloud Run deploy permission, act-as on the selected runtime identity, access to read that smoke key, and permission to mint an OIDC token for the designated smoke identity. The staging deploy account also writes to the Artifact Registry repo. The smoke identity needs Cloud Run Invoker on the service. Set the binding at service level before running CI or grant it at project level only for an isolated demo project. The deployment script uses the base service URL as the audience even while testing a revision tag.

For a service with stable traffic, the workflow deploys a tagged candidate revision without traffic, smoke tests it, then raises traffic to 100%. A failing post-promotion smoke test restores the previous traffic allocation. Bootstrap has no prior revision. Record the known-good revision and artifact digest once the first rollout passes. To roll back manually:

```bash
gcloud run services update-traffic "$XRAY_SERVICE" --region "$GCP_REGION" \
  --project "$GCP_PROJECT" --to-revisions "$KNOWN_GOOD_REVISION=100"
```

Smoke test and confirm the reported model version. Cloud Run traffic is authoritative. Update the MLflow alias manually after an approved deployment or rollback if using the local registry as an operational record.

[Cloud Run revisions and rollback](https://docs.cloud.google.com/run/docs/rollouts-rollbacks-traffic-migration) · [Cloud Run service authentication](https://docs.cloud.google.com/run/docs/authenticating/service-to-service) · [Workload Identity Federation](https://docs.cloud.google.com/iam/docs/workload-identity-federation-with-deployment-pipelines)
