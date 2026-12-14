# Chest X-Ray Inference & MLOps Pipeline

[![CI/CD](https://github.com/Anhthu5/chest-xray-mlops/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/Anhthu5/chest-xray-mlops/actions/workflows/ci-cd.yml)

[Source repository](https://github.com/Anhthu5/chest-xray-mlops) · [Workflow runs](https://github.com/Anhthu5/chest-xray-mlops/actions) · [Download tested image](https://github.com/Anhthu5/chest-xray-mlops/releases/latest)

A CPU inference service for a ResNet18 classifier trained on public PneumoniaMNIST. The repo includes a trained ONNX release, reproducible training, MLflow registry lineage, DVC dataset tracking, a FastAPI service, and GitHub Actions to test and release the Linux image. The classifier is an educational demo.

## Review in five minutes

1. Open [measured results](docs/results.json), the [model card](docs/model-card.md) and the [local rollback report](docs/local-verification.json).
2. Run the API from the checked-in [ONNX release bundle](release/). Training and data downloads are optional for reviewers.
3. Inspect the [CI/CD workflow](.github/workflows/ci-cd.yml) and the [deployment runbook](docs/runbook.md).

See [verification and practical limits](docs/verification.md) for what was executed locally and what requires GitHub or GCP.

**Measured locally:** test AUROC **0.9725** on 624 images. Warm CPU HTTP p95 **21.0 ms** over 300 sequential requests. In a separate tensor-to-logits benchmark, p95 was **35.6 ms** with PyTorch and **12.3 ms** with ONNX Runtime on the same CPU and thread limit. The local service rehearsal restored the previous version and passed its smoke check in **1.6 s**. These measurements describe the Windows test machine.

| Evidence | Result source |
| --- | --- |
| Test AUROC, average precision, sensitivity, specificity, confusion matrix | [Model evaluation](docs/results.json) |
| PyTorch vs ONNX Runtime latency on one preprocessed image | [Runtime benchmark](docs/runtime-benchmark.json) |
| Warm HTTP p50/p95, authenticated inference and rollback across two model versions | [Live local verification](docs/local-verification.json) |
| Structured request log summary | [Local monitoring](docs/request-metrics.json) |
| DVC push and pull in a clean workspace with matching SHA-256 | [Dataset verification](docs/dvc-verification.json) |
| MLflow registry versions and artifact checksum verification | [Registry verification](docs/mlflow-verification.json) |
| Linux image size (163.8 MB), container smoke test, GHCR digest and public download | [Successful release evidence](docs/ci-verification.json) |
| Cloud Run verification | Optional workflow, gated by the repository variables described in the [runbook](docs/runbook.md) |

## Architecture

```mermaid
flowchart LR
    Data["PneumoniaMNIST 128 and DVC"] --> Train["PyTorch ResNet18 training"]
    Train --> Tracking["MLflow SQLite: runs, metrics, registry"]
    Tracking --> Bundle["ONNX plus checksum and manifest"]
    Bundle --> Git["GitHub push or pull request"]
    Git --> CI["GitHub Actions: pytest, Docker build, HTTP smoke"]
    CI --> Package["GHCR: tested image digest"]
    Package --> Stage["Optional Artifact Registry and Cloud Run staging"]
    Stage --> Prod["Optional Cloud Run production: same digest"]
    Client["Client: API key and PNG/JPEG"] --> CPU["FastAPI and ONNX Runtime CPU"]
    Prod --> CPU
    CPU --> Metrics["JSON logs: latency, status, model version"]
    Prod -. "Rollback traffic" .-> Old["Previous revision"]
```

## Quickstart without Docker

Use Python 3.10 and run from the project root. On Linux/macOS, the virtual environment interpreter is `.venv/bin/python`. On Windows PowerShell:

```powershell
py -3.10 -m venv .venv
$py = ".venv/Scripts/python.exe"
& $py -m pip install -r requirements-test.txt
$env:PYTHONPATH = "src"
$env:XRAY_API_KEY = "local-reviewer-demo-key"
& $py -m uvicorn xray_mlops.api:app --host 127.0.0.1 --port 8080 --no-access-log
```

In a second terminal:

```powershell
$env:XRAY_API_KEY = "local-reviewer-demo-key"
& ".venv/Scripts/python.exe" scripts/smoke.py http://127.0.0.1:8080
```

The smoke script generates a synthetic PNG, checks readiness, confirms a 401 without the key, sends an authenticated request, and checks the returned model version. Open `http://127.0.0.1:8080/docs` for the API schema. The synthetic input checks the serving contract. It has no medical interpretation.

| Route | Response |
| --- | --- |
| `GET /healthz` | Basic process health |
| `GET /readyz` | Ready when checksum validation, ONNX load and warmup succeed. Includes model version. |
| `POST /v1/predict` | One PNG/JPEG as the multipart field `image`. Requires `X-API-Key`. Returns label, score, model version and request ID. |

Failures are 401 for missing or incorrect key, 403 for a configured key without predict scope, 413 for oversized uploads, 415 for unsupported media and 422 for malformed input. The service caps the upload stream, decoded image pixels and ONNX CPU threads. The logs include the request ID, route template, status, total and inference latency, and the model version. `XRAY_STATUS_KEY` is optional and can demonstrate a scoped key denied access to prediction.

## Run with Docker

Download the tested Linux amd64 image and checksum from [GitHub Releases](https://github.com/Anhthu5/chest-xray-mlops/releases/latest). Each release includes load and run instructions. To build from source instead, clone this repository and run the following commands.

```bash
docker build -t xray-mlops:local .
docker run --rm -p 127.0.0.1:8080:8080 -e XRAY_API_KEY=local-reviewer-demo-key xray-mlops:local
```

The multi-stage Dockerfile uses Python 3.12 and copies only the serving dependencies, API and release bundle into the non-root runtime. For a published image, replace the tag with the digest from the Actions job summary. Use the smoke script above or `GET /readyz` in a second terminal.

## Reproduce the ML pipeline

From the project root, use your activated Python 3.10 environment:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements-train.txt
python -m pip install --index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://pypi.org/simple 'torch==2.8.0+cpu' 'torchvision==0.23.0+cpu'
python -m pip install --no-deps -e .
python scripts/fetch_data.py
dvc status
python scripts/train.py --threads 4
python scripts/verify_registry.py
python -m pytest -q
python scripts/verify_local.py
python scripts/benchmark_runtime.py
mlflow ui --backend-store-uri sqlite:///artifacts/mlflow.db --host 127.0.0.1
```

Use a separate checkout to reproduce training and reports if you want to preserve the bundled release as published. Training records two frozen-backbone experiments, registers both versions in MLflow and selects on validation AUROC. The threshold is chosen on validation using Youden's J. The test split is evaluated once for the candidate selected on validation. The software checks PyTorch/ONNX numerical parity on 16 validation examples prior to registration. Model scores are uncalibrated.

DVC tracks the immutable dataset pointer in `data/pneumoniamnist_128.npz.dvc`. `scripts/fetch_data.py` restores it from the official source and verifies the publisher's checksum. An optional DVC local remote is sufficient to rehearse `dvc push/pull`. An organization-managed remote can be configured separately.

## Release bundle and data provenance

The tested release includes `release/model.onnx` and `release/manifest.json`. The manifest contains the SHA-256 of the ONNX artifact, source implementation, and data, plus MLflow run/version, preprocessing contract and decision threshold. CI uses the checked-in bundle directly, so pull requests can reproduce serving tests without MLflow credentials or training data. The second model used for the local rollback test is regenerated by training into the ignored `release/rollback/` folder.

Data: Yang et al., [MedMNIST v2](https://doi.org/10.1038/s41597-022-01721-8), [official distribution (CC BY 4.0 for PneumoniaMNIST)](https://zenodo.org/records/10519652), derived from [Kermany et al.](https://doi.org/10.1016/j.cell.2018.02.010). Backbone initialized with [torchvision ResNet18 weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html).
