# Verification and practical limits

The project was executed on Windows using an Intel Core i5-12500H CPU. Training used PyTorch 2.8.0+cpu, torchvision 0.23.0+cpu and Python 3.10. The deployable Linux Dockerfile uses Python 3.12.

| Check | Observed result |
| --- | --- |
| Dataset checksum | Matched the MedMNIST publisher's MD5 |
| Exact image overlap | Removed 10 train images matching validation or test. Retained 4,698 train, 524 validation and 624 test images. |
| Tracked experiments | Two finished MLflow runs and two registered ONNX model versions |
| Numerical parity | Maximum absolute error below 0.000006 across 16 validation examples for both exports |
| Test quality | AUROC 0.9725, average precision 0.9802, sensitivity 0.9897, specificity 0.6838, accuracy 0.8750 |
| HTTP warm latency | p50 15.6 ms and p95 21.0 ms, 30 warmup requests then 300 measured requests at concurrency 1 |
| Runtime warm p95 | PyTorch 35.6 ms, ONNX Runtime 12.3 ms, same preprocessed input, two threads, 300 requests per backend |
| Local rollback | Previous model restored and authenticated smoke check passed in 1.597 seconds |
| DVC recovery | Push and pull in a clean local DVC workspace returned an identical SHA-256 |
| Reviewer environment | All 11 API tests passed in a second environment with no PyTorch installed |
| CI syntax | GitHub workflow checked by actionlint 1.7.7 and deploy script parsed with Bash |

The validation-selected threshold produced 74 false positives and 4 false negatives in the test split. Specificity was lower on test than validation. This public benchmark and its threshold require additional evaluation before any clinical application. Patient-level identifiers were unavailable for verifying patient separation. Hash-based overlap detection checks identical decoded images.

HTTP latency includes preprocessing and the loopback request. Runtime latency measures only tensor-to-logits execution. Both use a synthetic grayscale image for the latency workload. Cold start, concurrent load and remote network latency require separate measurements.

Docker is unavailable on this host, and WSL2 prerequisites are disabled. The Linux image build, non-root check and container HTTP smoke test are implemented in GitHub Actions. Their actual results, image size and GHCR digest become available after the first successful push workflow. Cloud Run deployment requires the user's GCP project, billing and IAM configuration documented in the runbook. Cloud checks and cloud cost have not been measured locally.

The API service and rollback processes used for verification were stopped after testing. Run the README quickstart to start a service on your machine.
