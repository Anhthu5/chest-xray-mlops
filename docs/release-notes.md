# Verified CPU inference demo

This release contains the exact Linux amd64 image that passed the automated container smoke test in GitHub Actions. The same image is published to GHCR. The public archive can be downloaded without registry credentials.

Download both assets into one directory on a machine with Docker, then run the following Bash commands.

```bash
sha256sum --check chest-xray-linux-amd64.tar.gz.sha256
gzip -dc chest-xray-linux-amd64.tar.gz | docker load
docker run --rm -p 127.0.0.1:8080:8080 \
  -e XRAY_API_KEY=local-reviewer-demo-key xray-mlops:ci
```

In a second terminal, follow the README quickstart to run `scripts/smoke.py`, or visit `http://127.0.0.1:8080/docs`. On PowerShell, use `docker load -i chest-xray-linux-amd64.tar.gz` and run the Docker command on one line.

The API uses the bundled ResNet18 ONNX model, checks its checksum at startup, and performs CPU inference. Tests exercise image validation, API-key access and model-version reporting. This is an educational demonstration using public PneumoniaMNIST.
