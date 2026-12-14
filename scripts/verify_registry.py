"""Verify the local MLflow candidate, source hash and registered release artifacts."""

import json
from pathlib import Path

from mlflow import MlflowClient

from train import code_digest
from xray_mlops.inference import digest


def main():
    client = MlflowClient("sqlite:///artifacts/mlflow.db")
    release = json.loads(Path("release/manifest.json").read_text(encoding="utf-8"))
    if code_digest() != release["source_sha256"]:
        raise ValueError("Source hash differs from the bundled release.")
    candidate = client.get_model_version_by_alias("chest-xray-resnet18", "candidate")
    if str(candidate.version) != str(release["mlflow_registry_version"]):
        raise ValueError("Registry candidate differs from the bundled release.")
    results = json.loads(Path("docs/results.json").read_text(encoding="utf-8"))
    records = []
    for item in results["candidates"]:
        manifest = item["manifest"]
        version = client.get_model_version("chest-xray-resnet18", manifest["mlflow_registry_version"])
        if version.run_id != manifest["mlflow_run_id"]:
            raise ValueError("Registry run differs from the release lineage.")
        if client.get_run(version.run_id).info.status != "FINISHED":
            raise ValueError("Tracked run has not finished.")
        local = Path(client.download_artifacts(version.run_id, "bundle/model.onnx"))
        if digest(local) != manifest["onnx_sha256"]:
            raise ValueError("Tracked artifact checksum differs from the manifest.")
        records.append({
            "version": str(version.version),
            "run_id": version.run_id,
            "model_version": manifest["model_version"],
            "onnx_sha256_verified": True,
        })
    report = {
        "registry": "chest-xray-resnet18",
        "backend": "SQLite (local)",
        "source_sha256_verified": True,
        "candidate_version": str(candidate.version),
        "versions": records,
    }
    Path("docs/mlflow-verification.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
