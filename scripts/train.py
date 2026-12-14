"""Train two frozen-backbone ResNet18 heads and publish the best validation run."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import mlflow
import mlflow.onnx
import numpy as np
import onnx
import torch
from mlflow import MlflowClient
from PIL import Image
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score, roc_curve
from torchvision.models import ResNet18_Weights, resnet18

from xray_mlops.inference import digest, make_session, probabilities
from xray_mlops.preprocess import IMAGE_SIZE, tensor_from_image

MODEL_NAME = "chest-xray-resnet18"
SEED = 42


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def code_digest():
    checksum = hashlib.sha256()
    paths = [Path(__file__), Path("configs/dataset.json"), *Path("src/xray_mlops").glob("*.py")]
    for path in sorted(paths, key=lambda item: item.name):
        checksum.update(path.name.encode())
        checksum.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return checksum.hexdigest()


def load_splits(path):
    splits, audit = {}, {}
    seen = set()
    with np.load(path, allow_pickle=False) as data:
        # Reserve official test before validation, then remove overlaps from training.
        for split in ("test", "val", "train"):
            images, labels = data[f"{split}_images"], data[f"{split}_labels"].ravel()
            indexes = []
            matches_later_splits = 0
            hashes = set()
            for index, image in enumerate(images):
                fingerprint = hashlib.sha256(image.tobytes()).digest()
                if fingerprint in seen:
                    matches_later_splits += 1
                else:
                    indexes.append(index)
                hashes.add(fingerprint)
            splits[split] = (images[indexes], labels[indexes])
            audit[split] = {"official": len(images), "kept": len(indexes),
                            "removed_cross_split_duplicates": matches_later_splits}
            seen.update(hashes)
    return splits, audit


def input_batch(images):
    return np.stack([tensor_from_image(Image.fromarray(image)) for image in images])


@torch.inference_mode()
def extract_features(backbone, images, batch_size=64):
    return torch.cat([
        backbone(torch.from_numpy(input_batch(images[start:start + batch_size])))
        for start in range(0, len(images), batch_size)
    ])


def fit_head(features, labels, epochs):
    torch.manual_seed(SEED)
    head = torch.nn.Linear(features.shape[1], 2)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.002)
    labels = torch.from_numpy(labels.astype(np.int64))
    for _ in range(epochs):
        for indexes in torch.randperm(len(features)).split(128):
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(head(features[indexes]), labels[indexes])
            loss.backward()
            optimizer.step()
    return head.eval()


def metrics(labels, scores, threshold):
    tn, fp, fn, tp = confusion_matrix(labels, scores >= threshold, labels=[0, 1]).ravel()
    return {
        "n": len(labels),
        "auroc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
        "sensitivity": float(tp / (tp + fn)),
        "specificity": float(tn / (tn + fp)),
        "accuracy": float((tp + tn) / len(labels)),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def threshold_for(labels, scores):
    false_positive, true_positive, thresholds = roc_curve(labels, scores)
    valid = np.isfinite(thresholds)
    return float(thresholds[valid][np.argmax((true_positive - false_positive)[valid])])


def export_model(backbone, head, sample, output, threads):
    predictor = torch.nn.Sequential(backbone, head).eval()
    destination = output / "model.onnx"
    torch.onnx.export(predictor, torch.from_numpy(sample[:1]), str(destination),
                      input_names=["image"], output_names=["logits"], opset_version=17,
                      dynamo=False, dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}})
    onnx.checker.check_model(str(destination))
    with torch.inference_mode():
        expected = predictor(torch.from_numpy(sample)).numpy()
    actual = make_session(destination, threads).run(["logits"], {"image": sample})[0]
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)
    return float(np.abs(actual - expected).max())


def log_registry(output, manifest, validation, epochs, registry):
    with mlflow.start_run(run_name=f"frozen-backbone-{epochs}-epochs") as run:
        mlflow.log_params({
            "epochs": epochs, "seed": SEED, "learning_rate": 0.002, "threshold": manifest["threshold"],
            "backbone": "ResNet18_Weights.IMAGENET1K_V1", "preprocessing": manifest["preprocessing"],
        })
        mlflow.set_tags({key: manifest[key] for key in ("dataset_sha256", "onnx_sha256", "source_sha256")})
        mlflow.log_metrics({f"val_{key}": value for key, value in validation.items() if isinstance(value, (float, int))})
        # Keep a byte-identical release artifact as well as a loadable MLflow ONNX model.
        mlflow.log_artifact(str(output / "model.onnx"), "bundle")
        info = mlflow.onnx.log_model(
            onnx.load(str(output / "model.onnx")), name="resnet18_onnx",
            registered_model_name=MODEL_NAME, pip_requirements=["onnx==1.18.0", "onnxruntime==1.22.1",
                                                                 "numpy==1.26.4"],
        )
        version = str(info.registered_model_version)
        manifest.update(mlflow_run_id=run.info.run_id, mlflow_registry_version=version)
        registry.set_model_version_tag(MODEL_NAME, version, "onnx_sha256", manifest["onnx_sha256"])
        write_json(output / "manifest.json", manifest)
        mlflow.log_artifact(str(output / "manifest.json"), "bundle")


def evaluate_test(release, splits, threads):
    manifest = json.loads((release / "manifest.json").read_text(encoding="utf-8"))
    images, labels = splits["test"]
    session = make_session(release / "model.onnx", threads)
    scores = []
    for index in range(0, len(images), 64):
        batch = input_batch(images[index:index + 64])
        scores.extend(probabilities(session.run(["logits"], {"image": batch})[0])[:, 1])
    return metrics(labels, np.array(scores), manifest["threshold"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--tracking-uri", default=os.getenv("MLFLOW_TRACKING_URI", "sqlite:///artifacts/mlflow.db"))
    parser.add_argument("--release", type=Path, default=Path("release"))
    parser.add_argument("--report", type=Path, default=Path("docs/results.json"))
    arguments = parser.parse_args()
    torch.set_num_threads(arguments.threads)
    work = Path("artifacts").resolve()
    work.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(arguments.tracking_uri)
    mlflow.set_experiment("chest-xray-public-demo")
    registry = MlflowClient()
    config = json.loads(Path("configs/dataset.json").read_text(encoding="utf-8"))
    dataset = Path(config["path"])
    if digest(dataset, "md5") != config["md5"]:
        raise ValueError("Dataset checksum differs from configs/dataset.json.")
    dataset_sha = digest(dataset)
    source_sha = code_digest()
    splits, audit = load_splits(dataset)
    print(f"Verified dataset and splits: {audit}", flush=True)

    backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).eval()
    backbone.requires_grad_(False)
    backbone.fc = torch.nn.Identity()
    train = extract_features(backbone, splits["train"][0])
    validation = extract_features(backbone, splits["val"][0])
    # Clone outside inference mode so the trainable head can save its input for backprop.
    train, validation = train.clone(), validation.clone()
    print(f"Extracted {len(train)} frozen training feature vectors.", flush=True)

    candidates = []
    with tempfile.TemporaryDirectory(dir=work) as temporary:
        for epochs in (1, 8):
            output = Path(temporary) / f"e{epochs}"
            output.mkdir()
            head = fit_head(train, splits["train"][1], epochs)
            with torch.inference_mode():
                labels = splits["val"][1]
                scores = probabilities(head(validation).numpy())[:, 1]
            threshold = threshold_for(labels, scores)
            validation_metrics = metrics(labels, scores, threshold)
            parity = export_model(backbone, head, input_batch(splits["val"][0][:16]), output, arguments.threads)
            manifest = {
                "model_version": f"resnet18-e{epochs}-{digest(output / 'model.onnx')[:12]}",
                "onnx_sha256": digest(output / "model.onnx"), "source_sha256": source_sha,
                "dataset_sha256": dataset_sha, "architecture": "ResNet18", "opset": 17,
                "input": ["batch", 3, IMAGE_SIZE, IMAGE_SIZE], "labels": ["normal", "pneumonia"],
                "preprocessing": "gray128-imagenet-v1", "threshold": threshold,
            }
            log_registry(output, manifest, validation_metrics, epochs, registry)
            torch.save(torch.nn.Sequential(backbone, head).state_dict(), output / "baseline.pt")
            candidates.append({"epochs": epochs, "validation": validation_metrics,
                               "parity_max_abs": parity, "manifest": manifest, "path": output})
            print(f"Registered run with {epochs} epochs: validation AUROC {validation_metrics['auroc']:.4f}", flush=True)

        champion, previous = sorted(candidates, key=lambda item: item["validation"]["auroc"], reverse=True)
        destinations = [(champion, arguments.release), (previous, arguments.release / "rollback")]
        for candidate, target in destinations:
            target.mkdir(parents=True, exist_ok=True)
            for name in ("model.onnx", "manifest.json"):
                shutil.copy2(candidate["path"] / name, target / name)
        shutil.copy2(champion["path"] / "baseline.pt", work / "baseline.pt")
        test = evaluate_test(arguments.release, splits, arguments.threads)
        with mlflow.start_run(run_id=champion["manifest"]["mlflow_run_id"]):
            mlflow.log_metrics({f"test_{key}": value for key, value in test.items() if isinstance(value, (float, int))})
        # Production promotion is separate. Mark the best validation checkpoint as candidate.
        registry.set_registered_model_alias(MODEL_NAME, "candidate", champion["manifest"]["mlflow_registry_version"])
        for candidate in candidates:
            candidate.pop("path")
        arguments.report.parent.mkdir(exist_ok=True, parents=True)
        report = {"dataset_audit": audit, "candidates": candidates,
                  "selected_version": champion["manifest"]["model_version"], "test": test}
        write_json(arguments.report, report)
        print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
