import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort

from .preprocess import IMAGE_SIZE


def digest(path: Path, algorithm: str = "sha256") -> str:
    checksum = hashlib.new(algorithm)
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def probabilities(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    values = np.exp(shifted)
    return values / np.sum(values, axis=-1, keepdims=True)


def make_session(model_path: Path, threads: int) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])


class Predictor:
    def __init__(self, release: Path, threads: int | None = None):
        self.manifest = json.loads((release / "manifest.json").read_text(encoding="utf-8"))
        path = release / "model.onnx"
        if digest(path) != self.manifest["onnx_sha256"]:
            raise ValueError("ONNX checksum mismatch.")
        if self.manifest["labels"] != ["normal", "pneumonia"]:
            raise ValueError("Unexpected label order.")
        if self.manifest["preprocessing"] != "gray128-imagenet-v1":
            raise ValueError("Unexpected preprocessing version.")
        self.threshold = float(self.manifest["threshold"])
        if not 0 <= self.threshold <= 1:
            raise ValueError("Invalid classification threshold.")
        self.version = self.manifest["model_version"]
        self.session = make_session(path, threads or int(os.getenv("XRAY_THREADS", "2")))
        self.logits(np.zeros((1, 3, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32))

    def logits(self, inputs: np.ndarray) -> np.ndarray:
        result = self.session.run(["logits"], {"image": inputs})[0]
        if result.shape != (len(inputs), 2) or not np.isfinite(result).all():
            raise ValueError("Unexpected inference output.")
        return result

    def predict(self, inputs: np.ndarray) -> tuple[dict, float]:
        start = perf_counter()
        score = float(probabilities(self.logits(inputs))[0, 1])
        result = {
            "label": self.manifest["labels"][int(score >= self.threshold)],
            "pneumonia_score": score,
            "model_version": self.version,
        }
        return result, (perf_counter() - start) * 1000
