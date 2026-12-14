"""Compare eager PyTorch and ONNX Runtime with a shared input and thread limit."""

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torchvision.models import resnet18

from xray_mlops.inference import Predictor
from xray_mlops.preprocess import decode_upload
from smoke import synthetic_png


def measure(predict, tensor, steps):
    durations = []
    for index in range(steps + 30):
        start = perf_counter()
        predict(tensor)
        if index >= 30:
            durations.append((perf_counter() - start) * 1000)
    return {"p50_ms": float(np.percentile(durations, 50)), "p95_ms": float(np.percentile(durations, 95))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=300)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    torch.set_num_threads(args.threads)
    backbone = resnet18(weights=None)
    backbone.fc = torch.nn.Identity()
    model = torch.nn.Sequential(backbone, torch.nn.Linear(512, 2)).eval()
    model.load_state_dict(torch.load("artifacts/baseline.pt", map_location="cpu", weights_only=True))
    ort = Predictor(Path("release"), args.threads)
    tensor = decode_upload(synthetic_png(), "image/png")
    with torch.inference_mode():
        torch_tensor = torch.from_numpy(tensor)
        np.testing.assert_allclose(model(torch_tensor).numpy(), ort.logits(tensor), atol=1e-4, rtol=1e-4)
        result = {
            "system": platform.system(), "processor": platform.processor(), "threads": args.threads,
            "warmup_per_backend": 30, "samples_per_backend": args.samples, "batch_size": 1,
            "scope": "preprocessed tensor to logits; no HTTP or image decoding",
            "pytorch": measure(model, torch_tensor, args.samples),
            "onnx_runtime": measure(ort.logits, tensor, args.samples),
        }
    Path("docs/runtime-benchmark.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
