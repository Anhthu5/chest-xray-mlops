"""Run live HTTP smoke tests and a process-level rollback without Docker."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
from time import perf_counter

import httpx
import numpy as np

from smoke import smoke, synthetic_png

ROOT = Path(__file__).resolve().parents[1]


def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextmanager
def server(release, number, key, label):
    environment = dict(os.environ, XRAY_API_KEY=key, XRAY_RELEASE_DIR=str(release),
                       XRAY_THREADS="2", PYTHONPATH=str(ROOT / "src"))
    destination = ROOT / "artifacts" / f"{label}.log"
    destination.parent.mkdir(exist_ok=True)
    with destination.open("wb") as log:
        process = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "xray_mlops.api:app", "--port", str(number), "--no-access-log"],
            env=environment, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
        )
        try:
            yield
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def version(path):
    return json.loads((path / "manifest.json").read_text(encoding="utf-8"))["model_version"]


def benchmark_http(url, key, samples):
    durations = []
    data = {"image": ("synthetic.png", synthetic_png(), "image/png")}
    with httpx.Client(base_url=url, timeout=10, trust_env=False, headers={"X-API-Key": key}) as client:
        for index in range(samples + 30):
            start = perf_counter()
            response = client.post("/v1/predict", files=data)
            response.raise_for_status()
            if index >= 30:
                durations.append((perf_counter() - start) * 1000)
    return {"warmup": 30, "requests": samples, "concurrency": 1, "ort_threads": 2,
            "p50_ms": float(np.percentile(durations, 50)), "p95_ms": float(np.percentile(durations, 95))}


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--samples", type=int, default=300)
    args.add_argument("--report", type=Path, default=ROOT / "docs" / "local-verification.json")
    options = args.parse_args()
    if options.samples < 1:
        args.error("--samples must be positive")
    current = ROOT / "release"
    previous = current / "rollback"
    if version(current) == version(previous):
        raise ValueError("Two distinct release bundles are required.")
    key = secrets.token_urlsafe(24)
    staging_port, prod_port = port(), port()
    staging_url = f"http://127.0.0.1:{staging_port}"
    prod_url = f"http://127.0.0.1:{prod_port}"
    with server(current, staging_port, key, "staging"):
        staging = smoke(staging_url, key, version(current))
        with server(previous, prod_port, key, "prod-before"):
            before = smoke(prod_url, key, version(previous))
        with server(current, prod_port, key, "prod-promoted"):
            promoted = smoke(prod_url, key, version(current))
            measured = benchmark_http(prod_url, key, options.samples)
            rollback_start = perf_counter()
        with server(previous, prod_port, key, "prod-rollback"):
            restored = smoke(prod_url, key, version(previous))
            rollback_seconds = perf_counter() - rollback_start
    report = {"environment": "local Uvicorn processes", "staging": staging, "before": before,
              "promoted": promoted, "restored": restored, "rollback_seconds": round(rollback_seconds, 3),
              "warm_http_benchmark": measured}
    options.report.parent.mkdir(exist_ok=True, parents=True)
    options.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
