"""Summarize the JSON request events emitted by the serving API."""

import argparse
import json
from pathlib import Path

import numpy as np


def summarize(paths):
    events = []
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("{"):
                event = json.loads(line)
                if event.get("event") == "request":
                    events.append(event)
    predictions = [item for item in events if item["route"] == "/v1/predict"]
    if not predictions:
        raise ValueError("No prediction request events found.")
    successful = [item for item in predictions if item["status"] == 200]
    return {
        "predict_requests": len(predictions),
        "success_count": len(successful),
        "client_error_count": sum(400 <= item["status"] < 500 for item in predictions),
        "server_error_rate": sum(item["status"] >= 500 for item in predictions) / len(predictions),
        "successful_request_latency_p95_ms": (
            float(np.percentile([item["latency_ms"] for item in successful], 95)) if successful else None
        ),
        "model_versions": sorted({item["model_version"] for item in predictions if item["model_version"]}),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(summarize(args.logs), indent=2) + "\n"
    if args.output is not None:
        args.output.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
