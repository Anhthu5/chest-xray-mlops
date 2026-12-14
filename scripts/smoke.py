import argparse
import json
import os
import time
from io import BytesIO

import httpx
from PIL import Image


def synthetic_png() -> bytes:
    output = BytesIO()
    Image.linear_gradient("L").resize((128, 128)).save(output, format="PNG")
    return output.getvalue()


def ready(client, expected):
    for _ in range(40):
        try:
            response = client.get("/readyz")
            if response.is_success:
                result = response.json()
                if expected is None or result["model_version"] == expected:
                    return result
        except httpx.TransportError:
            pass
        time.sleep(0.5)
    raise RuntimeError("Endpoint did not become ready with the expected model version.")


def smoke(url, key, expected=None, identity=None):
    headers = {"Authorization": f"Bearer {identity}"} if identity else {}
    form = {"image": ("synthetic.png", synthetic_png(), "image/png")}
    with httpx.Client(base_url=url, headers=headers, timeout=10, trust_env=False) as client:
        status = ready(client, expected)
        denied = client.post("/v1/predict", files=form)
        assert denied.status_code == 401, denied.status_code
        accepted = client.post("/v1/predict", files=form, headers={"X-API-Key": key})
        accepted.raise_for_status()
        payload = accepted.json()
        assert payload["model_version"] == status["model_version"]
        assert 0 <= payload["pneumonia_score"] <= 1
        assert payload["request_id"] == accepted.headers["X-Request-ID"]
        return {"readyz": 200, "without_key": denied.status_code,
                "with_key": accepted.status_code, "model_version": payload["model_version"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("--expect-model")
    args = parser.parse_args()
    print(json.dumps(smoke(args.url, os.environ["XRAY_API_KEY"], args.expect_model,
                           os.getenv("XRAY_ID_TOKEN"))))


if __name__ == "__main__":
    main()
