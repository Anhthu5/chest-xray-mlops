from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from xray_mlops.api import app, MAX_BODY
from xray_mlops.inference import Predictor
from xray_mlops.preprocess import decode_upload

KEY = "unit-test-key-at-least-16"
STATUS = "status-only-at-least-16"
AUTH = {"X-API-Key": KEY}
RELEASE = Path(__file__).resolve().parents[1] / "release"


def upload(contents=None, kind="image/png"):
    if contents is None:
        buffer = BytesIO()
        Image.new("L", (64, 32), 130).save(buffer, "PNG")
        contents = buffer.getvalue()
    return {"image": ("fixture", contents, kind)}


@pytest.fixture(scope="module")
def client():
    with pytest.MonkeyPatch.context() as environment:
        environment.setenv("XRAY_API_KEY", KEY)
        environment.setenv("XRAY_STATUS_KEY", STATUS)
        environment.setenv("XRAY_RELEASE_DIR", str(RELEASE))
        with TestClient(app) as browser:
            yield browser


def test_readiness_and_prediction(client):
    ready = client.get("/readyz")
    result = client.post("/v1/predict", files=upload(), headers=AUTH)
    assert ready.status_code == result.status_code == 200
    payload = result.json()
    assert payload["model_version"] == ready.json()["model_version"]
    assert payload["label"] in {"normal", "pneumonia"}
    assert 0 <= payload["pneumonia_score"] <= 1
    assert payload["request_id"] == result.headers["X-Request-ID"]


@pytest.mark.parametrize(("headers", "status"), [
    ({}, 401), ({"X-API-Key": "wrong"}, 401), ({"X-API-Key": STATUS}, 403),
])
def test_authentication(client, headers, status):
    assert client.post("/v1/predict", headers=headers, files=upload()).status_code == status


@pytest.mark.parametrize(("file", "status"), [
    (upload(b"bad PNG bytes"), 422), (upload(kind="application/octet-stream"), 415),
    (upload(kind="image/jpeg"), 415), (upload(b"x" * (MAX_BODY + 1)), 413),
])
def test_invalid_upload(client, file, status):
    assert client.post("/v1/predict", headers=AUTH, files=file).status_code == status


def test_missing_image(client):
    assert client.post("/v1/predict", headers=AUTH, files={"other": ("fixture", b"no")}).status_code == 422


def test_preprocess_shape_and_type():
    tensor = decode_upload(upload()["image"][1], "image/png")
    assert tensor.shape == (1, 3, 128, 128)
    assert str(tensor.dtype) == "float32"
    assert tensor.flags["C_CONTIGUOUS"]


def test_checksum_failure(tmp_path):
    (tmp_path / "manifest.json").write_bytes((RELEASE / "manifest.json").read_bytes())
    (tmp_path / "model.onnx").write_bytes(b"bad model")
    with pytest.raises(ValueError, match="checksum"):
        Predictor(tmp_path)
