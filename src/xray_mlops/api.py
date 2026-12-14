import json
import logging
import os
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter

from fastapi import FastAPI, HTTPException, Request, Security
from fastapi.security import APIKeyHeader
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from .auth import get_keys, require_predict
from .inference import Predictor
from .preprocess import InvalidImage, UnsupportedImage, decode_upload

LOG = logging.getLogger("xray.requests")
LOG.addHandler(logging.StreamHandler(sys.stdout))
LOG.setLevel(logging.INFO)
LOG.propagate = False
MAX_IMAGE = 2 * 1024 * 1024
MAX_BODY = MAX_IMAGE + 16 * 1024
KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)
UPLOAD_CONTRACT = {
    "requestBody": {
        "required": True,
        "content": {
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "required": ["image"],
                    "properties": {"image": {"type": "string", "format": "binary"}},
                },
            },
        },
    },
}


class Prediction(BaseModel):
    label: str
    pneumonia_score: float
    model_version: str
    request_id: str


async def read_upload(request: Request) -> tuple[bytes, str]:
    content_type = request.headers.get("content-type", "")
    if content_type.split(";", 1)[0].strip().lower() != "multipart/form-data":
        raise HTTPException(415, "Expected multipart/form-data.")
    # Bound the full upload stream before handing it to the multipart parser.
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_BODY:
            raise HTTPException(413, "Upload exceeds the size limit.")
        body.extend(chunk)

    async def chunks():
        yield bytes(body)

    try:
        form = await MultiPartParser(request.headers, chunks(), max_files=1, max_fields=0).parse()
    except (MultiPartException, ValueError) as error:
        raise HTTPException(422, "Invalid multipart upload.") from error
    try:
        upload = form.get("image")
        if not isinstance(upload, UploadFile):
            raise HTTPException(422, "Expected one file named image.")
        content = await upload.read(MAX_IMAGE + 1)
        if len(content) > MAX_IMAGE:
            raise HTTPException(413, "Image exceeds 2 MiB.")
        return content, upload.content_type or ""
    finally:
        await form.close()


def make_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.keys = get_keys()
        release = Path(os.getenv("XRAY_RELEASE_DIR", "release"))
        app.state.predictor = await run_in_threadpool(Predictor, release)
        yield

    app = FastAPI(title="Chest X-Ray Inference Demo", version="1.0.0", lifespan=lifespan)

    @app.middleware("http")
    async def request_log(request: Request, call_next):
        request_id = uuid.uuid4().hex
        request.state.request_id = request_id
        start = perf_counter()
        response = None
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            model = getattr(request.app.state, "predictor", None)
            status = response.status_code if response is not None else 500
            LOG.info(json.dumps({
                "event": "request",
                "severity": "ERROR" if status >= 500 else "WARNING" if status >= 400 else "INFO",
                "request_id": request_id,
                "route": getattr(request.scope.get("route"), "path", "unmatched"),
                "status": status,
                "latency_ms": round((perf_counter() - start) * 1000, 2),
                "inference_ms": getattr(request.state, "inference_ms", None),
                "model_version": getattr(model, "version", None),
                "revision": os.getenv("K_REVISION"),
            }))

    @app.get("/healthz")
    async def health():
        return {"status": "ok"}

    @app.get("/readyz")
    async def ready(request: Request):
        return {"status": "ready", "model_version": request.app.state.predictor.version}

    @app.post("/v1/predict", response_model=Prediction, openapi_extra=UPLOAD_CONTRACT)
    async def predict(request: Request, key: str | None = Security(KEY_HEADER)):
        require_predict(key, request.app.state.keys)
        content, media_type = await read_upload(request)
        try:
            inputs = await run_in_threadpool(decode_upload, content, media_type)
        except UnsupportedImage as error:
            raise HTTPException(415, str(error)) from error
        except InvalidImage as error:
            raise HTTPException(422, str(error)) from error
        result, inference_ms = await run_in_threadpool(request.app.state.predictor.predict, inputs)
        request.state.inference_ms = round(inference_ms, 2)
        return {**result, "request_id": request.state.request_id}

    return app


app = make_app()
