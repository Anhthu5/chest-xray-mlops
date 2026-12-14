FROM python:3.12-slim AS build
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /build
COPY requirements-serving.txt .
RUN python -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir --only-binary=:all: -r requirements-serving.txt

FROM python:3.12-slim AS runtime
ENV PATH="/opt/venv/bin:$PATH" PYTHONPATH=/app/src PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 XRAY_RELEASE_DIR=/app/release PORT=8080
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 xray
WORKDIR /app
COPY --from=build /opt/venv /opt/venv
COPY src/xray_mlops src/xray_mlops
COPY release/model.onnx release/manifest.json release/
USER xray
EXPOSE 8080
CMD ["sh", "-c", "exec uvicorn xray_mlops.api:app --host 0.0.0.0 --port \"$PORT\" --no-access-log"]
