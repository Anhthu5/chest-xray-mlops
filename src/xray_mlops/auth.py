import hmac
import os

from fastapi import HTTPException


def get_keys() -> tuple[bytes, bytes]:
    primary = os.getenv("XRAY_API_KEY", "").encode()
    health_only = os.getenv("XRAY_STATUS_KEY", "").encode()
    if len(primary) < 16:
        raise RuntimeError("XRAY_API_KEY must have at least 16 characters.")
    if health_only and (len(health_only) < 16 or hmac.compare_digest(health_only, primary)):
        raise RuntimeError("XRAY_STATUS_KEY must be distinct and at least 16 characters.")
    return primary, health_only


def require_predict(value: str | None, keys: tuple[bytes, bytes]) -> None:
    key = (value or "").encode()
    if hmac.compare_digest(key, keys[0]):
        return
    if keys[1] and hmac.compare_digest(key, keys[1]):
        raise HTTPException(403, "Missing predict permission.")
    raise HTTPException(401, "Invalid or missing API key.")
