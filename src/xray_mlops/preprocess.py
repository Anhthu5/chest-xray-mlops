from io import BytesIO

import numpy as np
from PIL import Image, UnidentifiedImageError

IMAGE_SIZE = 128
MAX_PIXELS = 4_000_000
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


class InvalidImage(ValueError):
    pass


class UnsupportedImage(ValueError):
    pass


def tensor_from_image(image: Image.Image) -> np.ndarray:
    rgb = image.convert("L").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR).convert("RGB")
    pixels = np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1) / np.float32(255)
    return np.ascontiguousarray((pixels - MEAN) / STD)


def decode_upload(contents: bytes, declared_type: str) -> np.ndarray:
    expected = {"image/png": "PNG", "image/jpeg": "JPEG"}.get(declared_type)
    if not expected:
        raise UnsupportedImage("Only PNG and JPEG are accepted.")
    try:
        with Image.open(BytesIO(contents), formats=["PNG", "JPEG"]) as image:
            if image.format != expected:
                raise UnsupportedImage("Image format does not match the declared content type.")
            if image.width * image.height > MAX_PIXELS:
                raise InvalidImage("Image dimensions exceed the limit.")
            return tensor_from_image(image)[None]
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError) as error:
        raise InvalidImage("Image could not be decoded.") from error
