import base64
import base64
import io

import cv2
import numpy as np
from PIL import Image as PILImage


def decode_upload(file_bytes: bytes) -> PILImage.Image:
    """Decode raw upload bytes to PIL RGB image. Raises ValueError on invalid data."""
    try:
        img = PILImage.open(io.BytesIO(file_bytes)).convert("RGB")
        return img
    except Exception as exc:
        raise ValueError(f"Cannot decode image: {exc}") from exc


def pil_to_base64(image: PILImage.Image, fmt: str = "PNG") -> str:
    """Encode a PIL image to a base64 string."""
    buf = io.BytesIO()
    image.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def numpy_bgr_to_base64(arr: np.ndarray) -> str:
    """
    Encode a BGR numpy array to base64 PNG.
    Converts BGR → RGB so the image renders correctly in browsers.
    """
    rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    pil_img = PILImage.fromarray(rgb)
    return pil_to_base64(pil_img)
