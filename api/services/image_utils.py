import base64
import io

import cv2
import numpy as np
from PIL import Image as PILImage, ImageOps

IMAGE_FORMATS = {
    "image/jpeg": "JPEG",
    "image/png": "PNG",
    "image/webp": "WEBP",
    "image/bmp": "BMP",
}
MAX_IMAGE_PIXELS = 4_000_000


def decode_upload(stream: io.BytesIO, content_type: str) -> PILImage.Image:
    """Decode a supported image after checking its format and pixel count."""
    try:
        with PILImage.open(stream, formats=list(IMAGE_FORMATS.values())) as image:
            if image.format != IMAGE_FORMATS[content_type]:
                raise ValueError("Image contents do not match the declared file type.")
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise ValueError("Image exceeds the 4-megapixel limit.")
            return ImageOps.exif_transpose(image).convert("RGB")
    except PILImage.DecompressionBombError as exc:
        raise ValueError("Image exceeds the 4-megapixel limit.") from exc
    except (OSError, SyntaxError) as exc:
        raise ValueError("Cannot decode the image.") from exc


def pil_to_base64(image: PILImage.Image, fmt: str = "PNG") -> str:
    """Encode a PIL image to a base64 string."""
    buf = io.BytesIO()
    image.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def numpy_bgr_to_base64(arr: np.ndarray) -> str:
    """Convert a BGR array to a base64-encoded RGB PNG."""
    return pil_to_base64(PILImage.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)))
