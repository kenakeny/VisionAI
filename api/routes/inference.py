import asyncio
import functools

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile

from api.config import settings
from api.dependencies import get_models, limiter, resolve_model
from api.schemas.requests import Mode, Task
from api.services import inference as svc
from api.services.image_utils import decode_upload
from api.services.loader import ModelRegistry

router = APIRouter()

_ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}


@router.post("/predict")
@limiter.limit(f"{settings.rate_limit_per_minute}/minute")
async def predict(
    request: Request,
    file: UploadFile = File(..., description="Image file (JPG/PNG/WEBP/BMP)"),
    task: Task = Form(Task.detect),
    mode: Mode = Form(Mode.accuracy),
    confidence: float = Form(0.25),
    iou: float = Form(0.45),
    registry: ModelRegistry = Depends(get_models),
):
    """
    Run inference on an uploaded image.

    - **task**: `detect` | `classify` | `segment`
    - **mode**: `speed` (smaller/faster model) | `accuracy` (best-performing model)
    - **confidence**: YOLO confidence threshold (ignored for VGG classification)
    - **iou**: YOLO NMS IoU threshold (ignored for classification)

    Returns structured JSON predictions plus a base64-encoded annotated PNG image.
    """
    if file.content_type not in _ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported image format '{file.content_type}'. "
                   f"Accepted: {', '.join(sorted(_ALLOWED_CONTENT_TYPES))}",
        )

    raw = await file.read()
    try:
        image = decode_upload(raw)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    model, model_key = resolve_model(registry, task, mode)

    # Torch/YOLO inference is CPU-bound and GIL-holding.
    # run_in_executor offloads to a thread so the event loop stays responsive
    # for concurrent health checks and other requests.
    loop = asyncio.get_event_loop()
    try:
        if task == Task.detect:
            result = await loop.run_in_executor(
                None,
                functools.partial(svc.run_detection, model, model_key, image, confidence, iou),
            )
        elif task == Task.classify:
            result = await loop.run_in_executor(
                None,
                functools.partial(svc.run_classification, model, model_key, image),
            )
        else:
            result = await loop.run_in_executor(
                None,
                functools.partial(svc.run_segmentation, model, image, confidence, iou),
            )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Model inference failed: {exc}")

    return result
