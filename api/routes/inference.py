import io
import logging
from pathlib import Path

from anyio import CapacityLimiter, to_thread
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile

from api.config import settings
from api.dependencies import get_models, limiter, resolve_model
from api.schemas.requests import Mode, Task
from api.schemas.responses import BatchPrediction, BatchResponse, Prediction
from api.services import inference as svc
from api.services.image_utils import IMAGE_FORMATS, decode_upload
from api.services.loader import ModelRegistry

router = APIRouter()
logger = logging.getLogger(__name__)

MAX_BATCH_SIZE = 8
MAX_IMAGE_BYTES = 8 * 1024 * 1024
# YOLO predictors are shared and mutable. Bound concurrent model and image work.
_inference_capacity = CapacityLimiter(1)
_predict_limit = limiter.shared_limit(
    f"{settings.rate_limit_per_minute}/minute", scope="predictions"
)


def _run_prediction(
    files: list[UploadFile],
    task: Task,
    mode: Mode,
    confidence: float,
    iou: float,
    registry: ModelRegistry,
) -> BatchResponse:
    model, model_key = resolve_model(registry, task, mode)
    model_name = Path(getattr(settings, f"{model_key}_model")).stem
    if model_key == "cls_accuracy" and model_name == "vgg11":
        model_name = "VGG11"

    images = []
    for index, file in enumerate(files, start=1):
        label = f"Image {index}"
        if file.content_type not in IMAGE_FORMATS:
            raise HTTPException(422, f"{label}: choose a JPG, PNG, WEBP or BMP file.")
        if file.size is not None and file.size > MAX_IMAGE_BYTES:
            raise HTTPException(413, f"{label}: files must be 8 MiB or smaller.")
        raw = file.file.read(MAX_IMAGE_BYTES + 1)
        if len(raw) > MAX_IMAGE_BYTES:
            raise HTTPException(413, f"{label}: files must be 8 MiB or smaller.")
        try:
            images.append(decode_upload(io.BytesIO(raw), file.content_type))
        except ValueError as exc:
            raise HTTPException(422, f"{label}: {exc}") from exc

    try:
        elapsed_ms, predictions = svc.run_batch(
            model, model_key, model_name, task, images, confidence, iou
        )
        return BatchResponse(
            inference_ms=elapsed_ms,
            results=[
                BatchPrediction(filename=file.filename or "", prediction=prediction)
                for file, prediction in zip(files, predictions, strict=True)
            ],
        )
    except Exception as exc:
        logger.exception("Inference failed for %s with model %s", task.value, model_name)
        raise HTTPException(500, "Model inference failed.") from exc


@router.post("/predict", response_model=Prediction)
@_predict_limit
async def predict(
    request: Request,
    file: UploadFile = File(..., description="Image file (JPG/PNG/WEBP/BMP)"),
    task: Task = Form(Task.detect),
    mode: Mode = Form(Mode.accuracy),
    confidence: float = Form(settings.yolo_conf, ge=0.0, le=1.0),
    iou: float = Form(settings.yolo_iou, ge=0.0, le=1.0),
    registry: ModelRegistry = Depends(get_models),
) -> Prediction:
    """Analyze a single uploaded image and return its prediction and PNG preview."""
    batch = await to_thread.run_sync(
        _run_prediction, [file], task, mode, confidence, iou, registry,
        limiter=_inference_capacity,
    )
    return batch.results[0].prediction


@router.post("/predict/batch", response_model=BatchResponse)
@_predict_limit
async def predict_batch(
    request: Request,
    files: list[UploadFile] = File(..., min_length=1, max_length=MAX_BATCH_SIZE),
    task: Task = Form(Task.detect),
    mode: Mode = Form(Mode.accuracy),
    confidence: float = Form(settings.yolo_conf, ge=0.0, le=1.0),
    iou: float = Form(settings.yolo_iou, ge=0.0, le=1.0),
    registry: ModelRegistry = Depends(get_models),
) -> BatchResponse:
    """Analyze up to eight images with shared settings, returning results in upload order."""
    return await to_thread.run_sync(
        _run_prediction, files, task, mode, confidence, iou, registry,
        limiter=_inference_capacity,
    )
