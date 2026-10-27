import io
import logging
from pathlib import Path

from anyio import CapacityLimiter, to_thread
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile

from api.config import settings
from api.dependencies import get_models, limiter, resolve_model
from api.schemas.requests import Mode, Task
from api.schemas.responses import BatchPrediction, BatchResponse, CompareResponse, Prediction
from api.services import inference as svc
from api.services.image_utils import IMAGE_FORMATS, decode_upload
from api.services.loader import ModelRegistry
from api.services.metrics import metrics_collector

router = APIRouter()
logger = logging.getLogger(__name__)

MAX_BATCH_SIZE = 8
MAX_IMAGE_BYTES = 8 * 1024 * 1024
# YOLO predictors are shared and mutable. Bound concurrent model and image work.
_inference_capacity = CapacityLimiter(1)
_predict_limit = limiter.shared_limit(
    f"{settings.rate_limit_per_minute}/minute", scope="predictions"
)


def _decode_uploads(files: list[UploadFile]):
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
    return images


def _model_display_name(model_key: str) -> str:
    model_name = Path(getattr(settings, f"{model_key}_model")).stem
    if model_key == "cls_accuracy" and model_name == "vgg11":
        return "VGG11"
    return model_name


def _run_prediction(
    files: list[UploadFile],
    task: Task,
    mode: Mode,
    confidence: float,
    iou: float,
    registry: ModelRegistry,
) -> BatchResponse:
    model, model_key = resolve_model(registry, task, mode)
    model_name = _model_display_name(model_key)
    images = _decode_uploads(files)

    try:
        elapsed_ms, predictions = svc.run_batch(
            model, model_key, model_name, task, images, confidence, iou
        )
        metrics_collector.record(
            task=task.value,
            mode=mode.value,
            status="ok",
            duration_ms=elapsed_ms,
            num_images=len(images),
        )
        return BatchResponse(
            inference_ms=elapsed_ms,
            results=[
                BatchPrediction(filename=file.filename or "", prediction=prediction)
                for file, prediction in zip(files, predictions, strict=True)
            ],
        )
    except Exception as exc:
        metrics_collector.record(task=task.value, mode=mode.value, status="error")
        logger.exception("Inference failed for %s with model %s", task.value, model_name)
        raise HTTPException(500, "Model inference failed.") from exc


def _run_comparison(
    file: UploadFile,
    task: Task,
    confidence: float,
    iou: float,
    registry: ModelRegistry,
) -> CompareResponse:
    if task == Task.segment:
        raise HTTPException(422, "Compare mode supports detect and classify tasks.")

    images = _decode_uploads([file])
    speed_model, speed_key = resolve_model(registry, task, Mode.speed)
    speed_name = _model_display_name(speed_key)
    try:
        speed_ms, speed_preds = svc.run_batch(
            speed_model, speed_key, speed_name, task, images, confidence, iou
        )
        metrics_collector.record(
            task=task.value, mode=Mode.speed.value, status="ok",
            duration_ms=speed_ms, num_images=1,
        )
    except Exception as exc:
        metrics_collector.record(task=task.value, mode=Mode.speed.value, status="error")
        logger.exception("Comparison speed inference failed for %s", task.value)
        raise HTTPException(500, "Model inference failed.") from exc

    accuracy_pred = None
    unavailable_reason = None
    try:
        acc_model, acc_key = resolve_model(registry, task, Mode.accuracy)
    except HTTPException as exc:
        unavailable_reason = str(exc.detail)
    else:
        acc_name = _model_display_name(acc_key)
        try:
            acc_ms, acc_preds = svc.run_batch(
                acc_model, acc_key, acc_name, task, images, confidence, iou
            )
            metrics_collector.record(
                task=task.value, mode=Mode.accuracy.value, status="ok",
                duration_ms=acc_ms, num_images=1,
            )
            accuracy_pred = acc_preds[0]
        except Exception as exc:
            metrics_collector.record(task=task.value, mode=Mode.accuracy.value, status="error")
            logger.exception("Comparison accuracy inference failed for %s", task.value)
            raise HTTPException(500, "Model inference failed.") from exc

    return CompareResponse(
        task=task.value,
        filename=file.filename or "",
        speed=speed_preds[0],
        accuracy=accuracy_pred,
        accuracy_unavailable_reason=unavailable_reason,
    )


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


@router.post("/compare", response_model=CompareResponse)
@_predict_limit
async def compare_modes(
    request: Request,
    file: UploadFile = File(..., description="Image file (JPG/PNG/WEBP/BMP)"),
    task: Task = Form(Task.detect),
    confidence: float = Form(settings.yolo_conf, ge=0.0, le=1.0),
    iou: float = Form(settings.yolo_iou, ge=0.0, le=1.0),
    registry: ModelRegistry = Depends(get_models),
) -> CompareResponse:
    """Run both Speed and Accuracy models on a single image for side-by-side comparison."""
    return await to_thread.run_sync(
        _run_comparison, file, task, confidence, iou, registry,
        limiter=_inference_capacity,
    )
