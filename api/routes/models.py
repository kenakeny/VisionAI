from pathlib import Path

from fastapi import APIRouter, Depends

from api.config import settings
from api.dependencies import get_models
from api.schemas.responses import ModelInfo, ModelsResponse
from api.services.inference import normalize_label
from api.services.loader import VGG_CLASS_NAMES, ModelRegistry

router = APIRouter()


def _extract_labels(model, model_key: str) -> list[str]:
    if model_key == "cls_accuracy":
        return [normalize_label(label) for label in VGG_CLASS_NAMES]
    names = getattr(model, "names", None)
    if isinstance(names, dict):
        return [normalize_label(names[idx]) for idx in sorted(names)]
    if isinstance(names, (list, tuple)):
        return [normalize_label(label) for label in names]
    return []


@router.get("/models", response_model=ModelsResponse)
async def list_models(registry: ModelRegistry = Depends(get_models)) -> ModelsResponse:
    """Return metadata, availability, and supported labels for every configured model slot."""
    slots = [
        ("det_speed", "detect", "speed", settings.det_speed_model, registry.det_speed),
        ("det_accuracy", "detect", "accuracy", settings.det_accuracy_model, registry.det_accuracy),
        ("cls_speed", "classify", "speed", settings.cls_speed_model, registry.cls_speed),
        ("cls_accuracy", "classify", "accuracy", settings.cls_accuracy_model, registry.cls_accuracy),
        ("segment", "segment", "accuracy", settings.segment_model, registry.segment),
    ]
    items = []
    for key, task, mode, filename, model in slots:
        name = "VGG11" if key == "cls_accuracy" and Path(filename).stem == "vgg11" else Path(filename).stem
        runtime = "onnx" if getattr(model, "is_onnx", False) else ("pytorch" if model is not None else "unavailable")
        items.append(ModelInfo(
            key=key,
            name=name,
            task=task,
            mode=mode,
            checkpoint=filename,
            loaded=model is not None,
            runtime=runtime,
            labels=_extract_labels(model, key) if model is not None else [],
        ))
    return ModelsResponse(device=settings.device, models=items)
