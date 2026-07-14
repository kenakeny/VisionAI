from fastapi import HTTPException, Request
from slowapi import Limiter
from slowapi.util import get_remote_address

from api.schemas.requests import Mode, Task
from api.services.loader import ModelRegistry

limiter = Limiter(key_func=get_remote_address)


def get_models(request: Request) -> ModelRegistry:
    return request.app.state.models


def resolve_model(registry: ModelRegistry, task: Task, mode: Mode):
    """Return the loaded model and its registry key for the requested task."""
    if task == Task.detect:
        if mode == Mode.speed:
            return registry.det_speed, "det_speed"
        return registry.det_accuracy, "det_accuracy"

    if task == Task.classify:
        if mode == Mode.speed:
            return registry.cls_speed, "cls_speed"
        if registry.cls_accuracy is None:
            raise HTTPException(503, "Accuracy classification is unavailable. Select Speed mode.")
        return registry.cls_accuracy, "cls_accuracy"

    return registry.segment, "segment"
