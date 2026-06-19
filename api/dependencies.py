from fastapi import Request
from slowapi import Limiter
from slowapi.util import get_remote_address

from api.schemas.requests import Mode, Task
from api.services.loader import ModelRegistry

# In-memory rate limiter keyed by client IP.
# To scale horizontally, swap to: Limiter(..., storage_uri="redis://redis:6379")
limiter = Limiter(key_func=get_remote_address)


def get_models(request: Request) -> ModelRegistry:
    return request.app.state.models


def resolve_model(registry: ModelRegistry, task: Task, mode: Mode):
    """
    Map (task, mode) to the appropriate loaded model and its registry key.
    Returns (model_object, model_key_str).

    Routing table (see DECISIONS.md for rationale):
      detect  + speed    → DetA2  (5.7 MB,  fast)
      detect  + accuracy → DetA1  (22 MB,   mAP50=0.814)
      classify + speed   → ClassB1 (3.1 MB, YOLO-cls)
      classify + accuracy → VGG11  (492 MB, val_acc=78.38%)
      segment + *        → SegmentA (6.5 MB, only option)
    """
    if task == Task.detect:
        if mode == Mode.speed:
            return registry.det_speed, "det_speed"
        return registry.det_accuracy, "det_accuracy"

    if task == Task.classify:
        if mode == Mode.speed:
            return registry.cls_speed, "cls_speed"
        return registry.cls_accuracy, "cls_accuracy"

    # segment — mode ignored (only one segmentation model trained)
    return registry.segment, "segment"
