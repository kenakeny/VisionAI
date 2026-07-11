import logging
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models
from ultralytics import YOLO

from api.config import settings

logger = logging.getLogger(__name__)
VGG_CLASS_NAMES = ["Bird", "Cow", "Deer", "Giraffe", "Pig", "Sheep"]
NUM_CLASSES = len(VGG_CLASS_NAMES)
_LFS_HEADER = b"version https://git-lfs.github.com/spec/v1"


@dataclass
class ModelRegistry:
    det_speed: YOLO
    det_accuracy: YOLO
    cls_speed: YOLO
    cls_accuracy: nn.Module | None
    segment: YOLO


def weights_available(path: Path) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return stream.read(len(_LFS_HEADER)) != _LFS_HEADER


def _load_yolo(path: Path, expected_task: str) -> YOLO:
    if not weights_available(path):
        raise FileNotFoundError(f"Model weights unavailable: {path}. Run git lfs pull.")
    model = YOLO(str(path))
    if model.task != expected_task:
        raise ValueError(f"{path.name} is a {model.task} model, expected {expected_task}.")
    return model


def _load_vgg(path: Path) -> nn.Module | None:
    if not weights_available(path):
        logger.warning("VGG11 weights unavailable at %s. Accuracy classification is disabled.", path)
        return None

    model = models.vgg11()
    model.classifier[6] = nn.Linear(4096, NUM_CLASSES)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def load_all_models() -> ModelRegistry:
    directory = settings.models_dir
    return ModelRegistry(
        det_speed=_load_yolo(directory / settings.det_speed_model, "detect"),
        det_accuracy=_load_yolo(directory / settings.det_accuracy_model, "detect"),
        cls_speed=_load_yolo(directory / settings.cls_speed_model, "classify"),
        cls_accuracy=_load_vgg(directory / settings.cls_accuracy_model),
        segment=_load_yolo(directory / settings.segment_model, "segment"),
    )
