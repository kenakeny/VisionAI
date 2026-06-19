from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models
from ultralytics import YOLO

from api.config import settings

VGG_CLASS_NAMES = ["Bird", "Cow", "Deer", "Giraffe", "Pig", "Sheep"]
NUM_CLASSES = len(VGG_CLASS_NAMES)


@dataclass
class ModelRegistry:
    det_speed: YOLO       # DetB1 — fast detection
    det_accuracy: YOLO    # DetA1 — best detection (mAP50=0.814)
    cls_speed: YOLO       # ClassB1 — fast YOLO classification
    cls_accuracy: nn.Module  # VGG11 — best classification (val_acc=78.38%)
    segment: YOLO         # SegmentA — segmentation


def _load_yolo(path: Path) -> YOLO:
    if not path.exists():
        raise FileNotFoundError(f"Model weights not found: {path}")
    return YOLO(str(path))


def _load_vgg(path: Path) -> nn.Module:
    if not path.exists():
        raise FileNotFoundError(f"VGG weights not found: {path}")
    m = models.vgg11()
    m.classifier[6] = nn.Linear(4096, NUM_CLASSES)
    # weights_only=True silences the PyTorch 2.4+ FutureWarning for state dicts
    m.load_state_dict(torch.load(str(path), map_location="cpu", weights_only=True))
    m.eval()
    return m


def load_all_models() -> ModelRegistry:
    """
    Load all routed models into a registry at startup.
    Only the 5 models that can actually be served are loaded — avoids pulling
    400 MB+ of weights for models never called in production.
    """
    d = settings.models_dir
    return ModelRegistry(
        det_speed=_load_yolo(d / settings.det_speed_model),
        det_accuracy=_load_yolo(d / settings.det_accuracy_model),
        cls_speed=_load_yolo(d / settings.cls_speed_model),
        cls_accuracy=_load_vgg(d / settings.cls_accuracy_model),
        segment=_load_yolo(d / settings.segment_model),
    )
