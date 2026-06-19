from enum import Enum

from pydantic import BaseModel, Field


class Task(str, Enum):
    detect = "detect"
    classify = "classify"
    segment = "segment"


class Mode(str, Enum):
    speed = "speed"
    accuracy = "accuracy"


class InferenceParams(BaseModel):
    """Form-compatible parameters for the /predict endpoint."""
    task: Task = Task.detect
    mode: Mode = Mode.accuracy
    confidence: float = Field(default=0.25, ge=0.01, le=1.0)
    iou: float = Field(default=0.45, ge=0.10, le=0.90)
