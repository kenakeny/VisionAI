from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field


class BoundingBox(BaseModel):
    label: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


class MaskPolygon(BaseModel):
    label: str
    confidence: float
    points: list[list[float]]  # [[x, y], ...]


class ClassificationResult(BaseModel):
    label: str
    confidence: float


class DetectionResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    task: Literal["detect"]
    model_used: str
    inference_ms: float
    num_detections: int
    detections: list[BoundingBox]
    annotated_image_b64: str


class ClassificationResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    task: Literal["classify"]
    model_used: str
    inference_ms: float
    top_label: str
    top_confidence: float
    all_classes: list[ClassificationResult]
    annotated_image_b64: str  # Grad-CAM overlay for PyTorch VGG11, or input PNG
    gradcam_applied: bool = False


class SegmentationResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    task: Literal["segment"]
    model_used: str
    inference_ms: float
    num_detections: int
    masks: list[MaskPolygon]
    annotated_image_b64: str


Prediction = Annotated[
    DetectionResponse | ClassificationResponse | SegmentationResponse,
    Field(discriminator="task"),
]


class BatchPrediction(BaseModel):
    filename: str
    prediction: Prediction


class BatchResponse(BaseModel):
    inference_ms: float
    results: list[BatchPrediction]


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    models_unavailable: list[str] = Field(default_factory=list)


class ModelInfo(BaseModel):
    key: str
    name: str
    task: str
    mode: str
    checkpoint: str
    loaded: bool
    runtime: str
    labels: list[str] = Field(default_factory=list)


class ModelsResponse(BaseModel):
    device: str
    models: list[ModelInfo]


class CompareResponse(BaseModel):
    task: Literal["detect", "classify"]
    filename: str
    speed: Prediction
    accuracy: Prediction | None = None
    accuracy_unavailable_reason: str | None = None
