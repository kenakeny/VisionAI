import time

import torch
from PIL import Image as PILImage
from torchvision import transforms

from api.config import settings
from api.schemas.requests import Task
from api.schemas.responses import (
    BoundingBox,
    ClassificationResponse,
    ClassificationResult,
    DetectionResponse,
    MaskPolygon,
    Prediction,
    SegmentationResponse,
)
from api.services.gradcam import generate_gradcam_overlays
from api.services.image_utils import numpy_bgr_to_base64, pil_to_base64
from api.services.loader import VGG_CLASS_NAMES

LABEL_ALIASES = {"Giraffle": "Giraffe"}


def normalize_label(label: str) -> str:
    return LABEL_ALIASES.get(label, label)

# Identical to app.py — ImageNet normalisation for VGG11.
VGG_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def run_batch(
    model,
    model_key: str,
    model_name: str,
    task: Task,
    images: list[PILImage.Image],
    confidence: float,
    iou: float,
) -> tuple[float, list[Prediction]]:
    start = time.perf_counter()
    if model_key == "cls_accuracy":
        inputs = torch.stack([VGG_TRANSFORM(image) for image in images])
        gradcam_result = generate_gradcam_overlays(model, inputs, images)
        if gradcam_result is not None:
            values, overlays = gradcam_result
            gradcam_applied = True
        else:
            with torch.inference_mode():
                values = model(inputs).softmax(dim=1).tolist()
            overlays = images
            gradcam_applied = False
        elapsed = (time.perf_counter() - start) * 1000
        per_image = elapsed / len(images)
        predictions = [
            _classification(
                overlay, VGG_CLASS_NAMES, probabilities, model_name, per_image,
                gradcam_applied=gradcam_applied,
            )
            for overlay, probabilities in zip(overlays, values, strict=True)
        ]
        return round(elapsed, 2), predictions

    options = {"device": settings.device}
    if task != Task.classify:
        options.update({"conf": confidence, "iou": iou})
    results = model.predict(images, verbose=False, **options)
    elapsed = (time.perf_counter() - start) * 1000
    if len(results) != len(images):
        raise RuntimeError("The model returned a different number of results than inputs.")
    per_image = elapsed / len(images)
    if task == Task.classify:
        predictions = [
            _classification(image, result.names, result.probs.data.tolist(), model_name, per_image)
            for image, result in zip(images, results, strict=True)
        ]
    elif task == Task.detect:
        predictions = [_detection(result, model_name, per_image) for result in results]
    else:
        predictions = [_segmentation(result, model_name, per_image) for result in results]
    return round(elapsed, 2), predictions


def _classification(
    image, names, probabilities, model_name, elapsed_ms, *, gradcam_applied: bool = False
) -> ClassificationResponse:
    indices = sorted(range(len(probabilities)), key=probabilities.__getitem__, reverse=True)
    classes = [
        ClassificationResult(label=normalize_label(names[i]), confidence=round(probabilities[i], 4))
        for i in indices
    ]
    return ClassificationResponse(
        task="classify",
        model_used=model_name,
        inference_ms=round(elapsed_ms, 2),
        top_label=classes[0].label,
        top_confidence=classes[0].confidence,
        all_classes=classes,
        annotated_image_b64=pil_to_base64(image),
        gradcam_applied=gradcam_applied,
    )


def _detection(result, model_name, elapsed_ms) -> DetectionResponse:
    detections = []
    if result.boxes is not None:
        for cls_id, confidence, coords in zip(
            result.boxes.cls.tolist(),
            result.boxes.conf.tolist(),
            result.boxes.xyxy.tolist(),
        ):
            x1, y1, x2, y2 = (round(value, 2) for value in coords)
            detections.append(BoundingBox(
                label=normalize_label(result.names[int(cls_id)]), confidence=round(confidence, 4),
                x1=x1, y1=y1, x2=x2, y2=y2,
            ))
    return DetectionResponse(
        task="detect",
        model_used=model_name,
        inference_ms=round(elapsed_ms, 2),
        num_detections=len(detections),
        detections=detections,
        annotated_image_b64=numpy_bgr_to_base64(result.plot()),
    )


def _segmentation(result, model_name, elapsed_ms) -> SegmentationResponse:
    masks = []
    if result.masks is not None and result.boxes is not None:
        for polygon, cls_id, confidence in zip(
            result.masks.xy, result.boxes.cls.tolist(), result.boxes.conf.tolist()
        ):
            masks.append(MaskPolygon(
                label=normalize_label(result.names[int(cls_id)]), confidence=round(confidence, 4),
                points=[[round(float(x), 2), round(float(y), 2)] for x, y in polygon],
            ))
    return SegmentationResponse(
        task="segment",
        model_used=model_name,
        inference_ms=round(elapsed_ms, 2),
        num_detections=len(masks),
        masks=masks,
        annotated_image_b64=numpy_bgr_to_base64(result.plot()),
    )
