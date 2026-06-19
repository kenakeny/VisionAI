import time

import torch
from PIL import Image as PILImage
from torchvision import transforms
from ultralytics import YOLO
import cv2
from api.schemas.responses import (
    BoundingBox,
    ClassificationResponse,
    ClassificationResult,
    DetectionResponse,
    MaskPolygon,
    SegmentationResponse,
)
from api.services.image_utils import numpy_bgr_to_base64, pil_to_base64
from api.services.loader import VGG_CLASS_NAMES

# Identical to app.py — ImageNet normalisation for VGG11
VGG_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# Maps internal registry key → human-readable model name for responses
MODEL_NAME_MAP = {
    "det_speed": "DetB1",
    "det_accuracy": "DetA1",
    "cls_speed": "ClassB1",
    "cls_accuracy": "VGG11",
    "segment": "SegmentA",
}


def run_detection(
    model: YOLO,
    model_key: str,
    image: PILImage.Image,
    conf: float,
    iou: float,
) -> DetectionResponse:
    t0 = time.perf_counter()
    results = model.predict(image, conf=conf, iou=iou, verbose=False)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    orig_w, orig_h = image.size  # PIL gives (width, height)
    annotated = results[0].plot()  # BGR numpy, 640×640 or similar
    annotated_resized = cv2.resize(annotated, (orig_w, orig_h))
    annotated_b64 = numpy_bgr_to_base64(annotated_resized)

    boxes = results[0].boxes
    detections: list[BoundingBox] = []
    if boxes is not None and len(boxes) > 0:
        for cls_id, conf_val, xyxy in zip(
            boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist()
        ):
            detections.append(BoundingBox(
                label=model.names[int(cls_id)],
                confidence=round(conf_val, 4),
                x1=round(xyxy[0], 2),
                y1=round(xyxy[1], 2),
                x2=round(xyxy[2], 2),
                y2=round(xyxy[3], 2),
            ))

    return DetectionResponse(
        task="detect",
        model_used=MODEL_NAME_MAP[model_key],
        inference_ms=round(elapsed_ms, 2),
        num_detections=len(detections),
        detections=detections,
        annotated_image_b64=annotated_b64,
    )


def run_classification(
    model,
    model_key: str,
    image: PILImage.Image,
) -> ClassificationResponse:
    if model_key == "cls_accuracy":
        # VGG11 path — standard PyTorch forward pass
        t0 = time.perf_counter()
        tensor = VGG_TRANSFORM(image).unsqueeze(0)
        with torch.no_grad():
            output = model(tensor)
            probs = torch.softmax(output[0], dim=0)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        top_probs, top_idxs = probs.topk(len(VGG_CLASS_NAMES))
        all_classes = [
            ClassificationResult(
                label=VGG_CLASS_NAMES[i.item()],
                confidence=round(p.item(), 4),
            )
            for p, i in zip(top_probs, top_idxs)
        ]
    else:
        # YOLO classification path — results[0].probs, not .boxes
        t0 = time.perf_counter()
        results = model.predict(image, verbose=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        probs_data = results[0].probs.data.tolist()
        names = model.names
        all_classes = sorted(
            [
                ClassificationResult(
                    label=names[i], confidence=round(float(p), 4))
                for i, p in enumerate(probs_data)
            ],
            key=lambda x: x.confidence,
            reverse=True,
        )

    return ClassificationResponse(
        task="classify",
        model_used=MODEL_NAME_MAP[model_key],
        inference_ms=round(elapsed_ms, 2),
        top_label=all_classes[0].label,
        top_confidence=all_classes[0].confidence,
        all_classes=all_classes,
        # no overlay for classification
        annotated_image_b64=pil_to_base64(image),
    )


def run_segmentation(
    model: YOLO,
    image: PILImage.Image,
    conf: float,
    iou: float,
) -> SegmentationResponse:
    t0 = time.perf_counter()
    results = model.predict(image, conf=conf, iou=iou, verbose=False)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    orig_w, orig_h = image.size  # PIL gives (width, height)
    annotated = results[0].plot()  # BGR numpy, 640×640 or similar
    annotated_resized = cv2.resize(annotated, (orig_w, orig_h))
    annotated_b64 = numpy_bgr_to_base64(annotated_resized)

    masks_out: list[MaskPolygon] = []
    result = results[0]
    if result.masks is not None and result.boxes is not None:
        for seg_xy, cls_id, conf_val in zip(
            result.masks.xy,
            result.boxes.cls.tolist(),
            result.boxes.conf.tolist(),
        ):
            masks_out.append(MaskPolygon(
                label=model.names[int(cls_id)],
                confidence=round(conf_val, 4),
                points=[[round(float(x), 2), round(float(y), 2)]
                        for x, y in seg_xy],
            ))

    return SegmentationResponse(
        task="segment",
        model_used="SegmentA",
        inference_ms=round(elapsed_ms, 2),
        num_detections=len(masks_out),
        masks=masks_out,
        annotated_image_b64=annotated_b64,
    )
