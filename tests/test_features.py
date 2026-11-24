import base64
import io
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
import torch.nn as nn
from fastapi.testclient import TestClient
from PIL import Image

from api.services.inference import normalize_label
from api.services.loader import ModelRegistry, _load_vgg
from api.services.metrics import metrics_collector
from main import create_app


def png(color=(60, 140, 80), size=(32, 32)):
    with io.BytesIO() as buffer:
        Image.new("RGB", size, color).save(buffer, format="PNG")
        return buffer.getvalue()


class TinyConvClassifier(nn.Module):
    """Minimal VGG-like module with `.features` conv layer to exercise real Grad-CAM."""

    def __init__(self, num_classes: int = 6):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),
            nn.ReLU(inplace=False),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Linear(8 * 4 * 4, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        return self.classifier(feat.flatten(1))


class NewFeaturesTest(unittest.TestCase):
    def setUp(self):
        metrics_collector.reset()
        self.yolo_speed = Mock()
        self.yolo_speed.names = {0: "Cow", 1: "Giraffle"}
        self.yolo_speed.predict.side_effect = self._fake_detect

        self.yolo_acc = Mock()
        self.yolo_acc.names = {0: "Cow", 1: "Giraffle"}
        self.yolo_acc.predict.side_effect = self._fake_detect

        self.cls_speed = Mock()
        self.cls_speed.names = {0: "Cat", 1: "Cow"}
        self.cls_speed.predict.side_effect = self._fake_classify

        self.vgg = TinyConvClassifier().eval()

        app = create_app()
        app.state.models = ModelRegistry(
            det_speed=self.yolo_speed,
            det_accuracy=self.yolo_acc,
            cls_speed=self.cls_speed,
            cls_accuracy=self.vgg,
            segment=self.yolo_acc,
        )
        self.client = TestClient(app)

    def tearDown(self):
        self.client.close()

    @staticmethod
    def _fake_detect(images, **kwargs):
        out = []
        for image in images:
            out.append(SimpleNamespace(
                names={0: "Cow", 1: "Giraffle"},
                boxes=SimpleNamespace(
                    cls=torch.tensor([1]),
                    conf=torch.tensor([0.91]),
                    xyxy=torch.tensor([[1.0, 2.0, 20.0, 24.0]]),
                ),
                plot=lambda image=image: np.asarray(image)[:, :, ::-1].copy(),
            ))
        return out

    @staticmethod
    def _fake_classify(images, **kwargs):
        return [
            SimpleNamespace(
                names={0: "Cat", 1: "Cow"},
                probs=SimpleNamespace(data=torch.tensor([0.1, 0.9])),
            )
            for _ in images
        ]

    def test_label_normalization_fixes_giraffle_typo(self):
        self.assertEqual(normalize_label("Giraffle"), "Giraffe")
        self.assertEqual(normalize_label("Cow"), "Cow")

        response = self.client.post(
            "/api/v1/predict",
            files={"file": ("giraffe.png", png(), "image/png")},
            data={"task": "detect", "mode": "speed"},
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["detections"][0]["label"], "Giraffe")

    def test_vgg11_generates_gradcam_overlay(self):
        response = self.client.post(
            "/api/v1/predict",
            files={"file": ("animal.png", png((120, 80, 40)), "image/png")},
            data={"task": "classify", "mode": "accuracy"},
        )
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertTrue(body["gradcam_applied"])
        raw_png = base64.b64decode(body["annotated_image_b64"])
        self.assertTrue(raw_png.startswith(b"\x89PNG\r\n\x1a\n"))

    def test_models_endpoint_lists_normalized_labels_and_runtimes(self):
        response = self.client.get("/api/v1/models")
        self.assertEqual(response.status_code, 200, response.text)
        payload = response.json()
        self.assertEqual(len(payload["models"]), 5)
        by_key = {m["key"]: m for m in payload["models"]}
        self.assertIn("Giraffe", by_key["det_speed"]["labels"])
        self.assertNotIn("Giraffle", by_key["det_speed"]["labels"])
        self.assertTrue(by_key["cls_accuracy"]["loaded"])
        self.assertEqual(by_key["cls_accuracy"]["runtime"], "pytorch")

    def test_compare_endpoint_runs_speed_and_accuracy(self):
        response = self.client.post(
            "/api/v1/compare",
            files={"file": ("cow.png", png(), "image/png")},
            data={"task": "detect"},
        )
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["task"], "detect")
        self.assertEqual(body["speed"]["detections"][0]["label"], "Giraffe")
        self.assertEqual(body["accuracy"]["detections"][0]["label"], "Giraffe")
        self.assertIsNone(body["accuracy_unavailable_reason"])

        seg_resp = self.client.post(
            "/api/v1/compare",
            files={"file": ("cow.png", png(), "image/png")},
            data={"task": "segment"},
        )
        self.assertEqual(seg_resp.status_code, 422)

    def test_compare_handles_missing_vgg_gracefully(self):
        self.client.app.state.models.cls_accuracy = None
        response = self.client.post(
            "/api/v1/compare",
            files={"file": ("cow.png", png(), "image/png")},
            data={"task": "classify"},
        )
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["speed"]["top_label"], "Cow")
        self.assertIsNone(body["accuracy"])
        self.assertTrue(body["accuracy_unavailable_reason"])

    def test_prometheus_metrics_increment_after_inference(self):
        self.client.post(
            "/api/v1/predict",
            files={"file": ("a.png", png(), "image/png")},
            data={"task": "detect", "mode": "speed"},
        )
        response = self.client.get("/metrics")
        self.assertEqual(response.status_code, 200)
        self.assertIn("text/plain", response.headers["content-type"])
        text = response.text
        self.assertIn("visionai_models_loaded 1", text)
        self.assertIn('visionai_requests_total{task="detect",mode="speed",status="ok"} 1', text)
        self.assertIn('visionai_images_processed_total{task="detect",mode="speed"} 1', text)
        self.assertIn('visionai_inference_duration_ms_count{task="detect",mode="speed"} 1', text)

    def test_onnx_loader_falls_back_when_onnx_missing(self):
        from pathlib import Path

        with patch("api.services.loader.settings.use_onnx", True):
            result = _load_vgg(Path("models/nonexistent_vgg11.pt"))
            self.assertIsNone(result)
