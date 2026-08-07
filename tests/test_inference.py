import io
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch
from fastapi.testclient import TestClient
from PIL import Image

from api.services.loader import ModelRegistry
from main import create_app


def png(color="red", size=(12, 8)):
    with io.BytesIO() as buffer:
        Image.new("RGB", size, color).save(buffer, format="PNG")
        return buffer.getvalue()


def detection_results(images, **kwargs):
    return [
        SimpleNamespace(
            boxes=None,
            plot=lambda image=image: np.asarray(image)[:, :, ::-1].copy(),
        )
        for image in images
    ]


class PredictionRoutesTest(unittest.TestCase):
    def setUp(self):
        self.yolo = Mock()
        self.yolo.predict.side_effect = detection_results
        self.vgg = Mock(return_value=torch.tensor([
            [5.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 5.0, 0.0, 0.0, 0.0, 0.0],
        ]))
        app = create_app()
        app.state.models = ModelRegistry(
            det_speed=self.yolo, det_accuracy=self.yolo, cls_speed=self.yolo,
            cls_accuracy=self.vgg, segment=self.yolo,
        )
        self.client = TestClient(app)

    def tearDown(self):
        self.client.close()

    def test_detection_batch_calls_yolo_once_and_keeps_upload_order(self):
        response = self.client.post("/api/v1/predict/batch", files=[
            ("files", ("red.png", png("red"), "image/png")),
            ("files", ("blue.png", png("blue", (5, 10)), "image/png")),
        ], data={"confidence": "0.30", "iou": "0.50"})
        self.assertEqual(response.status_code, 200, response.text)
        results = response.json()["results"]
        self.assertEqual([result["filename"] for result in results], ["red.png", "blue.png"])
        self.assertEqual([result["prediction"]["task"] for result in results], ["detect", "detect"])
        self.yolo.predict.assert_called_once()
        images = self.yolo.predict.call_args.args[0]
        self.assertEqual([image.size for image in images], [(12, 8), (5, 10)])
        self.assertEqual(self.yolo.predict.call_args.kwargs["conf"], 0.30)
        self.assertEqual(self.yolo.predict.call_args.kwargs["iou"], 0.50)
        self.assertEqual(self.yolo.predict.call_args.kwargs["device"], "cpu")

    def test_vgg_batch_uses_one_stacked_forward_pass(self):
        response = self.client.post("/api/v1/predict/batch", files=[
            ("files", ("red.png", png("red"), "image/png")),
            ("files", ("blue.png", png("blue"), "image/png")),
        ], data={"task": "classify", "mode": "accuracy"})
        self.assertEqual(response.status_code, 200, response.text)
        results = response.json()["results"]
        self.assertEqual([result["prediction"]["top_label"] for result in results], ["Bird", "Cow"])
        self.vgg.assert_called_once()
        self.assertEqual(tuple(self.vgg.call_args.args[0].shape), (2, 3, 224, 224))

    def test_segmentation_returns_the_polygons_for_each_image(self):
        def segmentation_results(images, **kwargs):
            results = detection_results(images, **kwargs)
            for index, result in enumerate(results):
                result.names = {0: "cat", 1: "dog"}
                result.boxes = SimpleNamespace(
                    cls=torch.tensor([index]), conf=torch.tensor([0.8])
                )
                result.masks = SimpleNamespace(
                    xy=[np.array([[index, 1], [3, 4], [5, 6]])]
                )
            return results

        self.yolo.predict.side_effect = segmentation_results
        response = self.client.post("/api/v1/predict/batch", files=[
            ("files", ("cat.png", png("red"), "image/png")),
            ("files", ("dog.png", png("blue"), "image/png")),
        ], data={"task": "segment", "confidence": "0", "iou": "1"})
        self.assertEqual(response.status_code, 200, response.text)
        masks = [item["prediction"]["masks"][0] for item in response.json()["results"]]
        self.assertEqual([mask["label"] for mask in masks], ["cat", "dog"])
        self.assertEqual([mask["points"][0] for mask in masks], [[0, 1], [1, 1]])
        self.yolo.predict.assert_called_once()
        self.assertEqual(self.yolo.predict.call_args.kwargs["conf"], 0)
        self.assertEqual(self.yolo.predict.call_args.kwargs["iou"], 1)

    def test_single_predict_keeps_existing_response_shape(self):
        response = self.client.post(
            "/api/v1/predict", files={"file": ("test.png", png(), "image/png")}
        )
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["detections"], [])
        self.assertEqual(result["num_detections"], 0)
        self.assertTrue(result["annotated_image_b64"])

    def test_batch_validation_rejects_bad_inputs_before_running_model(self):
        endpoint = "/api/v1/predict/batch"
        upload = ("files", ("valid.png", png(), "image/png"))
        cases = [
            ([upload] * 9, {}, 422),
            ([upload], {"confidence": "-0.1"}, 422),
            ([upload], {"iou": "1.1"}, 422),
            ([upload, ("files", ("text.png", b"invalid", "image/png"))], {}, 422),
            ([("files", ("mismatch.jpg", png(), "image/jpeg"))], {}, 422),
            ([("files", ("large.png", png(size=(2001, 2000)), "image/png"))], {}, 422),
            ([("files", ("large.png", b"0" * (8 * 1024 * 1024 + 1), "image/png"))], {}, 413),
        ]
        for files, data, status in cases:
            with self.subTest(status=status, data=data):
                response = self.client.post(endpoint, files=files, data=data)
                self.assertEqual(response.status_code, status, response.text)
        self.yolo.predict.assert_not_called()

    def test_health_reports_loaded_and_unavailable_models(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {"status": "ok", "models_loaded": True, "models_unavailable": []},
        )

        self.client.app.state.models.cls_accuracy = None
        degraded = self.client.get("/health")
        self.assertEqual(degraded.status_code, 200)
        self.assertEqual(degraded.json()["models_unavailable"], ["cls_accuracy"])
        unavailable = self.client.post(
            "/api/v1/predict",
            files={"file": ("test.png", png(), "image/png")},
            data={"task": "classify", "mode": "accuracy"},
        )
        self.assertEqual(unavailable.status_code, 503)
