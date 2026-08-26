"""
Retroactive MLflow logging for VisionAI trained models.

Run once after training is complete:
    python scripts/log_mlflow.py

Logs one MLflow run per model with:
  - Parameters: architecture, dataset, num_classes, img_size, optimizer, etc.
  - Metrics: mAP50, val_acc where known from notebook outputs
  - Artifacts: model weights file, results PNG, confusion matrix PNG

This script does NOT modify the training notebooks.
"""

import sys
from pathlib import Path

import mlflow

# Allow importing api.config without installing the package
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from api.config import settings  # noqa: E402

# ---------------------------------------------------------------------------
# Training run registry
# Metrics and params extracted manually from the notebooks/ experiment notebooks
# ---------------------------------------------------------------------------
MODEL_RUNS = [
    {
        "run_name": "DetA1",
        "task": "object_detection",
        "params": {
            "architecture": "YOLOv8s",
            "dataset": "Animal-Recognition-1",
            "num_classes": 8,
            "classes": "Cat,Cow,Deer,Dog,Elephant,Giraffle,Pig,Sheep",
            "img_size": 512,
            "epochs": 60,
            "batch_size": 32,
            "augmentation": "rotation10,translate0.1,scale0.3,hsv,mosaic,mixup",
        },
        "metrics": {
            "mAP50": 0.814,
            "inference_ms_per_image": 47.5,
        },
        "weights": "models/DetA1.pt",
        "stats": {
            "results": "stats/ResultsDetA1.png",
            "confusion_matrix": "stats/MatrixDetA1.png",
        },
    },
    {
        "run_name": "DetA2",
        "task": "segmentation",
        "params": {
            "architecture": "YOLOv8",
            "dataset": "Animal-Recognition-1",
            "num_classes": 1,
            "classes": "Animal",
            "img_size": 512,
        },
        "metrics": {},
        "weights": "models/DetA2.pt",
        "stats": {
            "results": "stats/ResultsDetA2.png",
            "confusion_matrix": "stats/MatrixDetA2.png",
        },
    },
    {
        "run_name": "DetB1",
        "task": "object_detection",
        "params": {
            "architecture": "YOLOv12n",
            "dataset": "Animal-Recognition-2",
            "num_classes": 8,
            "img_size": 640,
            "epochs": 100,
        },
        "metrics": {},
        "weights": "models/DetB1.pt",
        "stats": {
            "results": "stats/ResultsDetB1.png",
            "confusion_matrix": "stats/MatrixDetB1.png",
        },
    },
    {
        "run_name": "DetB2",
        "task": "segmentation",
        "params": {
            "architecture": "YOLOv8",
            "dataset": "Animal-Recognition-2",
            "num_classes": 3,
            "classes": "Cat,Frog,Parrot",
            "img_size": 640,
        },
        "metrics": {},
        "weights": "models/DetB2.pt",
        "stats": {
            "results": "stats/ResultsDetB2.png",
            "confusion_matrix": "stats/MatrixDetB2.png",
        },
    },
    {
        "run_name": "ClassA",
        "task": "classification",
        "params": {
            "architecture": "YOLOv8s-cls",
            "dataset": "animalYolo",
            "num_classes": 6,
            "classes": "Bird,Cow,Deer,Giraffe,Pig,Sheep",
            "img_size": 640,
            "epochs": 100,
            "batch_size": 2,
        },
        "metrics": {},
        "weights": "models/ClassA.pt",
        "stats": {
            "results": "stats/ResultsClassA.png",
            "confusion_matrix": "stats/MatrixClassA.png",
        },
    },
    {
        "run_name": "ClassB1",
        "task": "classification",
        "params": {
            "architecture": "YOLO11n-cls",
            "dataset": "animalYolo",
            "num_classes": 10,
            "classes": "Bear,Cat,Cow,Dog,Gorilla,Leopard,Lion,Rabbit,Sheep,Tiger",
            "img_size": 640,
            "epochs": 100,
        },
        "metrics": {},
        "weights": "models/ClassB1.pt",
        "stats": {
            "results": "stats/ResultsClassB1.png",
            "confusion_matrix": "stats/MatrixClassB1.png",
        },
    },
    {
        "run_name": "ClassB2",
        "task": "classification",
        "params": {
            "architecture": "YOLO26n-cls",
            "dataset": "animalYolo",
            "num_classes": 10,
            "classes": "Bear,Cat,Cow,Dog,Gorilla,Leopard,Lion,Rabbit,Sheep,Tiger",
            "img_size": 640,
        },
        "metrics": {},
        "weights": "models/ClassB2.pt",
        "stats": {
            "results": "stats/ResultsClassB2.png",
            "confusion_matrix": "stats/MatrixClassB2.png",
        },
    },
    {
        "run_name": "VGG11",
        "task": "classification",
        "params": {
            "architecture": "VGG11",
            "pretrained_backbone": False,
            "dataset": "AnimalsVGG",
            "num_classes": 6,
            "classes": "Bird,Cow,Deer,Giraffe,Pig,Sheep",
            "img_size": 224,
            "epochs": 60,
            "batch_size": 16,
            "optimizer": "Adam",
            "lr": 1e-4,
            "weight_decay": 1e-4,
            "scheduler": "ReduceLROnPlateau",
            "augmentation": "HFlip0.5,Rotation15,ColorJitter",
        },
        "metrics": {
            "val_accuracy": 0.7838,
            "train_accuracy": 0.9586,
            "best_epoch": 15,
        },
        "weights": "models/vgg11.pt",
        "stats": {
            "results": "stats/ResultsVGG.png",
            "confusion_matrix": "stats/MatrixVGG.png",
        },
    },
    {
        "run_name": "SegmentA",
        "task": "segmentation",
        "params": {
            "architecture": "YOLOv8n-seg",
            "dataset": "animals-segmentation-and-detection",
            "num_classes": 3,
            "classes": "Cat,Frog,Parrot",
            "checkpoint_alias_of": "DetB2",
            "img_size": 416,
            "epochs": 160,
            "batch_size": 16,
            "annotation_format": "COCO_converted_to_YOLO",
        },
        "metrics": {},
        "weights": "models/SegmentA.pt",
        "stats": {
            "results": "stats/ResultsDetB2.png",
            "confusion_matrix": "stats/MatrixDetB2.png",
        },
    },
]


def log_all(tracking_uri: str, experiment_name: str) -> None:
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    for entry in MODEL_RUNS:
        with mlflow.start_run(run_name=entry["run_name"]):
            mlflow.set_tag("task", entry["task"])

            mlflow.log_params(entry["params"])

            for key, value in entry["metrics"].items():
                mlflow.log_metric(key, value)

            weights_path = Path(entry["weights"])
            if weights_path.is_file() and weights_path.stat().st_size > 1024:
                mlflow.log_artifact(str(weights_path), artifact_path="weights")
            else:
                print(f"  [WARN] checkpoint missing or not downloaded: {weights_path}")

            for name, path_str in entry["stats"].items():
                p = Path(path_str)
                if p.exists():
                    mlflow.log_artifact(str(p), artifact_path="stats")

        print(f"  Logged: {entry['run_name']} ({entry['task']})")


if __name__ == "__main__":
    uri = settings.mlflow_tracking_uri
    experiment = settings.mlflow_experiment_name
    print(f"Logging to MLflow at {uri}, experiment '{experiment}'\n")
    log_all(uri, experiment)
    print("\nDone. Open the MLflow UI to review runs.")
