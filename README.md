# VisionAI

Multi-task animal recognition system with production-grade FastAPI serving, Docker deployment, and MLflow experiment tracking.

**Tasks:** Object detection · Image classification · Instance segmentation  
**Classes:** Bird, Cat, Cow, Deer, Dog, Elephant, Giraffe, Pig, Sheep (8 for YOLO, 6 for VGG11)  
**Hardware used for training:** NVIDIA RTX 4050 Laptop GPU (6 GB VRAM)

---

## Problem Statement

Given an image containing one or more animals, the system must detect, classify and segment.

---

## Model Performance

| Model | Task | Architecture | Val Metric | Size |
|-------|------|--------------|------------|------|
| DetA1 | Detection | YOLOv8s | mAP50 = 0.814 | 22 MB |
| DetB1 | Detection | YOLOv12n | — | 5.3 MB |
| ClassB1 | Classification | YOLO11n-cls | — | 3.1 MB |
| VGG11 | Classification | VGG11 | val_acc = 78.38% | 492 MB |
| SegmentA | Segmentation | YOLOv8n-seg | — | 6.5 MB |

VGG11 training details: 60 epochs, Adam (lr=1e-4, weight_decay=1e-4), ReduceLROnPlateau scheduler, 16 batch size, 224×224 input. Best validation accuracy at epoch 15.

---

## Project Structure

```
VisionAI/
├── api/
│   ├── main.py               # FastAPI app factory + lifespan
│   ├── config.py             # pydantic_settings config
│   ├── dependencies.py       # model resolver, rate limiter
│   ├── schemas/
│   │   ├── requests.py       # Task / Mode enums, form params
│   │   └── responses.py      # typed response models
│   ├── services/
│   │   ├── loader.py         # ModelRegistry + load_all_models()
│   │   ├── inference.py      # run_detection/classification/segmentation
│   │   └── image_utils.py    # decode_upload, pil/numpy → base64
│   └── routes/
│       ├── health.py         # GET /health
│       └── inference.py      # POST /api/v1/predict
├── scripts/
│   └── log_mlflow.py         # retroactive MLflow logging
├── models/                   # trained weights 
├── stats/                    # training curves and confusion matrices
├── app.py                    # original Streamlit interface 
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── requirements.txt
└── DECISIONS.md              # architectural decisions log
```

---

## Running with Docker

```bash
# 1. Copy environment config
cp .env.example .env

# 2. Build and start all services (FastAPI + MLflow + Streamlit)
docker-compose up --build

# Services:
#   FastAPI:   http://localhost:8000
#   Swagger:   http://localhost:8000/docs
#   MLflow:    http://localhost:5000
#   Streamlit: http://localhost:8501
```

---

## API Usage

### Health check
```bash
curl http://localhost:8000/health
```
```json
{"status": "ok", "models_loaded": true}
```

### Detection — accuracy mode (DetA1, mAP50=0.814)
```bash
curl -X POST http://localhost:8000/api/v1/predict \
  -F "file=@cow.jpg" \
  -F "task=detect" \
  -F "mode=accuracy"
```
```json
{
  "task": "detect",
  "model_used": "DetA1",
  "inference_ms": 312.4,
  "num_detections": 2,
  "detections": [
    {"label": "Cow", "confidence": 0.91, "x1": 45.2, "y1": 112.8, "x2": 380.1, "y2": 490.3}
  ],
  "annotated_image_b64": "iVBORw0KGgo..."
}
```

### Classification — accuracy mode (VGG11, val_acc=78.38%)
```bash
curl -X POST http://localhost:8000/api/v1/predict \
  -F "file=@deer.jpg" \
  -F "task=classify" \
  -F "mode=accuracy"
```

### Segmentation
```bash
curl -X POST http://localhost:8000/api/v1/predict \
  -F "file=@animals.jpg" \
  -F "task=segment" \
  -F "confidence=0.3"
```

### Speed mode (lower latency, smaller model)
```bash
curl -X POST http://localhost:8000/api/v1/predict \
  -F "file=@image.jpg" \
  -F "task=detect" \
  -F "mode=speed"     # routes to DetB1 instead of DetA1
```

Full interactive docs at `http://localhost:8000/docs`.

---

## Experiment Tracking (MLflow)

Log all trained model runs retroactively:
```bash
python scripts/log_mlflow.py
```

Then open `http://localhost:5000` to compare models across tasks. Each run includes the model weights, training curves, and confusion matrix as artifacts.

---

## Design Decisions

See [DECISIONS.md](DECISIONS.md) for the full reasoning behind every architectural choice: why FastAPI over Flask, why lifespan over per-request loading, why volume mount over COPY, why slowapi for rate limiting, and more.

---

## What I Would Improve Next

1. **ProcessPoolExecutor for true inference parallelism** — `run_in_executor` with the default `ThreadPoolExecutor` shares one Python process. True parallel inference across cores requires `ProcessPoolExecutor` + model serialisation (or separate worker processes).

2. **ONNX export for faster CPU inference** — VGG11 at 492 MB on CPU is the bottleneck. Exporting to ONNX and running via `onnxruntime` typically gives 2–3× latency improvement on CPU with no accuracy loss.

3. **Pull model weights from MLflow at container startup** — instead of volume mounting, the container could download the registered model version from MLflow on startup. This separates model versioning from deployment configuration.

4. **Input validation on image dimensions** — very large images (e.g., 8K) could cause OOM on inference. Adding a max-dimension check with automatic resize before inference would harden the API.

5. **Structured logging with request IDs** — each `/predict` call should log task, model, inference_ms, and a request UUID so latency regressions can be traced.
6. ** Better models ** - The models here can be better ngl
