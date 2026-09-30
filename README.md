# VisionAI

VisionAI detects animals, classifies images, and segments animal instances. Open the FastAPI workspace to upload and analyze up to eight images with a shared task and model. The repository also contains the original Streamlit interface, training notebooks, and an MLflow logging script.

## Screenshots

### Batch Detection (`DetA1` — Accuracy mode)
![VisionAI Detection Workbench — Cow](docs/screenshots/workbench-detect-cow.png)

![VisionAI Detection Workbench — Batch Queue (Sheep)](docs/screenshots/workbench-detect-batch.png)

### Image Classification (`VGG11` — Accuracy mode)
![VisionAI Classification Workbench — VGG11](docs/screenshots/workbench-classify-vgg11.png)

## Start the workspace

Install [Git LFS](https://git-lfs.com/), then run these commands from the repository root. They assume a working Docker engine with Compose.

```sh
git lfs install
git lfs pull
docker compose up --build
```

| Service | Address |
| --- | --- |
| VisionAI workspace | [localhost:8000](http://localhost:8000/) |
| Interactive API docs | [localhost:8000/docs](http://localhost:8000/docs) |
| API health | [localhost:8000/health](http://localhost:8000/health) |
| MLflow | [localhost:5000](http://localhost:5000/) |

Compose mounts `models/` read-only. Check that it contains actual checkpoint files after the Git LFS download. If `vgg11.pt` is missing or still an LFS pointer, the server starts with the four YOLO models and reports `cls_accuracy` in `models_unavailable` at `/health`. Classification in Accuracy mode returns HTTP 503 until the checkpoint is installed and the API is restarted. Use Speed mode for classification while the checkpoint is unavailable. A missing required YOLO checkpoint stops startup.

### Run directly with Python

Python 3.11 is used by the Docker image. From the repository root, activate a virtual environment and install the API dependencies.

```sh
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-api.txt
python -m uvicorn main:app --reload
```

Defaults work without a `.env` file, running inference on CPU (`DEVICE=cpu`). Use `.env.example` as a template for local overrides. Set `DET_SPEED_MODEL=DetB1.pt` if an older `.env` points to `DetA2.pt`, which is a segmentation model.

## Models

| Task | Mode | Default checkpoint | Labels |
| --- | --- | --- | --- |
| Detect | Accuracy | `DetA1.pt` | Eight detection classes |
| Detect | Speed | `DetB1.pt` | Eight detection classes |
| Classify | Accuracy | `vgg11.pt` | Bird, Cow, Deer, Giraffe, Pig, Sheep |
| Classify | Speed | `ClassB1.pt` | Bear, Cat, Cow, Dog, Gorilla, Leopard, Lion, Rabbit, Sheep, Tiger |
| Segment | Either | `SegmentA.pt` | Cat, Frog, Parrot |

The detection checkpoints label Cat, Cow, Deer, Dog, Elephant, Giraffe (stored as `Giraffle`), Pig, and Sheep. The original project reports validation mAP50 of 0.814 for DetA1 and validation accuracy of 78.38% for VGG11. These metrics measure different tasks.

## Inference API

Both endpoints accept multipart form data with `task` (`detect`, `classify`, or `segment`) and `mode` (`speed` or `accuracy`). The defaults are `detect` and `accuracy`. Optional detection and segmentation fields are `confidence` (0–1, default 0.25) and `iou` (0–1, default 0.45).

Upload JPEG, PNG, WebP, or BMP images. Each image may be up to 8 MiB and 4 million pixels. The batch endpoint accepts 1–8 images, uses the same settings for the entire batch, and rejects an invalid batch before running its predictions.

### Single image

```sh
curl -X POST http://localhost:8000/api/v1/predict \
  -F "file=@cow.jpg" \
  -F "task=detect" \
  -F "mode=accuracy"
```

The response includes the model name, inference time, task-specific predictions, and a base64 PNG. Detection includes bounding boxes in pixel coordinates. Classification includes ranked classes and returns a PNG of the input. Segmentation includes mask polygons.

### Batch of images

```sh
curl -X POST http://localhost:8000/api/v1/predict/batch \
  -F "files=@cow.jpg" \
  -F "files=@sheep.png" \
  -F "task=detect" \
  -F "mode=speed"
```

The response contains total model time in `inference_ms` for the batch and a `results` array in upload order. Each item contains `filename` and a `prediction` with the same fields as the single-image response. Each result stays associated with its upload position even if filenames repeat. Each prediction reports the average model time per image in the batch. Use `curl.exe` on Windows PowerShell and enter each command on one line.

## Training and experiment tracking

- `notebooks/detection_and_vgg11_classification.ipynb` and `notebooks/yolo_detection_classification_segmentation.ipynb` contain the original training experiments. Update their machine-specific dataset paths before rerunning them.
- `configs/animal_detection_dataset.yaml` defines the 8-class Roboflow animal detection dataset schema.
- `stats/` holds the saved training plots and confusion matrices.
- `app.py` is the original Streamlit app. Install `requirements.txt` in a separate environment and run `python -m streamlit run app.py`.
- From the repository root, run `python -m scripts.log_mlflow` to create retrospective MLflow runs. The script uses `./mlruns` by default. Set `MLFLOW_TRACKING_URI=http://localhost:5000` for the Compose tracking server. Each execution creates new runs.

## Tests & CI/CD

From the API environment, run the regression tests. They verify upload validation, result order, the single-image contract, health reporting, and that each batch calls the model once.

```sh
python -m pip install httpx
python -m unittest discover -s tests -v
```

GitHub Actions (`.github/workflows/ci.yml`) runs syntax checks, the unit test suite, and a Docker build on pull requests and pushes to `main`. Pushes to `main` also publish the container image to GitHub Container Registry (`ghcr.io`).

## Project layout

| Path | Contents |
| --- | --- |
| `main.py` | FastAPI app and model startup |
| `api/` | API routes, schemas, model loading, and inference |
| `static/` | Browser workspace |
| `models/` | Git LFS checkpoints |
| `configs/` | YOLO dataset configuration |
| `notebooks/` | Original training and evaluation notebooks |
| `docs/screenshots/` | Live workbench UI screenshots |
| `scripts/log_mlflow.py` | Experiment logging |
| `.github/workflows/ci.yml` | Automated tests and Docker CI/CD |
