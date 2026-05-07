# Animal Detection and Classification Project

This project implements animal detection, segmentation, and classification using = computer vision models. It features a Streamlit web application for interactive model testing and comparison.

## Features

- **Object Detection & Segmentation**: Using YOLOv8 models for detecting and segmenting animals in images
- **Image Classification**: VGG11-based classifier for identifying animal species
- **Interactive Web App**: Streamlit interface for uploading images and running predictions
- **Model Comparison**: Compare performance across different models
- **Training Results**: Visualization of training statistics and confusion matrices

## Models

### YOLO Models
- **DetA1, DetA2**: Detection models
- **DetB1, DetB2**: Detection models
- **ClassA, ClassA2**: Classification models
- **ClassB1, ClassB2**: Classification models
- **SegmentA**: Segmentation model

### VGG Classifier
- VGG11 fine-tuned for 6 animal classes: Bird, Cow, Deer, Giraffe, Pig, Sheep

## Datasets

The project uses several animal datasets from Roboflow:
- Animal-Recognition-1
- AnimalsDataset1
- AnimalsVGG
- animalYolo

Each dataset includes train/validation/test splits with images and annotations.

## Installation

1. Clone the repository:
```bash
git clone https://github.com/your-username/your-repo.git
cd your-repo
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download the model weights and place them in the `models/` directory.

## Usage

### Web Application
Run the Streamlit app:
```bash
streamlit run app.py
```

Navigate through the app to:
- Upload images
- Select models
- View predictions and statistics

### Training
Use the provided Jupyter notebooks for training:
- `SubteamA.ipynb`
- `Team_B_Detection_and_classification.ipynb`

## Project Structure

```
├── app.py                 # Streamlit web application
├── data-1.yaml           # YOLO dataset configuration
├── models/               # Trained model weights
├── Datasets/             # Training datasets
├── runs/                 # Training logs and results
├── stats/                # Model performance statistics
├── visGroup6/            # Additional visualizations
└── *.ipynb               # Jupyter notebooks for training
```

## Requirements

- Python 3.8+
- PyTorch
- Ultralytics YOLO
- Streamlit
- OpenCV
- PIL
- NumPy

## Results

Training results and confusion matrices are available in the `stats/` folder and can be viewed in the web app.

## License

This project is licensed under the terms specified in the LICENSE file.

## Contributing

Contributions are welcome! Please open an issue or submit a pull request. 
