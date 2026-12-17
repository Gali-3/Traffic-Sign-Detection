
# Traffic Sign Detection and Classification

**DataMites Project: PRAICP-1002**

A machine learning project that identifies and classifies traffic signs into 43 categories using image processing, Histogram of Oriented Gradients (HOG), and a NumPy-based multiclass Softmax classifier.

## Project Overview

Traffic sign recognition is an important computer vision task for intelligent transportation systems and driver-assistance applications.

This project builds an image classification pipeline that:
- Inspects and validates the traffic sign dataset.
- Preprocesses traffic sign images.
- Extracts visual features using a custom HOG implementation.
- Trains a multiclass Softmax classifier.
- Evaluates performance on the official test dataset.
- Predicts the class of an individual traffic sign image.

## Dataset

The project uses the traffic sign dataset supplied for the DataMites project.

| Dataset | Images |
|---|---:|
| Training dataset | 39,209 |
| Official test dataset | 12,630 |
| Number of classes | 43 |

The dataset includes image paths, dimensions, region-of-interest coordinates, and class IDs.

The dataset files are not included in this repository. Place the extracted dataset in the following structure:

```text
data/
└── extracted/
    ├── Train/
    ├── Test/
    ├── Meta/
    ├── Train.csv
    ├── Test.csv
    └── Meta.csv
```

## Technology Stack

- Python
- NumPy
- Pandas
- Pillow
- Matplotlib
- Custom HOG feature extraction
- Multiclass Softmax classification

The final model uses NumPy rather than TensorFlow or scikit-learn.

## Project Workflow

1. Dataset inspection and validation.
2. Image preprocessing and resizing.
3. Grayscale conversion and normalization.
4. HOG feature extraction.
5. Stratified training and validation split.
6. Softmax classifier training.
7. Official test dataset evaluation.
8. Individual image prediction.

## Model Configuration

| Parameter | Value |
|---|---|
| Input image size | 32 × 32 |
| Image format | Grayscale |
| HOG orientation bins | 9 |
| HOG cell size | 8 × 8 |
| HOG descriptor length | 324 |
| Training epochs | 100 |
| Batch size | 256 |
| Learning rate | 0.05 |
| Random seed | 42 |

## Performance Results

### Validation Performance

The training dataset was divided using a stratified 80:20 split.

| Metric | Result |
|---|---:|
| Training images | 31,367 |
| Validation images | 7,842 |
| Best validation accuracy | **91.71%** |

### Official Test Performance

The saved model was evaluated on the official test dataset.

| Metric | Result |
|---|---:|
| Test images | 12,630 |
| Accuracy | **81.86%** |
| Macro Precision | 79.65% |
| Macro Recall | 77.49% |
| Macro F1-score | 78.19% |

The validation and test accuracy difference is approximately 9.85 percentage points. This indicates a generalization gap and is an area for future improvement.

## Results and Visualizations

Generated evaluation artifacts are available in `outputs/`:

- `test_evaluation_report.json`
- `training_report.json`
- `plots/confusion_matrix.png`
- `plots/class_recall.png`
- `predictions/test_predictions.csv`

## Individual Image Prediction

A trained model is provided at:

`models/traffic_sign_model.npz`

Run an individual prediction:

```powershell
python .\src\predict.py ".\data\extracted\Train\20\00020_00000_00000.png"
```

Example prediction:

```text
Predicted Class ID: 20
Model Confidence: 96.97%

TOP 3 PREDICTIONS
1. Class 20: 96.97%
2. Class 17: 2.30%
3. Class 21: 0.20%
```

Confidence represents the model's estimated probability, not a guarantee of correctness.

## Installation

Clone the repository:

```powershell
git clone https://github.com/Gali-3/Traffic-Sign-Detection.git
cd Traffic-Sign-Detection
```

Create and activate a virtual environment:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

Place the extracted dataset in `data/extracted/` before running the inspection, feature extraction, training, or evaluation scripts.

## Run the Project

Inspect the dataset:

```powershell
python .\src\data_inspection.py
```

Extract HOG features:

```powershell
python .\src\preprocessing\hog_features.py
```

Train the classifier:

```powershell
python .\src\training\train_model.py
```

Evaluate the model:

```powershell
python .\src\evaluation\evaluate_model.py
```

Predict an individual image:

```powershell
python .\src\predict.py "path\to\traffic_sign_image.png"
```

## Repository Structure

```text
Traffic-Sign-Detection/
│
├── data/                         # Local dataset (not committed)
├── models/
│   └── traffic_sign_model.npz    # Trained classifier
│
├── notebooks/
├── src/
│   ├── data_inspection.py
│   ├── predict.py
│   ├── preprocessing/
│   │   └── hog_features.py
│   ├── training/
│   │   └── train_model.py
│   └── evaluation/
│       └── evaluate_model.py
│
├── outputs/
│   ├── plots/
│   ├── predictions/
│   ├── training_report.json
│   └── test_evaluation_report.json
│
├── reports/
├── tests/
├── requirements.txt
├── .gitignore
└── README.md
```

## Limitations

- The model predicts traffic sign class IDs rather than human-readable sign names.
- The metadata does not provide human-readable class descriptions.
- The validation-to-test performance gap suggests further generalization improvements are needed.
- Model confidence does not guarantee prediction correctness.
- This project is an educational machine learning implementation, not a certified automotive safety system.

## Future Improvements

- Improve generalization through additional training experiments.
- Evaluate image augmentation strategies.
- Compare alternative feature extraction methods.
- Improve per-class recognition performance.
- Add human-readable traffic sign labels using a verified class mapping.
- Develop a user-friendly prediction interface.

## Author

**Siva Narayana Gali**

GitHub: [Gali-3](https://github.com/Gali-3)

LinkedIn: [Siva Narayana Gali](https://www.linkedin.com/in/siva-narayana-gali/)

---

*Developed as part of the DataMites project PRAICP-1002.*
