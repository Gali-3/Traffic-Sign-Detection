
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "extracted"
MODEL_PATH = ROOT / "models" / "traffic_sign_model.npz"
TEST_CSV = DATA_DIR / "Test.csv"

OUTPUT_DIR = ROOT / "outputs"
PLOT_DIR = OUTPUT_DIR / "plots"
PREDICTION_DIR = OUTPUT_DIR / "predictions"

PLOT_DIR.mkdir(parents=True, exist_ok=True)
PREDICTION_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 32
CELL_SIZE = 8
ORIENTATION_BINS = 9


# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------

def load_image(image_path):
    image = Image.open(image_path).convert("L")
    image = image.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.LANCZOS
    )
    return np.asarray(image, dtype=np.float32) / 255.0


# --------------------------------------------------
# HOG FEATURE EXTRACTION
# --------------------------------------------------

def extract_hog_features(image):
    gradient_y, gradient_x = np.gradient(image)

    magnitude = np.sqrt(
        gradient_x ** 2 + gradient_y ** 2
    )

    angle = np.degrees(
        np.arctan2(gradient_y, gradient_x)
    ) % 180

    cell_histograms = []

    for y in range(0, IMAGE_SIZE, CELL_SIZE):
        for x in range(0, IMAGE_SIZE, CELL_SIZE):

            cell_magnitude = magnitude[
                y:y + CELL_SIZE,
                x:x + CELL_SIZE
            ].ravel()

            cell_angle = angle[
                y:y + CELL_SIZE,
                x:x + CELL_SIZE
            ].ravel()

            positions = (
                cell_angle / 180.0 * ORIENTATION_BINS
            )

            lower_bins = (
                np.floor(positions).astype(int)
                % ORIENTATION_BINS
            )

            upper_bins = (
                (lower_bins + 1) % ORIENTATION_BINS
            )

            upper_weights = (
                positions - np.floor(positions)
            )

            lower_weights = 1.0 - upper_weights

            histogram = np.bincount(
                lower_bins,
                weights=cell_magnitude * lower_weights,
                minlength=ORIENTATION_BINS
            )

            histogram += np.bincount(
                upper_bins,
                weights=cell_magnitude * upper_weights,
                minlength=ORIENTATION_BINS
            )

            cell_histograms.append(histogram)

    cells = np.asarray(cell_histograms).reshape(
        4, 4, ORIENTATION_BINS
    )

    block_features = []

    for y in range(3):
        for x in range(3):

            block = cells[
                y:y + 2,
                x:x + 2,
                :
            ].ravel()

            block = block / np.sqrt(
                np.sum(block ** 2) + 1e-6
            )

            block_features.extend(block)

    return np.asarray(block_features, dtype=np.float32)


# --------------------------------------------------
# CLASSIFICATION METRICS
# --------------------------------------------------

def calculate_metrics(y_true, y_pred, classes):
    number_of_classes = len(classes)

    confusion = np.zeros(
        (number_of_classes, number_of_classes),
        dtype=np.int64
    )

    for true_label, predicted_label in zip(
        y_true, y_pred
    ):
        true_index = int(true_label)
        predicted_index = int(predicted_label)

        confusion[true_index, predicted_index] += 1

    total = confusion.sum()

    accuracy = (
        np.trace(confusion) / total
        if total else 0.0
    )

    class_results = []

    for index, class_id in enumerate(classes):
        true_positive = confusion[index, index]
        actual = confusion[index].sum()
        predicted = confusion[:, index].sum()

        precision = (
            true_positive / predicted
            if predicted else 0.0
        )

        recall = (
            true_positive / actual
            if actual else 0.0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        class_results.append({
            "class_id": int(class_id),
            "support": int(actual),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1)
        })

    macro_precision = np.mean(
        [item["precision"] for item in class_results]
    )

    macro_recall = np.mean(
        [item["recall"] for item in class_results]
    )

    macro_f1 = np.mean(
        [item["f1_score"] for item in class_results]
    )

    return (
        confusion,
        accuracy,
        macro_precision,
        macro_recall,
        macro_f1,
        class_results
    )


# --------------------------------------------------
# MAIN EVALUATION
# --------------------------------------------------

def main():
    print("\n========== OFFICIAL TEST EVALUATION ==========")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    if not TEST_CSV.exists():
        raise FileNotFoundError(TEST_CSV)

    model = np.load(MODEL_PATH)

    weights = model["weights"]
    bias = model["bias"]
    mean = model["mean"]
    std = model["std"]
    classes = model["classes"]

    dataframe = pd.read_csv(TEST_CSV)

    features = []
    true_labels = []

    print("Official test images:", len(dataframe))
    print("Model classes:", len(classes))

    for index, row in dataframe.iterrows():

        image_path = DATA_DIR / str(row["Path"])

        image = load_image(image_path)

        feature_vector = extract_hog_features(image)

        features.append(feature_vector)
        true_labels.append(int(row["ClassId"]))

        if (index + 1) % 2000 == 0:
            print(
                f"Processed {index + 1}/{len(dataframe)} images"
            )

    X_test = np.asarray(features, dtype=np.float32)
    y_true = np.asarray(true_labels, dtype=np.int32)

    if X_test.shape[1] != weights.shape[0]:
        raise ValueError("Feature dimension does not match model.")

    X_test = (X_test - mean) / std

    logits = X_test @ weights + bias
    predictions = classes[np.argmax(logits, axis=1)]

    (
        confusion,
        accuracy,
        macro_precision,
        macro_recall,
        macro_f1,
        class_results
    ) = calculate_metrics(y_true, predictions, classes)

    results = {
        "model": "HOG + NumPy Softmax Classifier",
        "evaluation_dataset": "Official Test Dataset",
        "test_images": int(len(y_true)),
        "number_of_classes": int(len(classes)),
        "accuracy": float(accuracy),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1_score": float(macro_f1),
        "class_metrics": class_results
    }

    report_path = OUTPUT_DIR / "test_evaluation_report.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    prediction_path = (
        PREDICTION_DIR / "test_predictions.csv"
    )

    pd.DataFrame({
        "Actual_Class": y_true,
        "Predicted_Class": predictions,
        "Correct": y_true == predictions
    }).to_csv(prediction_path, index=False)

    confusion_path = OUTPUT_DIR / "confusion_matrix.npy"
    np.save(confusion_path, confusion)

    # Confusion matrix visualization.
    plt.figure(figsize=(14, 12))
    plt.imshow(confusion, interpolation="nearest")
    plt.title("Traffic Sign Classification - Confusion Matrix")
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")
    plt.colorbar()
    plt.xticks(classes)
    plt.yticks(classes)
    plt.tight_layout()

    plot_path = PLOT_DIR / "confusion_matrix.png"
    plt.savefig(plot_path, dpi=200)
    plt.close()

    # Per-class accuracy chart.
    class_accuracies = [
        item["recall"] * 100
        for item in class_results
    ]

    plt.figure(figsize=(15, 6))
    plt.bar(classes, class_accuracies)
    plt.title("Traffic Sign Classification - Per-Class Recall")
    plt.xlabel("Traffic Sign Class")
    plt.ylabel("Recall (%)")
    plt.xticks(classes)
    plt.ylim(0, 100)
    plt.tight_layout()

    recall_path = PLOT_DIR / "class_recall.png"
    plt.savefig(recall_path, dpi=200)
    plt.close()

    print("\n========== FINAL TEST RESULTS ==========")
    print(f"Test accuracy: {accuracy * 100:.2f}%")
    print(f"Macro precision: {macro_precision * 100:.2f}%")
    print(f"Macro recall: {macro_recall * 100:.2f}%")
    print(f"Macro F1-score: {macro_f1 * 100:.2f}%")

    print("\nSaved evaluation report:", report_path)
    print("Saved predictions:", prediction_path)
    print("Saved confusion matrix:", plot_path)
    print("Saved class recall chart:", recall_path)

    print("\nOFFICIAL TEST EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
