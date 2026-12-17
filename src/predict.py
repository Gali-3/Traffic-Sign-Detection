
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "traffic_sign_model.npz"
META_PATH = ROOT / "data" / "extracted" / "Meta.csv"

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
# LOAD CLASS METADATA
# --------------------------------------------------

def load_metadata():
    if not META_PATH.exists():
        return {}

    metadata = pd.read_csv(META_PATH)

    return {
        int(row["ClassId"]): {
            "shape_id": int(row["ShapeId"]),
            "color_id": int(row["ColorId"]),
            "sign_id": str(row["SignId"])
        }
        for _, row in metadata.iterrows()
    }


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

def predict(image_path):
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    model = np.load(MODEL_PATH)

    weights = model["weights"]
    bias = model["bias"]
    mean = model["mean"]
    std = model["std"]
    classes = model["classes"]

    image = load_image(image_path)

    features = extract_hog_features(image).reshape(1, -1)

    features = (features - mean) / std

    logits = features @ weights + bias

    logits -= np.max(logits, axis=1, keepdims=True)

    probabilities = np.exp(logits)

    probabilities /= probabilities.sum(
        axis=1, keepdims=True
    )

    probabilities = probabilities[0]

    top_indices = np.argsort(probabilities)[::-1][:3]

    predicted_class = int(classes[top_indices[0]])

    metadata = load_metadata()
    details = metadata.get(predicted_class, {})

    print("\n========== TRAFFIC SIGN PREDICTION ==========")
    print("Image:", image_path.name)
    print("Predicted Class ID:", predicted_class)
    print(
        "Model Confidence:",
        f"{probabilities[top_indices[0]] * 100:.2f}%"
    )

    if details:
        print("Shape ID:", details["shape_id"])
        print("Color ID:", details["color_id"])
        print("Sign ID:", details["sign_id"])

    print("\nTOP 3 PREDICTIONS")

    for rank, index in enumerate(top_indices, start=1):
        print(
            f"{rank}. Class {int(classes[index])}: "
            f"{probabilities[index] * 100:.2f}%"
        )

    print(
        "\nNote: Model confidence is not a guarantee "
        "that the prediction is correct."
    )


# --------------------------------------------------
# APPLICATION ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":

    if len(sys.argv) != 2:
        print(
            "Usage: python src/predict.py "
            "<path-to-traffic-sign-image>"
        )
        sys.exit(1)

    input_image = Path(sys.argv[1])

    predict(input_image)
