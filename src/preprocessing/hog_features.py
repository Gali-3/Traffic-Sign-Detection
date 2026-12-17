
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "extracted"
TRAIN_CSV = DATA_DIR / "Train.csv"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "features"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 32
CELL_SIZE = 8
ORIENTATION_BINS = 9


# --------------------------------------------------
# IMAGE LOADING
# --------------------------------------------------

def load_image(image_path):
    image = Image.open(image_path).convert("L")
    image = image.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.LANCZOS
    )

    return np.asarray(image, dtype=np.float32) / 255.0


# --------------------------------------------------
# HISTOGRAM OF ORIENTED GRADIENTS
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

            bin_positions = (
                cell_angle / 180.0 * ORIENTATION_BINS
            )

            lower_bins = (
                np.floor(bin_positions).astype(int)
                % ORIENTATION_BINS
            )

            upper_bins = (
                (lower_bins + 1) % ORIENTATION_BINS
            )

            upper_weights = (
                bin_positions - np.floor(bin_positions)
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

            block = block / (
                np.sqrt(np.sum(block ** 2) + 1e-6)
            )

            block_features.extend(block)

    return np.asarray(block_features, dtype=np.float32)


# --------------------------------------------------
# PROCESS TRAINING DATA
# --------------------------------------------------

def main():
    print("\n========== HOG FEATURE EXTRACTION ==========")

    if not TRAIN_CSV.exists():
        raise FileNotFoundError(TRAIN_CSV)

    dataframe = pd.read_csv(TRAIN_CSV)

    features = []
    labels = []

    total = len(dataframe)

    print("Total training images:", total)
    print("Starting image processing...")

    for index, row in dataframe.iterrows():

        image_path = DATA_DIR / str(row["Path"])

        image = load_image(image_path)

        feature_vector = extract_hog_features(image)

        features.append(feature_vector)
        labels.append(int(row["ClassId"]))

        if (index + 1) % 2000 == 0:
            print(
                f"Processed {index + 1}/{total} images"
            )

    features = np.asarray(features, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int32)

    output_path = OUTPUT_DIR / "training_features.npz"

    np.savez_compressed(
        output_path,
        features=features,
        labels=labels
    )

    print("\nFEATURE EXTRACTION COMPLETED")
    print("Feature matrix shape:", features.shape)
    print("Labels shape:", labels.shape)
    print("Number of classes:", len(np.unique(labels)))
    print("Feature file:", output_path)


if __name__ == "__main__":
    main()
