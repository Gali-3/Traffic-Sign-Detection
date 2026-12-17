
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "extracted"

TRAIN_CSV = DATA_DIR / "Train.csv"
TEST_CSV = DATA_DIR / "Test.csv"

IMAGE_SIZE = (64, 64)


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

def load_dataset(csv_path):
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    dataframe = pd.read_csv(csv_path)

    required_columns = [
        "Width",
        "Height",
        "Roi.X1",
        "Roi.Y1",
        "Roi.X2",
        "Roi.Y2",
        "ClassId",
        "Path",
    ]

    missing_columns = [
        column for column in required_columns
        if column not in dataframe.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    return dataframe


# --------------------------------------------------
# INSPECT IMAGE
# --------------------------------------------------

def inspect_image(image_path):
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Unable to read image: {image_path}")

    height, width, channels = image.shape

    resized = cv2.resize(image, IMAGE_SIZE)

    normalized = resized.astype(np.float32) / 255.0

    return {
        "original_width": width,
        "original_height": height,
        "channels": channels,
        "resized_shape": resized.shape,
        "normalized_min": float(normalized.min()),
        "normalized_max": float(normalized.max()),
    }


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

def main():
    print("\n========== TRAFFIC SIGN DATA INSPECTION ==========")

    train_df = load_dataset(TRAIN_CSV)
    test_df = load_dataset(TEST_CSV)

    print("\nTRAINING DATASET")
    print("Total images:", len(train_df))
    print("Number of classes:", train_df["ClassId"].nunique())

    print("\nTEST DATASET")
    print("Total images:", len(test_df))
    print("Number of classes:", test_df["ClassId"].nunique())

    print("\nTRAINING CLASS DISTRIBUTION")
    print(train_df["ClassId"].value_counts().sort_index())

    print("\nINSPECTING FIRST TRAINING IMAGE")

    relative_path = str(train_df.iloc[0]["Path"]).replace("/", "\\")
    image_path = DATA_DIR / relative_path

    result = inspect_image(image_path)

    for key, value in result.items():
        print(f"{key}: {value}")

    print("\nDATA INSPECTION COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
