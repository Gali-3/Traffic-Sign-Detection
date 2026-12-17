
from pathlib import Path
import json
import time

import numpy as np


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

FEATURE_FILE = ROOT / "outputs" / "features" / "training_features.npz"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
VALIDATION_RATIO = 0.20
LEARNING_RATE = 0.05
EPOCHS = 100
BATCH_SIZE = 256
L2 = 0.0001


# --------------------------------------------------
# STRATIFIED TRAIN / VALIDATION SPLIT
# --------------------------------------------------

def stratified_split(labels):
    rng = np.random.default_rng(RANDOM_SEED)

    train_indices = []
    validation_indices = []

    for class_id in np.unique(labels):
        indices = np.where(labels == class_id)[0]
        rng.shuffle(indices)

        split_point = int(
            len(indices) * (1 - VALIDATION_RATIO)
        )

        train_indices.extend(indices[:split_point])
        validation_indices.extend(indices[split_point:])

    train_indices = np.asarray(train_indices)
    validation_indices = np.asarray(validation_indices)

    rng.shuffle(train_indices)
    rng.shuffle(validation_indices)

    return train_indices, validation_indices


# --------------------------------------------------
# SOFTMAX CLASSIFIER
# --------------------------------------------------

def softmax(logits):
    logits = logits - np.max(
        logits, axis=1, keepdims=True
    )

    exp_values = np.exp(logits)

    return exp_values / np.sum(
        exp_values, axis=1, keepdims=True
    )


def accuracy(y_true, y_pred):
    return float(np.mean(y_true == y_pred))


# --------------------------------------------------
# TRAIN MODEL
# --------------------------------------------------

def main():
    print("\n========== TRAFFIC SIGN MODEL TRAINING ==========")

    if not FEATURE_FILE.exists():
        raise FileNotFoundError(FEATURE_FILE)

    dataset = np.load(FEATURE_FILE)

    features = dataset["features"].astype(np.float32)
    labels = dataset["labels"].astype(np.int32)

    print("Features:", features.shape)
    print("Labels:", labels.shape)

    classes = np.unique(labels)
    number_of_classes = len(classes)

    train_idx, val_idx = stratified_split(labels)

    X_train = features[train_idx]
    y_train = labels[train_idx]

    X_val = features[val_idx]
    y_val = labels[val_idx]

    print("\nTraining images:", len(X_train))
    print("Validation images:", len(X_val))
    print("Classes:", number_of_classes)

    # Map original class IDs to consecutive indices.
    class_to_index = {
        int(class_id): index
        for index, class_id in enumerate(classes)
    }

    y_train_encoded = np.array(
        [class_to_index[int(y)] for y in y_train]
    )

    y_val_encoded = np.array(
        [class_to_index[int(y)] for y in y_val]
    )

    # Standardize using training data only.
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std < 1e-6] = 1.0

    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std

    # Initialize classifier weights.
    rng = np.random.default_rng(RANDOM_SEED)

    weights = rng.normal(
        0, 0.01,
        (X_train.shape[1], number_of_classes)
    ).astype(np.float32)

    bias = np.zeros(number_of_classes, dtype=np.float32)

    best_accuracy = 0.0
    best_weights = weights.copy()
    best_bias = bias.copy()

    start_time = time.time()

    print("\nStarting training...")

    for epoch in range(EPOCHS):
        permutation = rng.permutation(len(X_train))

        for start in range(0, len(X_train), BATCH_SIZE):
            batch_indices = permutation[
                start:start + BATCH_SIZE
            ]

            batch_x = X_train[batch_indices]
            batch_y = y_train_encoded[batch_indices]

            probabilities = softmax(
                batch_x @ weights + bias
            )

            probabilities[
                np.arange(len(batch_y)), batch_y
            ] -= 1.0

            probabilities /= len(batch_y)

            gradient_weights = (
                batch_x.T @ probabilities
                + L2 * weights
            )

            gradient_bias = probabilities.sum(axis=0)

            weights -= LEARNING_RATE * gradient_weights
            bias -= LEARNING_RATE * gradient_bias

        val_probabilities = softmax(
            X_val @ weights + bias
        )

        val_predictions = np.argmax(
            val_probabilities, axis=1
        )

        val_accuracy = accuracy(
            y_val_encoded, val_predictions
        )

        print(
            f"Epoch {epoch + 1:03d}/{EPOCHS} "
            f"| Validation Accuracy: "
            f"{val_accuracy:.4f}"
        )

        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_weights = weights.copy()
            best_bias = bias.copy()

    elapsed = time.time() - start_time

    # Save best model and preprocessing information.
    model_path = MODEL_DIR / "traffic_sign_model.npz"

    np.savez_compressed(
        model_path,
        weights=best_weights,
        bias=best_bias,
        mean=mean,
        std=std,
        classes=classes
    )

    report = {
        "model": "NumPy Softmax Classifier",
        "feature_extractor": "Custom HOG",
        "training_images": int(len(X_train)),
        "validation_images": int(len(X_val)),
        "number_of_classes": int(number_of_classes),
        "epochs": EPOCHS,
        "best_validation_accuracy": best_accuracy,
        "training_time_seconds": round(elapsed, 2)
    }

    report_path = OUTPUT_DIR / "training_report.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n========== TRAINING COMPLETED ==========")
    print("Best validation accuracy:", round(best_accuracy, 4))
    print("Training time:", round(elapsed, 2), "seconds")
    print("Model saved:", model_path)
    print("Report saved:", report_path)


if __name__ == "__main__":
    main()
