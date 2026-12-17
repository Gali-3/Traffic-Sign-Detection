
# Technical Report: Traffic Sign Detection and Classification

**Project ID:** PRAICP-1002  
**Project:** Traffic Sign Detection and Classification  
**Author:** Siva Narayana Gali

## 1. Introduction

Traffic sign classification is a computer vision task that identifies traffic signs from images and assigns them to predefined categories.

The objective of this project is to develop a machine learning pipeline capable of classifying traffic sign images into 43 classes.

The implementation uses image preprocessing, Histogram of Oriented Gradients (HOG) feature extraction, and a multiclass Softmax classifier implemented using NumPy.

## 2. Dataset Description

The dataset contains:

| Dataset component | Image count |
|---|---:|
| Training images | 39,209 |
| Official test images | 12,630 |
| Classes | 43 |

The dataset includes image dimensions, region-of-interest coordinates, image paths, and class IDs.

## 3. Data Preprocessing

The image preprocessing pipeline includes:

1. Loading images using Pillow.
2. Converting images to grayscale.
3. Resizing images to 32 × 32 pixels.
4. Normalizing pixel values.
5. Extracting HOG descriptors.

Each image is represented by a 324-dimensional HOG feature vector.

## 4. Feature Extraction

Histogram of Oriented Gradients captures local image structure through gradient magnitudes and orientations.

Configuration:

| Parameter | Value |
|---|---|
| Orientation bins | 9 |
| Cell size | 8 × 8 |
| Image size | 32 × 32 |
| Block size | 2 × 2 cells |
| Descriptor length | 324 |

The extracted training feature matrix contains 39,209 rows and 324 columns.

## 5. Model Development

A multiclass Softmax classifier was implemented using NumPy.

The training configuration:

| Parameter | Value |
|---|---|
| Training-validation split | 80:20 |
| Split strategy | Stratified |
| Epochs | 100 |
| Batch size | 256 |
| Learning rate | 0.05 |
| L2 regularization | 0.0001 |
| Random seed | 42 |

The best validation accuracy achieved was 91.71%.

## 6. Model Evaluation

The final trained model was evaluated using the official test dataset containing 12,630 images.

| Evaluation metric | Result |
|---|---:|
| Accuracy | 81.86% |
| Macro Precision | 79.65% |
| Macro Recall | 77.49% |
| Macro F1-score | 78.19% |

The confusion matrix and per-class recall visualization are saved in the project outputs.

## 7. Individual Prediction Test

An individual training image from class 20 was supplied to the prediction script.

Observed result:

- Predicted class: 20
- Model confidence: 96.97%
- Second prediction: Class 17 at 2.30%
- Third prediction: Class 21 at 0.20%

The predicted class matched the image's expected class ID.

This is an individual example and should not be interpreted as overall model accuracy.

## 8. Results Interpretation

The validation accuracy was 91.71%, while official test accuracy was 81.86%.

The difference of approximately 9.85 percentage points indicates a generalization gap.

Potential reasons include differences in image characteristics, class-specific difficulty, and model limitations.

Further experiments are required to determine the causes and improve performance.

## 9. Limitations

- The classifier outputs class IDs rather than verified human-readable sign names.
- Model confidence is not a guarantee of correctness.
- The model has a measurable validation-to-test performance gap.
- The implementation is intended for educational and experimental purposes.
- It is not a certified automotive safety system.

## 10. Conclusion

The project successfully implements an end-to-end traffic sign classification workflow using custom HOG feature extraction and a NumPy Softmax classifier.

The implementation includes dataset inspection, preprocessing, feature extraction, training, official test evaluation, visualization, and individual image prediction.

The model achieved 81.86% accuracy on the official test dataset.

The project establishes a reproducible foundation for further experimentation with feature engineering, image augmentation, and improved classification methods.
