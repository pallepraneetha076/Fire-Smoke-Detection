# 🔥 Fire and Smoke Detection System

## Project Overview

An end-to-end deep learning application that classifies images into three categories:

- Fire
- Neutral (Normal)
- Smoke

The system uses VGG16 Transfer Learning for image classification and Grad-CAM for visual interpretation.

## 👥 Team Members

| USN | Name |
|---|---|
| 1RVU23BSC096 | Palle Praneetha |
| 1RUA24SCS0035 | Gajulapalli Sabiha |
| 1RUA24SCS0061 | Monika J |

## Technologies Used

- Python
- TensorFlow
- VGG16
- Streamlit
- OpenCV
- NumPy
- Grad-CAM

## Dataset

Total images: 3,000

- Training: 2,700 images
- Testing: 300 images

Classes: Fire, Neutral, and Smoke.

## Model Architecture

- Pretrained VGG16 with ImageNet weights
- Frozen convolutional base
- Global Average Pooling
- Dropout (0.3)
- Dense output layer with Softmax activation

## Model Performance

| Metric | Result |
|---|---:|
| Validation Accuracy | 94.44% |
| Test Accuracy | 89.33% |
| Test Loss | 0.3785 |

## Application Features

- Upload JPG, JPEG, and PNG images
- Three-class image classification
- Prediction confidence
- Class probability visualization
- Grad-CAM heatmap
- Grad-CAM overlay

## Explainable AI

Grad-CAM highlights image regions that contribute to the model's predictions. It helps interpret model behaviour but does not guarantee prediction correctness.

## Run Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the application:

```bash
streamlit run app.py
```

The trained model is automatically downloaded from the GitHub Release when the application starts.

## GitHub Repository

https://github.com/pallepraneetha076/Fire-Smoke-Detection

## Disclaimer

This is an academic deep learning prototype. It is not a certified fire detection or life-safety system.
