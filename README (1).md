
# Fire and Smoke Detection System

## Project Overview
An end-to-end deep learning application that classifies images into three categories:
- Fire
- Neutral (Normal)
- Smoke

The system uses VGG16 Transfer Learning and Grad-CAM.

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
- Training: 2,700
- Testing: 300

Classes: Fire, Neutral, Smoke.

## Model Architecture
- Pretrained VGG16 with ImageNet weights
- Frozen convolutional base
- Global Average Pooling
- Dropout (0.3)
- Dense Softmax output layer

## Model Performance

| Metric | Result |
|---|---:|
| Validation Accuracy | 94.44% |
| Test Accuracy | 89.33% |
| Test Loss | 0.3785 |

## Application Features
- Image upload
- Three-class classification
- Prediction confidence
- Class probabilities
- Grad-CAM heatmap
- Grad-CAM overlay

## Run Locally

Install dependencies:

    pip install -r requirements.txt

Start the application:

    streamlit run app.py

The trained model is automatically downloaded from the GitHub Release.

## Repository
https://github.com/pallepraneetha076/Fire-Smoke-Detection

## Disclaimer
This is an academic prototype, not a certified fire detection or life-safety system.
