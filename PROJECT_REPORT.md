# GASTROSCAN AI
## AI-Based Gastrointestinal Endoscopy Image Classification System

---

## 1. Abstract

GastroScan AI is a deep learning-based application developed to classify gastrointestinal endoscopy images into eight different categories using a Convolutional Neural Network (CNN) based MobileNetV2 architecture.

The system uses transfer learning to classify endoscopy images and provides prediction confidence, class probability distribution, and Grad-CAM visual explanations.

An interactive Streamlit dashboard allows users to upload endoscopy images, view classification results, explore visual explanations, maintain analysis history, and generate downloadable reports.

This project demonstrates the application of deep learning and explainable AI techniques in medical image classification for educational and research purposes.

## 2. Introduction

Gastrointestinal endoscopy is an imaging procedure used to examine the digestive tract. Endoscopy images may contain different tissue conditions, abnormalities, and normal anatomical structures.

Analyzing these images can be challenging because different conditions may have similar visual characteristics.

GastroScan AI demonstrates how deep learning can assist in categorizing gastrointestinal endoscopy images. The system uses a pretrained MobileNetV2 model to classify images and Grad-CAM to visualize image regions that influence model predictions.

## 3. Objectives

The main objectives of GastroScan AI are:

- Develop an endoscopy image classification system.
- Classify images into eight different categories.
- Apply transfer learning using MobileNetV2.
- Preprocess and prepare the image dataset.
- Display prediction confidence and class probabilities.
- Generate Grad-CAM heatmaps and overlay visualizations.
- Develop an interactive Streamlit dashboard.
- Maintain image analysis history.
- Generate downloadable analysis reports.

## 4. Dataset Description

**Dataset Name:** Kvasir-v2

Kvasir-v2 is a gastrointestinal endoscopy image dataset containing images belonging to different anatomical landmarks and pathological findings.

### Dataset Information

- Total Images: 8,000
- Number of Classes: 8
- Image Input Size: 224 × 224 pixels
- Image Channels: 3 (RGB)

### Dataset Categories

1. Dyed-Lifted-Polyps
2. Dyed-Resection-Margins
3. Esophagitis
4. Normal-Cecum
5. Normal-Pylorus
6. Normal-Z-Line
7. Polyps
8. Ulcerative-Colitis

### Dataset Splitting

The dataset was divided into training, validation, and testing sets using stratified splitting.

| Dataset Split | Images | Percentage |
|---|---:|---:|
| Training | 5,600 | 70% |
| Validation | 1,200 | 15% |
| Testing | 1,200 | 15% |
| **Total** | **8,000** | **100%** |

Each category contains 700 training images, 150 validation images, and 150 testing images.

## 5. Methodology

The project follows these development stages:

1. Dataset Collection: Collect gastrointestinal endoscopy images from the Kvasir-v2 dataset.
2. Image Preprocessing: Resize images to 224 × 224 pixels and prepare RGB image data.
3. Dataset Splitting: Divide the dataset into training, validation, and testing sets.
4. Transfer Learning: Use pretrained MobileNetV2 as the feature extraction backbone.
5. Model Training: Train the classification layers using the training dataset.
6. Model Evaluation: Evaluate model performance using the independent test dataset.
7. Grad-CAM Visualization: Generate heatmaps and overlays to explain model predictions.
8. Dashboard Development: Integrate the trained model into an interactive Streamlit application.

## 6. Model Architecture

The project uses MobileNetV2, a lightweight CNN architecture designed for efficient image classification.

### Model Configuration

- Model Architecture: MobileNetV2
- Learning Approach: Transfer Learning
- Framework: TensorFlow and Keras
- Input Shape: 224 × 224 × 3
- Output Classes: 8
- Output Activation: Softmax
- Training Epochs: 5
- Training Environment: CPU

### Model Parameters

- Total Parameters: 2,268,232
- Trainable Parameters: 10,248
- Non-Trainable Parameters: 2,257,984

The pretrained MobileNetV2 network extracts image features, while the classification layers predict the corresponding endoscopy image category.

### Grad-CAM

Gradient-weighted Class Activation Mapping (Grad-CAM) is used to generate visual explanations for model predictions.

The system provides:

- Original endoscopy image.
- Grad-CAM heatmap.
- Grad-CAM overlay.

These visualizations help users understand which image regions contributed to the model's prediction. They do not establish clinical evidence or guarantee that the highlighted regions represent disease.

## 7. Model Training and Evaluation

The MobileNetV2 model was trained using the prepared training dataset and evaluated using validation and testing datasets.

### Training Performance

| Epoch | Training Accuracy | Validation Accuracy |
|---|---:|---:|
| 1 | 33.06% | 74.08% |
| 2 | 67.36% | 80.75% |
| 3 | 73.46% | 83.00% |
| 4 | 76.88% | 84.00% |
| 5 | 78.02% | 84.33% |

### Final Test Results

| Evaluation Metric | Result |
|---|---:|
| Test Accuracy | 82.50% |
| Test Loss | 0.4702 |
| Macro F1-Score | 0.82 |
| Weighted F1-Score | 0.82 |
| Test Images | 1,200 |

The model correctly classified 990 out of 1,200 test images.

These results demonstrate the model's performance on the selected test dataset. They do not establish clinical accuracy or suitability for medical diagnosis.

## 8. Application Features

GastroScan AI includes the following dashboard modules:

### 8.1 Overview Dashboard
Provides an introduction to the system and displays key project information.

### 8.2 AI Image Analysis
Allows users to upload gastrointestinal endoscopy images for classification.

### 8.3 Original Image Preview
Displays the uploaded endoscopy image before and after analysis.

### 8.4 Prediction and Confidence Score
Displays the predicted image category and its corresponding confidence score.

### 8.5 Grad-CAM Heatmap
Highlights image regions that contribute to the model's prediction.

### 8.6 Grad-CAM Overlay
Combines the original image with the Grad-CAM heatmap for easier visualization.

### 8.7 Class Probability Distribution
Displays the prediction probabilities across all eight categories.

### 8.8 Analysis History
Maintains records of previously analyzed images and their prediction results.

### 8.9 Analytics Dashboard
Provides summarized information and visual analytics about image analysis results.

### 8.10 Reports
Allows users to download analysis reports and historical records.

## 9. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| TensorFlow | Deep learning framework |
| Keras | Model development |
| MobileNetV2 | CNN architecture |
| Streamlit | Interactive web application |
| OpenCV | Image processing |
| NumPy | Numerical operations |
| Pandas | Data handling |
| Matplotlib | Visualization |
| Scikit-learn | Model evaluation and metrics |
| Pillow | Image handling |

## 10. System Architecture

The GastroScan AI workflow consists of two major processes:

**Model Development:**
1. Kvasir-v2 Dataset
2. Image Preprocessing
3. Dataset Splitting
4. MobileNetV2 CNN
5. Model Training
6. Trained Model

**Image Analysis:**
1. User Uploads Endoscopy Image
2. Image Preprocessing
3. Trained MobileNetV2 Model
4. Eight-Class Prediction
5. Confidence Score
6. Grad-CAM Visualization
7. Streamlit Dashboard
8. Analysis History, Analytics, and Reports

The complete workflow is illustrated in `architecture.md`.

## 11. Conclusion

GastroScan AI successfully demonstrates an endoscopy image classification workflow using transfer learning with MobileNetV2.

The developed system classifies gastrointestinal endoscopy images into eight categories and provides prediction confidence, class probability distribution, and Grad-CAM visual explanations.

The integration of deep learning with an interactive Streamlit dashboard makes the system useful as an educational and research prototype for understanding medical image classification.

## 12. Future Enhancements

Possible future improvements include:

- Improving classification performance.
- Experimenting with additional lightweight CNN architectures.
- Expanding the training dataset.
- Applying advanced image augmentation techniques.
- Improving model explainability.
- Exploring additional endoscopy image analysis capabilities.
- Evaluating the system on independent external datasets.

## 13. Disclaimer

GastroScan AI is an educational and research prototype developed for demonstrating deep learning-based gastrointestinal endoscopy image classification.

It is not a clinically validated medical device and must not be used for medical diagnosis, treatment decisions, or replacement of professional medical evaluation.

Model predictions and Grad-CAM visualizations are experimental outputs and should not be interpreted as definitive medical findings.

---
**Project Name:** GastroScan AI  
**Domain:** Deep Learning / Medical Image Classification  
**Model:** MobileNetV2  
**Dataset:** Kvasir-v2  
**Interface:** Streamlit
