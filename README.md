# GastroScan AI
## AI-Based Gastrointestinal Endoscopy Image Classification System

**A Deep Learning-Based Medical Image Classification Project Using MobileNetV2 and Grad-CAM**

---

## 1. Project Overview

GastroScan AI is a deep learning-based web application designed to classify gastrointestinal endoscopy images into eight different categories using a pretrained MobileNetV2 Convolutional Neural Network (CNN).

The application uses transfer learning for image classification and Grad-CAM (Gradient-weighted Class Activation Mapping) to generate visual explanations of model predictions.

An interactive Streamlit dashboard allows users to upload endoscopy images, view predictions, analyze confidence scores, visualize Grad-CAM heatmaps, and maintain analysis history.

This project is developed for educational and research purposes.

## 2. Key Features

- Upload gastrointestinal endoscopy images.
- Preview uploaded images.
- Classify images into eight categories.
- Display prediction labels and confidence scores.
- Generate Grad-CAM heatmaps.
- Generate Grad-CAM overlay visualizations.
- Display class probability distribution.
- Maintain analysis history.
- View analytics dashboard.
- Generate and download analysis reports.

## 3. Dataset

**Dataset:** Kvasir-v2

The Kvasir-v2 dataset contains gastrointestinal endoscopy images belonging to different anatomical landmarks and pathological findings.

### Dataset Distribution

| Dataset Split | Number of Images |
|---|---:|
| Training | 5,600 |
| Validation | 1,200 |
| Testing | 1,200 |
| **Total** | **8,000** |

### Classification Categories

1. Dyed-Lifted-Polyps
2. Dyed-Resection-Margins
3. Esophagitis
4. Normal-Cecum
5. Normal-Pylorus
6. Normal-Z-Line
7. Polyps
8. Ulcerative-Colitis

## 4. Deep Learning Model

| Configuration | Details |
|---|---|
| Model Architecture | MobileNetV2 |
| Learning Approach | Transfer Learning |
| Framework | TensorFlow / Keras |
| Input Image Size | 224 × 224 × 3 |
| Output Classes | 8 |
| Output Activation | Softmax |
| Optimizer | Adam |
| Training Epochs | 5 |
| Training Environment | CPU |

### Model Parameters

- Total Parameters: 2,268,232
- Trainable Parameters: 10,248
- Non-Trainable Parameters: 2,257,984

## 5. Model Performance

The trained model was evaluated using 1,200 independent test images.

| Evaluation Metric | Result |
|---|---:|
| Test Accuracy | 82.50% |
| Test Loss | 0.4702 |
| Macro F1-Score | 0.82 |
| Weighted F1-Score | 0.82 |

The model correctly classified 990 out of 1,200 test images.

These results represent performance on the selected test dataset and do not establish clinical diagnostic accuracy.

## 6. Grad-CAM Visualization

GastroScan AI integrates Grad-CAM to provide visual explanations of model predictions.

The application generates:

- Original Image
- Grad-CAM Heatmap
- Grad-CAM Overlay

These visualizations highlight image regions that contribute to the model's prediction. They should not be interpreted as definitive evidence of disease or abnormality.

## 7. System Architecture

The project follows two main workflows.

**Model Development Workflow:**

Kvasir-v2 Dataset → Image Preprocessing → Dataset Splitting → MobileNetV2 → Model Training → Trained Model

**Image Analysis Workflow:**

Image Upload → Image Preprocessing → Trained Model → Prediction → Confidence Score → Grad-CAM → Streamlit Dashboard

The complete architecture diagram is available in `architecture.md`.

## 8. Technologies Used

| Technology | Application |
|---|---|
| Python | Core programming |
| TensorFlow | Deep learning |
| Keras | Model development |
| MobileNetV2 | CNN architecture |
| Streamlit | Web dashboard |
| OpenCV | Image processing |
| NumPy | Numerical operations |
| Pandas | Data handling |
| Matplotlib | Visualization |
| Scikit-learn | Model evaluation |
| Pillow | Image handling |

## 9. Project Structure

```text
GASTROSCAN_AI/
│
├── app.py
├── best_gastroscan_model.keras
├── gastroscan_model.keras
├── class_names.json
├── dataset_split.csv
│
├── build_model.py
├── check_dataset.py
├── prepare_dataset.py
├── preprocess_data.py
├── train_model.py
├── evaluate_model.py
├── gradcam.py
│
├── training_log.csv
├── requirements.txt
├── README.md
├── PROJECT_REPORT.md
├── architecture.md
│
├── screenshots/
│   ├── 01_overview.png
│   ├── 02_image_analysis.png
│   ├── 03_gradcam.png
│   ├── 04_analytics.png
│   └── 05_reports.png
│
├── dataset/
└── gastro_env/
```

## 10. Installation and Execution

### Prerequisites

- Python 3.12
- Visual Studio Code (recommended)
- Minimum 8 GB RAM recommended
- Windows operating system

### Step 1: Open the Project Folder

Open the GastroScan AI project directory in VS Code.

### Step 2: Create a Virtual Environment

```powershell
python -m venv gastro_env
```

### Step 3: Activate the Virtual Environment

```powershell
.\gastro_env\Scripts\Activate.ps1
```

### Step 4: Install Dependencies

```powershell
pip install -r requirements.txt
```

### Step 5: Run the Application

```powershell
python -m streamlit run app.py
```

The Streamlit application will start locally in your web browser.

**Note:** The trained model file `best_gastroscan_model.keras` and `class_names.json` must be present in the project directory to run the application. The original dataset is required if you intend to repeat the training process.

## 11. Screenshots

The `screenshots` directory contains the following application screenshots:

1. Overview Dashboard
2. AI Image Analysis
3. Grad-CAM Visualization
4. Analytics Dashboard
5. Reports Dashboard

## 12. Future Enhancements

- Improve image classification performance.
- Experiment with additional lightweight CNN architectures.
- Expand the training dataset.
- Apply advanced image augmentation techniques.
- Improve model explainability.
- Explore additional gastrointestinal image analysis capabilities.
- Evaluate performance using independent external datasets.

## 13. Disclaimer

GastroScan AI is an educational and research prototype developed to demonstrate deep learning-based gastrointestinal endoscopy image classification.

It is not a clinically validated medical device and must not be used for medical diagnosis, treatment decisions, or replacement of professional medical evaluation.

Model predictions and Grad-CAM visualizations are experimental outputs and should not be considered definitive medical findings.

---

**Project Name:** GastroScan AI  
**Domain:** Deep Learning / Medical Image Classification  
**Model:** MobileNetV2  
**Dataset:** Kvasir-v2  
**Interface:** Streamlit  
**Training:** CPU-Based
