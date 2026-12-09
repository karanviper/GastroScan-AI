
# GastroScan AI – System Architecture

The following flowchart illustrates the complete workflow of the GastroScan AI system, from dataset preprocessing and model training to endoscopy image analysis and report generation.

```mermaid
flowchart TD
    A["Kvasir-v2 Dataset"] --> B["Image Preprocessing"]
    B --> C["Dataset Splitting"]
    C --> D["MobileNetV2 CNN"]
    D --> E["Model Training"]
    E --> F["Trained Model"]

    G["User Uploads Endoscopy Image"] --> H["Image Preprocessing"]
    H --> I["Trained MobileNetV2 Model"]
    F --> I

    I --> J["8-Class Prediction"]
    J --> K["Confidence Score"]
    I --> L["Grad-CAM"]

    K --> M["Streamlit Dashboard"]
    L --> M

    M --> N["Analysis History"]
    M --> O["Analytics"]
    M --> P["Reports"]
```
