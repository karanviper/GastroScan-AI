import json
import hashlib
import textwrap
from datetime import datetime
from io import BytesIO

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="GastroScan AI | EndoVision",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

IMAGE_SIZE = (224, 224)

MODEL_PATH = "best_gastroscan_model.keras"
CLASS_NAMES_PATH = "class_names.json"


# ==================================================
# 2. HTML HELPER
# ==================================================

def render_html(html_code):
    clean_html = textwrap.dedent(html_code).strip()
    st.html(clean_html)


# ==================================================
# 3. CUSTOM CSS
# ==================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Outfit:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #081522;
    color: #EAF2F8;
}

[data-testid="stSidebar"] {
    background: #0D1E2D;
    border-right: 1px solid #203747;
}

[data-testid="stSidebar"] * {
    color: #DCEAF2;
}

.main-title {
    font-family: 'Outfit', sans-serif;
    font-size: 34px;
    font-weight: 700;
    color: #F1F7FC;
}

.sub-title {
    color: #91A8B8;
    font-size: 14px;
}

.section-title {
    font-family: 'Outfit', sans-serif;
    font-size: 21px;
    font-weight: 600;
    color: #EAF4FA;
}

.metric-card {
    background: linear-gradient(135deg, #112B3D, #102333);
    border: 1px solid #254458;
    border-radius: 15px;
    padding: 20px;
    min-height: 115px;
}

.metric-label {
    color: #91AFC0;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 1px;
}

.metric-value {
    color: #55E2D0;
    font-family: 'Outfit', sans-serif;
    font-size: 27px;
    font-weight: 700;
    margin-top: 8px;
}

.panel {
    background: #102333;
    border: 1px solid #254154;
    border-radius: 16px;
    padding: 22px;
}

.stButton > button {
    background: linear-gradient(90deg, #16B9A8, #38D5C2);
    color: #061923;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    min-height: 44px;
}

.stButton > button:hover {
    background: #6AE9DA;
    color: #061923;
    border: none;
}

.stDownloadButton > button {
    background: #17384B;
    color: #EAF4FA;
    border: 1px solid #326078;
    border-radius: 10px;
}

div[data-testid="stFileUploader"] {
    background: #102333;
    border: 1px dashed #3B7185;
    border-radius: 14px;
    padding: 12px;
}

hr {
    border-color: #254154;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 4. LOAD MODEL AND CLASS NAMES
# ==================================================

@st.cache_resource
def load_gastroscan_model():
    return load_model(
        MODEL_PATH,
        compile=False
    )


@st.cache_data
def load_classes():
    with open(
        CLASS_NAMES_PATH,
        "r",
        encoding="utf-8"
    ) as file:
        return json.load(file)


# ==================================================
# 5. GRAD-CAM FUNCTION
# ==================================================

def generate_gradcam(model, image_array, predicted_class):

    base_model = model.get_layer(
        "mobilenetv2_1.00_224"
    )

    feature_model = tf.keras.Model(
        inputs=base_model.input,
        outputs=[
            base_model.get_layer("out_relu").output,
            base_model.output
        ]
    )

    pooling_layer = model.get_layer(
        "global_average_pooling2d"
    )

    dropout_layer = model.get_layer(
        "dropout"
    )

    classifier_layer = model.get_layer(
        "dense"
    )

    processed_image = preprocess_input(
        image_array.astype(np.float32)
    )

    processed_image = np.expand_dims(
        processed_image,
        axis=0
    )

    with tf.GradientTape() as tape:

        conv_outputs, base_output = feature_model(
            processed_image,
            training=False
        )

        tape.watch(conv_outputs)

        x = pooling_layer(base_output)

        x = dropout_layer(
            x,
            training=False
        )

        predictions = classifier_layer(x)

        class_score = predictions[:, predicted_class]

    gradients = tape.gradient(
        class_score,
        conv_outputs
    )

    if gradients is None:
        raise RuntimeError(
            "Grad-CAM gradients are None. "
            "The model could not calculate the heatmap."
        )

    pooled_gradients = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(
        conv_outputs * pooled_gradients,
        axis=-1
    )

    heatmap = tf.maximum(
        heatmap,
        0
    )

    heatmap_max = tf.reduce_max(heatmap)

    heatmap = heatmap / (
        heatmap_max + 1e-8
    )

    heatmap = heatmap.numpy()

    heatmap = cv2.resize(
        heatmap,
        IMAGE_SIZE
    )

    heatmap = np.uint8(
        255 * heatmap
    )

    colored_heatmap = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET
    )

    original_bgr = cv2.cvtColor(
        image_array,
        cv2.COLOR_RGB2BGR
    )

    overlay = cv2.addWeighted(
        original_bgr,
        0.6,
        colored_heatmap,
        0.4,
        0
    )

    colored_heatmap = cv2.cvtColor(
        colored_heatmap,
        cv2.COLOR_BGR2RGB
    )

    overlay = cv2.cvtColor(
        overlay,
        cv2.COLOR_BGR2RGB
    )

    return colored_heatmap, overlay


# ==================================================
# 6. SESSION STATE
# ==================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "current_result" not in st.session_state:
    st.session_state.current_result = None

if "current_upload_id" not in st.session_state:
    st.session_state.current_upload_id = None


# ==================================================
# 7. SIDEBAR
# ==================================================

with st.sidebar:

    render_html("""
    <div style="padding:12px 0 25px 0;">

        <div style="font-size:30px;">🧬</div>

        <div style="font-family:Outfit;
        font-size:22px;
        font-weight:800;
        color:#55E2D0;">

            GASTROSCAN AI

        </div>

        <div style="font-size:10px;
        letter-spacing:2px;
        color:#91A8B8;">

            ENDOVISION PLATFORM

        </div>

    </div>
    """)

    st.markdown("---")

    page = st.radio(
        "MAIN MENU",
        [
            "Overview",
            "AI Image Analysis",
            "Analysis History",
            "Analytics",
            "Reports"
        ]
    )

    st.markdown("---")

    render_html("""
    <div style="background:#122C3C;
    padding:14px;
    border-radius:12px;
    border:1px solid #28485A;">

        <div style="color:#55E2D0;
        font-size:12px;
        font-weight:700;">

            ● SYSTEM STATUS

        </div>

        <div style="font-size:13px;
        color:#DCEAF2;
        margin-top:7px;">

            AI Engine Ready

        </div>

        <div style="font-size:11px;
        color:#91A8B8;">

            MobileNetV2 · 8 Categories

        </div>

    </div>
    """)

    render_html("""
    <div style="color:#7893A4;
    font-size:11px;
    margin-top:25px;">

        GASTROSCAN AI · VERSION 1.0

    </div>
    """)


# ==================================================
# 8. HEADER
# ==================================================

header_col1, header_col2 = st.columns([4, 1])

with header_col1:

    st.markdown(
        '<div class="main-title">Endoscopy Intelligence</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sub-title">'
        'AI-powered gastrointestinal endoscopy image '
        'classification and visual analysis platform.'
        '</div>',
        unsafe_allow_html=True
    )

with header_col2:

    render_html("""
    <div style="text-align:right;
    padding-top:15px;
    color:#55E2D0;
    font-size:12px;
    font-weight:700;">

        ● SYSTEM ONLINE

    </div>
    """)

st.markdown("---")


# ==================================================
# 9. OVERVIEW PAGE
# ==================================================

if page == "Overview":

    st.markdown(
        '<div class="section-title">Platform Overview</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Welcome to GastroScan AI. Analyze gastrointestinal "
        "endoscopy images using a trained deep learning model."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        render_html("""
        <div class="metric-card">
            <div class="metric-label">DATASET IMAGES</div>
            <div class="metric-value">8,000</div>
        </div>
        """)

    with col2:
        render_html("""
        <div class="metric-card">
            <div class="metric-label">IMAGE CATEGORIES</div>
            <div class="metric-value">08</div>
        </div>
        """)

    with col3:
        render_html("""
        <div class="metric-card">
            <div class="metric-label">TEST ACCURACY</div>
            <div class="metric-value">82.5%</div>
        </div>
        """)

    st.write("")

    left, right = st.columns([1.4, 1])

    with left:

        st.markdown(
            '<div class="section-title">About the AI Engine</div>',
            unsafe_allow_html=True
        )

        render_html("""
        <div class="panel">

            <h3 style="color:#55E2D0;">MobileNetV2</h3>

            <p style="color:#B1C4D0;">
            GastroScan AI uses transfer learning with a pretrained
            MobileNetV2 architecture to classify gastrointestinal
            endoscopy images into eight dataset categories.
            </p>

            <hr>

            <p style="color:#B1C4D0;">
            <b>Input:</b> 224 × 224 RGB image<br>
            <b>Architecture:</b> CNN · Transfer Learning<br>
            <b>Output:</b> 8 image categories
            </p>

        </div>
        """)

    with right:

        st.markdown(
            '<div class="section-title">Quick Navigation</div>',
            unsafe_allow_html=True
        )

        render_html("""
        <div class="panel">

            <p>🔬 <b>AI Image Analysis</b></p>

            <p style="color:#91A8B8;font-size:13px;">
                Upload and analyze an endoscopy image.
            </p>

            <hr>

            <p>🌡️ <b>Grad-CAM Visualization</b></p>

            <p style="color:#91A8B8;font-size:13px;">
                Explore image regions influencing the prediction.
            </p>

            <hr>

            <p>📊 <b>Analytics & Reports</b></p>

            <p style="color:#91A8B8;font-size:13px;">
                Review previous analysis results.
            </p>

        </div>
        """)

    st.info(
        "Research and educational prototype only. "
        "Not intended for clinical diagnosis or treatment decisions."
    )


# ==================================================
# 10. AI IMAGE ANALYSIS PAGE
# ==================================================

elif page == "AI Image Analysis":

    st.markdown(
        '<div class="section-title">AI Image Analysis</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Upload a gastrointestinal endoscopy image to generate "
        "an AI classification and Grad-CAM visualization."
    )

    uploaded_file = st.file_uploader(
        "Upload Endoscopy Image",
        type=["jpg", "jpeg", "png"],
        key="endoscopy_uploader"
    )

    if uploaded_file is not None:

        try:

            uploaded_bytes = uploaded_file.getvalue()

            if not uploaded_bytes:
                st.error("Uploaded file is empty.")
                st.stop()

            upload_id = hashlib.md5(
                uploaded_bytes
            ).hexdigest()

            if upload_id != st.session_state.current_upload_id:

                st.session_state.current_upload_id = upload_id
                st.session_state.current_result = None

            original_image = Image.open(
                BytesIO(uploaded_bytes)
            ).convert("RGB")

            st.markdown("### Original Image Preview")

            # Display original uploaded image directly
            st.image(
                uploaded_bytes,
                caption=uploaded_file.name,
                width=450,
                output_format="PNG"
            )

            resized_image = original_image.resize(
                IMAGE_SIZE
            )

            image_array = np.array(
                resized_image,
                dtype=np.uint8
            )

            st.success(
                "Image uploaded successfully!"
            )

            st.markdown("---")

            if st.button(
                "⚡ Analyze Image",
                width="stretch",
                key="analyze_button"
            ):

                with st.spinner(
                    "AI engine is analyzing the image..."
                ):

                    model = load_gastroscan_model()

                    class_names = load_classes()

                    if len(class_names) != 8:
                        raise ValueError(
                            "Expected 8 class names in class_names.json."
                        )

                    processed_image = preprocess_input(
                        image_array.astype(np.float32)
                    )

                    input_image = np.expand_dims(
                        processed_image,
                        axis=0
                    )

                    predictions = model.predict(
                        input_image,
                        verbose=0
                    )

                    predicted_class = int(
                        np.argmax(predictions[0])
                    )

                    confidence = float(
                        predictions[0][predicted_class]
                    ) * 100

                    predicted_label = class_names[
                        predicted_class
                    ]

                    # Save prediction first.
                    # Grad-CAM failure should not remove prediction.

                    result = {
                        "timestamp": datetime.now().strftime(
                            "%d-%m-%Y %I:%M:%S %p"
                        ),
                        "filename": uploaded_file.name,
                        "prediction": predicted_label,
                        "confidence": round(confidence, 2)
                    }

                    st.session_state.current_result = {
                        "result": result,
                        "original": np.array(original_image),
                        "heatmap": None,
                        "overlay": None,
                        "gradcam_error": None,
                        "probabilities": predictions[0].tolist(),
                        "classes": class_names,
                        "upload_id": upload_id
                    }

                    # Generate Grad-CAM separately

                    try:

                        heatmap, overlay = generate_gradcam(
                            model,
                            image_array,
                            predicted_class
                        )

                        st.session_state.current_result[
                            "heatmap"
                        ] = heatmap

                        st.session_state.current_result[
                            "overlay"
                        ] = overlay

                    except Exception as gradcam_error:

                        st.session_state.current_result[
                            "gradcam_error"
                        ] = str(gradcam_error)

                    st.session_state.history.append(result)

                    st.success(
                        "Image prediction completed!"
                    )

        except Exception as error:

            st.error(
                f"Image processing failed: {error}"
            )

    else:

        st.info(
            "Please upload an endoscopy image to begin analysis."
        )

        st.session_state.current_result = None
        st.session_state.current_upload_id = None


# ==================================================
# 11. DISPLAY PREDICTION AND VISUALIZATIONS
# ==================================================

if page == "AI Image Analysis":

    current = st.session_state.current_result

    if (
        current is not None
        and current.get("upload_id") == st.session_state.current_upload_id
    ):

        result = current["result"]

        st.markdown("---")

        st.markdown(
            '<div class="section-title">AI Prediction Result</div>',
            unsafe_allow_html=True
        )

        result_col1, result_col2 = st.columns(2)

        with result_col1:

            st.markdown("**PREDICTED CATEGORY**")

            render_html(f"""
            <div class="metric-card">
                <div class="metric-value" style="font-size:23px;">
                    {result['prediction'].replace('-', ' ').title()}
                </div>
            </div>
            """)

        with result_col2:

            st.markdown("**MODEL CONFIDENCE**")

            render_html(f"""
            <div class="metric-card">
                <div class="metric-value">
                    {result['confidence']}%
                </div>
            </div>
            """)

        st.write("")

        # Original image and Grad-CAM visualizations

        st.markdown(
            '<div class="section-title">Image Visualization</div>',
            unsafe_allow_html=True
        )

        if current["heatmap"] is not None and current["overlay"] is not None:

            image_col1, image_col2, image_col3 = st.columns(3)

            with image_col1:

                st.image(
                    current["original"],
                    caption="Original Endoscopy Image",
                    channels="RGB",
                    width="stretch"
                )

            with image_col2:

                st.image(
                    current["heatmap"],
                    caption="Grad-CAM Heatmap",
                    channels="RGB",
                    width="stretch"
                )

            with image_col3:

                st.image(
                    current["overlay"],
                    caption="Grad-CAM Overlay",
                    channels="RGB",
                    width="stretch"
                )

            st.caption(
                "Grad-CAM highlights image regions that influenced "
                "the model's prediction. It does not confirm a disease."
            )

        else:

            st.image(
                current["original"],
                caption="Original Endoscopy Image",
                channels="RGB",
                width="stretch"
            )

            st.warning(
                "Prediction completed, but Grad-CAM could not be generated."
            )

            if current["gradcam_error"]:
                st.code(
                    current["gradcam_error"]
                )

        # Category probabilities

        st.markdown("#### Category Probabilities")

        probability_df = pd.DataFrame({
            "Category": current["classes"],
            "Probability": [
                round(value * 100, 2)
                for value in current["probabilities"]
            ]
        })

        probability_df = probability_df.sort_values(
            by="Probability",
            ascending=False
        )

        st.dataframe(
            probability_df,
            width="stretch",
            hide_index=True
        )


# ==================================================
# 12. ANALYSIS HISTORY PAGE
# ==================================================

elif page == "Analysis History":

    st.markdown(
        '<div class="section-title">Analysis History</div>',
        unsafe_allow_html=True
    )

    if len(st.session_state.history) == 0:

        st.info(
            "No analysis records yet. Analyze an image to create history."
        )

    else:

        history_df = pd.DataFrame(
            st.session_state.history
        )

        st.dataframe(
            history_df,
            width="stretch",
            hide_index=True
        )

        csv_data = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download History CSV",
            data=csv_data,
            file_name="gastroscan_history.csv",
            mime="text/csv"
        )


# ==================================================
# 13. ANALYTICS PAGE
# ==================================================

elif page == "Analytics":

    st.markdown(
        '<div class="section-title">Analysis Analytics</div>',
        unsafe_allow_html=True
    )

    history = st.session_state.history

    if len(history) == 0:

        st.info(
            "Analytics will appear after you analyze images."
        )

    else:

        history_df = pd.DataFrame(history)

        total = len(history_df)

        average_confidence = history_df[
            "confidence"
        ].mean()

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Total Analyses",
                total
            )

        with col2:

            st.metric(
                "Average Confidence",
                f"{average_confidence:.2f}%"
            )

        st.markdown(
            "#### Predicted Category Distribution"
        )

        category_counts = history_df[
            "prediction"
        ].value_counts()

        st.bar_chart(
            category_counts
        )


# ==================================================
# 14. REPORTS PAGE
# ==================================================

elif page == "Reports":

    st.markdown(
        '<div class="section-title">Analysis Reports</div>',
        unsafe_allow_html=True
    )

    if st.session_state.current_result is None:

        st.info(
            "Analyze an image first to generate a report."
        )

    else:

        result = st.session_state.current_result["result"]

        report_text = f"""

GASTROSCAN AI
ENDOVISION ANALYSIS REPORT

-----------------------------------

Image Name: {result['filename']}

Analysis Date: {result['timestamp']}

Predicted Category: {result['prediction']}

Model Confidence: {result['confidence']}%

-----------------------------------

Model: MobileNetV2

Input Image Size: 224 x 224

Task: 8-category image classification

NOTE:

This report is generated by an educational AI prototype.

The prediction is not a medical diagnosis.

It must not be used as a substitute for professional
medical evaluation.

"""

        render_html(f"""
        <div class="panel">

            <h3 style="color:#55E2D0;">
                Analysis Report Preview
            </h3>

            <p>
                <b>Image:</b> {result['filename']}
            </p>

            <p>
                <b>Predicted Category:</b>
                {result['prediction']}
            </p>

            <p>
                <b>Confidence:</b>
                {result['confidence']}%
            </p>

            <p>
                <b>Analysis Time:</b>
                {result['timestamp']}
            </p>

        </div>
        """)

        st.download_button(
            "Download Analysis Report",
            data=report_text,
            file_name="gastroscan_analysis_report.txt",
            mime="text/plain",
            width="stretch"
        )


# ==================================================
# 15. FOOTER
# ==================================================

st.markdown("---")

render_html("""
<div style="text-align:center;
color:#718B9B;
font-size:11px;
padding:10px;">

    GASTROSCAN AI · ENDOVISION PLATFORM

    <br>

    AI Research & Educational Prototype · Not for Clinical Diagnosis

</div>
""")