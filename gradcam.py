
import json
import cv2
import numpy as np
import tensorflow as tf

from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

IMAGE_SIZE = (224, 224)

# Load trained model
model = load_model(
    "best_gastroscan_model.keras",
    compile=False
)

# Load class names
with open("class_names.json", "r") as file:
    class_names = json.load(file)

# Access MobileNetV2 base model
base_model = model.get_layer("mobilenetv2_1.00_224")

# Create intermediate feature model
feature_model = tf.keras.Model(
    inputs=base_model.input,
    outputs=[
        base_model.get_layer("out_relu").output,
        base_model.output
    ]
)

# Access classification layers
pooling_layer = model.get_layer("global_average_pooling2d")
dropout_layer = model.get_layer("dropout")
classifier_layer = model.get_layer("dense")


def generate_gradcam(image_path):

    # Load original image
    original_image = Image.open(image_path).convert("RGB")
    original_image = original_image.resize(IMAGE_SIZE)

    image_array = np.array(original_image)

    # Preprocess image
    input_image = preprocess_input(
        image_array.astype(np.float32)
    )

    input_image = np.expand_dims(input_image, axis=0)

    # Generate Grad-CAM
    with tf.GradientTape() as tape:

        conv_outputs, base_output = feature_model(
            input_image,
            training=False
        )

        x = pooling_layer(base_output)
        x = dropout_layer(x, training=False)

        predictions = classifier_layer(x)

        predicted_class = tf.argmax(
            predictions[0]
        )

        class_score = predictions[:, predicted_class]

    # Calculate gradients
    gradients = tape.gradient(
        class_score,
        conv_outputs
    )

    # Calculate channel importance
    pooled_gradients = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(
        conv_outputs * pooled_gradients,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap = heatmap / (
        tf.reduce_max(heatmap) + 1e-8
    )

    heatmap = heatmap.numpy()

    # Resize heatmap
    heatmap = cv2.resize(
        heatmap,
        IMAGE_SIZE
    )

    heatmap = np.uint8(255 * heatmap)

    # Apply color map
    colored_heatmap = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET
    )

    # Convert original image to BGR
    original_bgr = cv2.cvtColor(
        image_array,
        cv2.COLOR_RGB2BGR
    )

    # Create overlay
    overlay = cv2.addWeighted(
        original_bgr,
        0.6,
        colored_heatmap,
        0.4,
        0
    )

    # Prediction details
    confidence = float(
        predictions[0][predicted_class]
    ) * 100

    predicted_label = class_names[
        int(predicted_class)
    ]

    # Save images
    cv2.imwrite(
        "gradcam_heatmap.jpg",
        colored_heatmap
    )

    cv2.imwrite(
        "gradcam_overlay.jpg",
        overlay
    )

    print("\nGRAD-CAM ANALYSIS COMPLETED!")
    print("Predicted Class:", predicted_label)
    print("Confidence:", round(confidence, 2), "%")
    print("Heatmap saved: gradcam_heatmap.jpg")
    print("Overlay saved: gradcam_overlay.jpg")


if __name__ == "__main__":

    image_path = input(
        "Enter endoscopy image path: "
    )

    generate_gradcam(image_path)
