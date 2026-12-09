
import json
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 8

tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(2)

# Load dataset information
data = pd.read_csv("dataset_split.csv")

with open("class_names.json", "r") as file:
    class_names = json.load(file)

class_to_index = {
    name: index for index, name in enumerate(class_names)
}

# Load and preprocess images
def load_and_preprocess(image_path, label):
    image = tf.io.read_file(image_path)
    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMAGE_SIZE)
    image = preprocess_input(image)

    return image, label


# Create test dataset
test_data = data[data["split"] == "test"]

image_paths = test_data["image_path"].values
labels = [
    class_to_index[name]
    for name in test_data["label"]
]

test_dataset = tf.data.Dataset.from_tensor_slices(
    (image_paths, labels)
)

test_dataset = test_dataset.map(
    load_and_preprocess,
    num_parallel_calls=1
)

test_dataset = test_dataset.batch(BATCH_SIZE)
test_dataset = test_dataset.prefetch(1)

# Load best trained model
print("Loading best trained model...")

model = load_model(
    "best_gastroscan_model.keras",
    compile=False
)

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Evaluate model
print("\nEvaluating test dataset...")

test_loss, test_accuracy = model.evaluate(test_dataset)

print("\nTEST RESULTS")
print("Test Loss:", round(float(test_loss), 4))
print("Test Accuracy:", round(float(test_accuracy) * 100, 2), "%")

# Generate predictions
print("\nGenerating predictions...")

predictions = model.predict(test_dataset)
predicted_labels = np.argmax(predictions, axis=1)

actual_labels = np.concatenate([
    batch_labels.numpy()
    for _, batch_labels in test_dataset
])

# Classification report
print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        actual_labels,
        predicted_labels,
        target_names=class_names,
        zero_division=0
    )
)

# Confusion matrix
print("\nCONFUSION MATRIX")

matrix = confusion_matrix(
    actual_labels,
    predicted_labels
)

print(matrix)

print("\nMODEL EVALUATION COMPLETED!")
