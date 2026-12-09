
import json
import pandas as pd
import tensorflow as tf

from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# CPU-friendly settings
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 8
EPOCHS = 5

tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(2)

# Load dataset information
data = pd.read_csv("dataset_split.csv")

with open("class_names.json", "r") as file:
    class_names = json.load(file)

class_to_index = {
    name: index for index, name in enumerate(class_names)
}

# Image preprocessing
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


# Create TensorFlow datasets
def create_dataset(split_name):
    split_data = data[data["split"] == split_name]

    image_paths = split_data["image_path"].values
    labels = [
        class_to_index[name]
        for name in split_data["label"]
    ]

    dataset = tf.data.Dataset.from_tensor_slices(
        (image_paths, labels)
    )

    dataset = dataset.map(
        load_and_preprocess,
        num_parallel_calls=1
    )

    if split_name == "train":
        dataset = dataset.shuffle(
            buffer_size=1000,
            seed=42
        )

    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(1)

    return dataset


print("Loading training dataset...")

train_dataset = create_dataset("train")
validation_dataset = create_dataset("validation")

print("Training images:", len(data[data["split"] == "train"]))
print("Validation images:", len(data[data["split"] == "validation"]))

# Load saved model
print("\nLoading MobileNetV2 model...")

model = load_model("gastroscan_model.keras")

# Training callbacks
checkpoint = tf.keras.callbacks.ModelCheckpoint(
    "best_gastroscan_model.keras",
    monitor="val_accuracy",
    save_best_only=True,
    mode="max",
    verbose=1
)

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=2,
    restore_best_weights=True,
    verbose=1
)

csv_logger = tf.keras.callbacks.CSVLogger(
    "training_log.csv"
)

# Start training
print("\nGASTROSCAN AI TRAINING STARTED!")

history = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=EPOCHS,
    callbacks=[
        checkpoint,
        early_stopping,
        csv_logger
    ]
)

# Save final model
model.save("gastroscan_model.keras")

print("\nTRAINING COMPLETED SUCCESSFULLY!")
print("Best model: best_gastroscan_model.keras")
print("Final model: gastroscan_model.keras")
print("Training log: training_log.csv")
