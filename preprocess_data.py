
import json
import pandas as pd
import tensorflow as tf

from tensorflow.keras.applications.mobilenet_v2 import preprocess_input  # type: ignore[reportMissingImports]

# Settings
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16

# Load dataset CSV
data = pd.read_csv("dataset_split.csv")

# Class names
class_names = sorted(data["label"].unique())

# Create class-to-number mapping
class_to_index = {
    name: index
    for index, name in enumerate(class_names)
}

print("Classes:", class_names)

# Save class names for future prediction
with open("class_names.json", "w") as file:
    json.dump(class_names, file, indent=4)


# Image loading and preprocessing function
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


# Create TensorFlow dataset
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
        num_parallel_calls=2
    )

    if split_name == "train":
        dataset = dataset.shuffle(
            buffer_size=1000,
            seed=42
        )

    dataset = dataset.batch(BATCH_SIZE)

    dataset = dataset.prefetch(1)

    return dataset


# Create train, validation and test datasets
train_dataset = create_dataset("train")

validation_dataset = create_dataset("validation")

test_dataset = create_dataset("test")


# Verify one batch
images, labels = next(iter(train_dataset))

print("\nPREPROCESSING SUCCESSFUL")
print("-----------------------------")

print("Image batch shape:", images.shape)
print("Label batch shape:", labels.shape)

print("Minimum pixel value:", float(tf.reduce_min(images)))
print("Maximum pixel value:", float(tf.reduce_max(images)))

print("\nTraining batches:", len(train_dataset))
print("Validation batches:", len(validation_dataset))
print("Testing batches:", len(test_dataset))

print("\nClass mapping:")
print(class_to_index)
