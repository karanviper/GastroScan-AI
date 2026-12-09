
import tensorflow as tf

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import (
    Input,
    GlobalAveragePooling2D,
    Dropout,
    Dense
)
from tensorflow.keras.models import Model

# Image and class settings
IMAGE_SIZE = (224, 224)
NUM_CLASSES = 8

# Input layer
inputs = Input(shape=(224, 224, 3))

# Load pretrained MobileNetV2
base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

# Freeze pretrained layers
base_model.trainable = False

# Build classification layers
x = base_model(inputs, training=False)
x = GlobalAveragePooling2D()(x)
x = Dropout(0.3)(x)

outputs = Dense(
    NUM_CLASSES,
    activation="softmax"
)(x)

# Create model
model = Model(inputs=inputs, outputs=outputs)

# Compile model
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Display model details
model.summary()

print("\nModel architecture created successfully!")
print("Total parameters:", model.count_params())
print(
    "Trainable parameters:",
    model.count_params() - base_model.count_params()
)

model.save("gastroscan_model.keras")

print("Model saved successfully!")
