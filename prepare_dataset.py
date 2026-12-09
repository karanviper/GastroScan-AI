
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# Original dataset location
dataset_path = Path("dataset/kvasir-dataset-v2")

# Supported image formats
image_extensions = [".jpg", ".jpeg", ".png"]

# Read all image paths and labels
image_paths = []
labels = []

for folder in sorted(dataset_path.iterdir()):

    if folder.is_dir():

        for file in folder.iterdir():

            if file.suffix.lower() in image_extensions:

                image_paths.append(str(file))
                labels.append(folder.name)

print("Total images found:", len(image_paths))

# Create DataFrame
data = pd.DataFrame({
    "image_path": image_paths,
    "label": labels
})

# First split: 70% training, 30% temporary
train_data, temp_data = train_test_split(
    data,
    test_size=0.30,
    random_state=42,
    stratify=data["label"]
)

# Second split: 15% validation, 15% testing
validation_data, test_data = train_test_split(
    temp_data,
    test_size=0.50,
    random_state=42,
    stratify=temp_data["label"]
)

# Add split names
train_data = train_data.copy()
validation_data = validation_data.copy()
test_data = test_data.copy()

train_data["split"] = "train"
validation_data["split"] = "validation"
test_data["split"] = "test"

# Combine all records
final_data = pd.concat(
    [train_data, validation_data, test_data],
    ignore_index=True
)

# Save CSV
final_data.to_csv("dataset_split.csv", index=False)

# Display results
print("\nSPLIT SUMMARY")
print("-----------------------------")

print("Training images:", len(train_data))
print("Validation images:", len(validation_data))
print("Testing images:", len(test_data))
print("Total images:", len(final_data))

print("\nCLASS-WISE SPLIT")
print(
    final_data.groupby(["label", "split"])
    .size()
    .unstack(fill_value=0)
)

print("\nDataset split completed successfully!")
print("Saved file: dataset_split.csv")
