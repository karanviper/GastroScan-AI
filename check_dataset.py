
from pathlib import Path

dataset_path = Path("dataset/kvasir-dataset-v2")

print("Dataset exists:", dataset_path.exists())

if dataset_path.exists():

    folders = []

    for folder in dataset_path.iterdir():
        if folder.is_dir():
            folders.append(folder)

    total_images = 0

    print("\nCLASS-WISE IMAGE COUNT")
    print("-" * 35)

    for folder in folders:

        image_count = 0

        for file in folder.iterdir():
            if file.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                image_count = image_count + 1

        print(folder.name, ":", image_count)

        total_images = total_images + image_count

    print("\nTotal classes:", len(folders))
    print("Total images:", total_images)

else:
    print("Dataset folder not found!")
    print("Please check the extracted folder location.")
