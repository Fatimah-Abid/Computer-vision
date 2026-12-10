from pathlib import Path
from PIL import Image
import random
import shutil
import yaml

random.seed(42)

src = Path("data/raw/archive/Finalize")
dst = Path("data/processed/retail")

# Original training set ko train aur validation mein split karo
train_images = sorted((src / "images/train").glob("*.jpg"))
random.shuffle(train_images)

val_count = max(1, round(len(train_images) * 0.1))
val_images = train_images[:val_count]
new_train_images = train_images[val_count:]

splits = {
    "train": new_train_images,
    "val": val_images,
    "test": sorted((src / "images/test").glob("*.jpg")),
}

for split, images in splits.items():
    for image_path in images:
        label_path = src / "labels" / (
            "test" if split == "test" else "train"
        ) / f"{image_path.stem}.txt"

        if not label_path.exists():
            raise FileNotFoundError(f"Missing label: {label_path}")

        image_out = dst / "images" / split / image_path.name
        label_out = dst / "labels" / split / label_path.name

        image_out.parent.mkdir(parents=True, exist_ok=True)
        label_out.parent.mkdir(parents=True, exist_ok=True)

        shutil.copy2(image_path, image_out)
        shutil.copy2(label_path, label_out)

# Temporary class names until original names are identified
data_config = {
    "path": str(dst.resolve()),
    "train": "images/train",
    "val": "images/val",
    "test": "images/test",
    "names": {
        0: "class_0",
        1: "class_1",
        2: "class_2",
        3: "class_3",
        4: "class_4",
        5: "class_5",
    },
}

with open(dst / "data.yaml", "w", encoding="utf-8") as f:
    yaml.safe_dump(data_config, f, sort_keys=False)

print("Dataset prepared successfully!")
for split, images in splits.items():
    print(f"{split}: {len(images)} images")

print("Config:", (dst / "data.yaml").resolve())