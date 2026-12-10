
from pathlib import Path
from PIL import Image, ImageDraw
import math

root = Path("data/raw/archive/Finalize")
labels_dir = root / "labels" / "train"
images_dir = root / "images" / "train"

output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

samples = {i: [] for i in range(6)}

for label_file in labels_dir.glob("*.txt"):
    image_file = images_dir / (label_file.stem + ".jpg")

    if not image_file.exists():
        for ext in [".png", ".jpeg", ".webp"]:
            candidate = images_dir / (label_file.stem + ext)
            if candidate.exists():
                image_file = candidate
                break

    if not image_file.exists():
        continue

    image = Image.open(image_file).convert("RGB")
    width, height = image.size

    for line in label_file.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue

        class_id = int(parts[0])
        if class_id not in samples or len(samples[class_id]) >= 6:
            continue

        xc, yc, bw, bh = map(float, parts[1:5])
        x1 = max(0, int((xc - bw / 2) * width))
        y1 = max(0, int((yc - bh / 2) * height))
        x2 = min(width, int((xc + bw / 2) * width))
        y2 = min(height, int((yc + bh / 2) * height))

        crop = image.crop((x1, y1, x2, y2))
        if crop.width > 5 and crop.height > 5:
            samples[class_id].append(crop)

cell_w, cell_h = 180, 190
columns = 6
rows = 6
sheet = Image.new("RGB", (columns * cell_w, rows * cell_h), "white")
draw = ImageDraw.Draw(sheet)

for class_id in range(6):
    x = class_id * cell_w
    draw.text((x + 8, 5), f"CLASS {class_id}", fill="black")

    for j, crop in enumerate(samples[class_id]):
        crop.thumbnail((cell_w - 16, cell_h - 35))
        col = class_id
        row = j
        px = col * cell_w + (cell_w - crop.width) // 2
        py = row * cell_h + 28
        sheet.paste(crop, (px, py))

sheet.save(output_dir / "class_samples.jpg")
print("Saved:", output_dir / "class_samples.jpg")
for i in range(6):
    print(f"Class {i}: {len(samples[i])} sample crops")
