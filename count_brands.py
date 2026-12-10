
from pathlib import Path
from collections import Counter
import csv
from ultralytics import YOLO

model_path = Path(
    "runs/detect/runs/retail/baseline/weights/best_named.pt"
)
image_dir = Path("data/processed/retail/images/test")
output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

model = YOLO(str(model_path))
brand_names = model.names

results = model.predict(
    source=str(image_dir),
    imgsz=416,
    conf=0.25,
    device="cpu",
    verbose=False
)

overall_counts = Counter()
rows = []

for result in results:
    image_name = Path(result.path).name
    counts = Counter()

    if result.boxes is not None:
        for class_id in result.boxes.cls.cpu().tolist():
            brand = brand_names[int(class_id)]
            counts[brand] += 1
            overall_counts[brand] += 1

    row = {"image": image_name}
    for brand in brand_names.values():
        row[brand] = counts.get(brand, 0)

    rows.append(row)

    print(f"\nImage: {image_name}")
    for brand in brand_names.values():
        if counts.get(brand, 0) > 0:
            print(f"  {brand}: {counts[brand]}")

csv_path = output_dir / "brand_counts.csv"
fieldnames = ["image"] + list(brand_names.values())

with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print("\n===== OVERALL DETECTION COUNTS =====")
for brand in brand_names.values():
    print(f"{brand}: {overall_counts.get(brand, 0)}")

print(f"\nCSV saved to: {csv_path}")
