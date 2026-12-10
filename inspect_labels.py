
from pathlib import Path
from PIL import Image, ImageDraw

root = Path("data/raw/archive/Finalize")
stem = "029399ed-97f9-4aeb-adfb-0a6a921aff50"

image_path = root / "images" / "train" / f"{stem}.jpg"
label_path = root / "labels" / "train" / f"{stem}.txt"

image = Image.open(image_path).convert("RGB")
draw = ImageDraw.Draw(image)

names = {
    0: "Coca Cola",
    1: "Sprite",
    2: "Pepsi",
    3: "Mountain Dew",
    4: "7UP",
    5: "Fanta",
}

width, height = image.size

for line in label_path.read_text().splitlines():
    if not line.strip():
        continue

    cls, xc, yc, bw, bh = map(float, line.split()[:5])
    cls = int(cls)

    x1 = int((xc - bw / 2) * width)
    y1 = int((yc - bh / 2) * height)
    x2 = int((xc + bw / 2) * width)
    y2 = int((yc + bh / 2) * height)

    label = names.get(cls, f"Unknown {cls}")
    draw.rectangle((x1, y1, x2, y2), outline="red", width=3)
    draw.text((x1, max(0, y1 - 20)), label, fill="yellow")

out = Path("outputs/ground_truth_check.jpg")
out.parent.mkdir(parents=True, exist_ok=True)
image.save(out)

print("Image:", image_path)
print("Labels:", label_path)
print("Annotated image saved:", out.resolve())
print("Total labelled objects:", len(label_path.read_text().splitlines()))
