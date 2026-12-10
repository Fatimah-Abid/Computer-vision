
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

root = Path("data/raw/archive/Finalize")
stem = "029399ed-97f9-4aeb-adfb-0a6a921aff50"

im = Image.open(root / "images/train" / f"{stem}.jpg").convert("RGB")
labels = (root / "labels/train" / f"{stem}.txt").read_text().splitlines()

names = ["Coca Cola", "Sprite", "Pepsi", "Mountain Dew", "7UP", "Fanta"]
draw = ImageDraw.Draw(im)
font = ImageFont.truetype("arial.ttf", 22)

W, H = im.size
for line in labels:
    if not line.strip():
        continue
    cls, xc, yc, bw, bh = map(float, line.split()[:5])
    x1, y1 = int((xc-bw/2)*W), int((yc-bh/2)*H)
    x2, y2 = int((xc+bw/2)*W), int((yc+bh/2)*H)
    text = names[int(cls)]
    draw.rectangle((x1, y1, x2, y2), outline="red", width=4)
    box = draw.textbbox((x1, max(0, y1-28)), text, font=font)
    draw.rectangle(box, fill="black")
    draw.text((x1, max(0, y1-28)), text, fill="yellow", font=font)

out = Path("outputs/ground_truth_readable.jpg")
im.save(out)
print("Saved:", out.resolve())
