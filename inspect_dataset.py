from pathlib import Path
from PIL import Image, ImageDraw
import math

root = Path("data/raw/archive/Finalize")
files = sorted((root / "images/train").glob("*.jpg"))[:12]

thumb_w, thumb_h = 400, 280
cols = 3
rows = math.ceil(len(files) / cols)

sheet = Image.new("RGB", (cols * thumb_w, rows * (thumb_h + 30)), "white")
draw = ImageDraw.Draw(sheet)

for i, path in enumerate(files):
    img = Image.open(path).convert("RGB")
    w, h = img.size
    scale = min(thumb_w / w, thumb_h / h)
    img = img.resize((int(w * scale), int(h * scale)))

    x = (i % cols) * thumb_w
    y = (i // cols) * (thumb_h + 30)
    sheet.paste(img, (x, y + 25))

    label_file = root / "labels/train" / (path.stem + ".txt")

    if label_file.exists():
        for line in label_file.read_text().splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue

            cls = int(parts[0])
            cx, cy, bw, bh = map(float, parts[1:])

            x1 = x + (cx - bw / 2) * w * scale
            y1 = y + 25 + (cy - bh / 2) * h * scale
            x2 = x + (cx + bw / 2) * w * scale
            y2 = y + 25 + (cy + bh / 2) * h * scale

            draw.rectangle((x1, y1, x2, y2), outline="red", width=2)
            draw.text((x1, max(y + 25, y1 - 12)), str(cls), fill="yellow")

    draw.text((x + 5, y + 5), path.name[:35], fill="black")

out = Path("outputs/dataset_contact_sheet.jpg")
out.parent.mkdir(parents=True, exist_ok=True)
sheet.save(out)

print("Saved:", out.resolve())