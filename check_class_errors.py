
from pathlib import Path
import yaml
import numpy as np
from ultralytics import YOLO

ROOT = Path("data/processed/retail")
MODEL_PATH = "runs/detect/runs/retail/baseline/weights/best.pt"
CONF = 0.10
IOU_MATCH = 0.50

with open(ROOT / "data.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

names = config["names"]
names = {int(k): str(v) for k, v in names.items()}
class_ids = sorted(names)
n = len(class_ids)
background = n

cm = np.zeros((n + 1, n + 1), dtype=int)
model = YOLO(MODEL_PATH)

image_dir = ROOT / "images" / "val"
label_dir = ROOT / "labels" / "val"
images = sorted(
    p for p in image_dir.iterdir()
    if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
)

def read_labels(path, width, height):
    result = []
    if not path.exists():
        return result

    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue

        cls = int(parts[0])
        x, y, w, h = map(float, parts[1:])
        result.append([
            cls,
            (x - w / 2) * width,
            (y - h / 2) * height,
            (x + w / 2) * width,
            (y + h / 2) * height
        ])
    return result

def iou(a, b):
    x1 = max(a[1], b[0])
    y1 = max(a[2], b[1])
    x2 = min(a[3], b[2])
    y2 = min(a[4], b[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[3] - a[1]) * max(0, a[4] - a[2])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0

print("Checking validation images:", len(images))
print("Matching boxes at IoU >=", IOU_MATCH)

for image_path in images:
    label_path = label_dir / (image_path.stem + ".txt")
    pred = model.predict(
        source=str(image_path),
        conf=CONF,
        imgsz=416,
        device="cpu",
        verbose=False
    )[0]

    h, w = pred.orig_shape
    gt = read_labels(label_path, w, h)
    detections = []

    if pred.boxes is not None:
        for box in pred.boxes:
            xyxy = box.xyxy[0].cpu().tolist()
            detections.append([
                int(box.cls.item()),
                *xyxy,
                float(box.conf.item())
            ])

    candidates = []
    for gi, g in enumerate(gt):
        for di, d in enumerate(detections):
            overlap = iou(g, d[1:5])
            if overlap >= IOU_MATCH:
                candidates.append((overlap, gi, di))

    candidates.sort(reverse=True)
    used_gt, used_det = set(), set()

    for overlap, gi, di in candidates:
        if gi in used_gt or di in used_det:
            continue
        actual = gt[gi][0]
        predicted = detections[di][0]
        if actual in class_ids and predicted in class_ids:
            cm[class_ids.index(actual), class_ids.index(predicted)] += 1
        used_gt.add(gi)
        used_det.add(di)

    for gi, g in enumerate(gt):
        if gi not in used_gt and g[0] in class_ids:
            cm[class_ids.index(g[0]), background] += 1

    for di, d in enumerate(detections):
        if di not in used_det and d[0] in class_ids:
            cm[background, class_ids.index(d[0])] += 1

print("\nClass order:")
for i in class_ids:
    print(i, "=", names[i])

print("\nRows = ACTUAL | Columns = PREDICTED")
print("Last row/column = background (misses / extra detections)")
print(cm)

sprite = class_ids.index(1)
dew = class_ids.index(3)
print("\nActual Sprite objects matched as Mountain Dew:", cm[sprite, dew])
print("Actual Sprite objects correctly matched:", cm[sprite, sprite])
print("Actual Mountain Dew matched as Sprite:", cm[dew, sprite])
print("\nDone.")
