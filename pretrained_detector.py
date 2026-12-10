
from pathlib import Path

import cv2
from ultralytics import YOLO

# Project root directory
ROOT = Path(__file__).resolve().parents[2]

# Output directory
OUTPUT_DIR = ROOT / "outputs" / "predictions"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def detect_products(image_path: str):
    """Detect objects in an image using pretrained YOLO."""

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    # Pretrained model; downloads weights on first run
    model = YOLO("yolo11n.pt")

    results = model.predict(
        source=str(image_path),
        conf=0.25,
        verbose=False,
    )

    result = results[0]
    annotated_image = result.plot()

    output_path = OUTPUT_DIR / f"{image_path.stem}_detected.jpg"
    cv2.imwrite(str(output_path), annotated_image)

    # COCO class 0 is person, not a retail product.
    # Count common packaged retail items by their predicted COCO classes.
    retail_classes = {
        "bottle",
        "cup",
        "bowl",
        "banana",
        "apple",
        "sandwich",
        "orange",
        "broccoli",
        "carrot",
        "donut",
        "cake",
    }

    detections = []

    for box in result.boxes:
        class_id = int(box.cls.item())
        label = model.names[class_id]
        confidence = float(box.conf.item())

        detections.append({
            "label": label,
            "confidence": round(confidence, 3),
            "box": [round(float(v), 2) for v in box.xyxy[0].tolist()],
        })

    retail_count = sum(
        detection["label"] in retail_classes
        for detection in detections
    )

    return {
        "total_detections": len(detections),
        "estimated_retail_items": retail_count,
        "detections": detections,
        "output_image": str(output_path),
    }


if __name__ == "__main__":
    import json
    import sys

    if len(sys.argv) < 2:
        print("Usage: python src/detection/pretrained_detector.py path_to_image")
        raise SystemExit(1)

    result = detect_products(sys.argv[1])
    print(json.dumps(result, indent=2))
