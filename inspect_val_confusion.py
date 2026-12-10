
from ultralytics import YOLO

model_path = "runs/detect/runs/retail/baseline/weights/best.pt"
data_path = "data/processed/retail/data.yaml"

print("\nValidation check shuru ho raha hai...")
print("Model:", model_path)
print("Dataset:", data_path)

model = YOLO(model_path)

metrics = model.val(
    data=data_path,
    split="val",
    imgsz=416,
    batch=4,
    device="cpu",
    workers=0,
    plots=False,
    verbose=False
)

print("\n========== VALIDATION RESULTS ==========")
print("Precision:", round(metrics.box.mp, 3))
print("Recall:", round(metrics.box.mr, 3))
print("mAP50:", round(metrics.box.map50, 3))
print("mAP50-95:", round(metrics.box.map, 3))

print("\n========== CLASS NAMES ==========")
print(model.names)

print("\n========== CONFUSION MATRIX ==========")
cm = metrics.confusion_matrix.matrix
print(cm)

print("\nRows = Actual classes")
print("Columns = Predicted classes")
print("Class order:", model.names)
print("\nCheck complete.")
