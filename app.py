
from pathlib import Path
from collections import Counter

import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.set_page_config(
    page_title="Smart Retail Shelf Intelligence",
    page_icon="🛒",
    layout="wide"
)

MODEL_PATH = Path(
    "runs/detect/runs/retail/baseline/weights/best_named.pt"
)

BRANDS = [
    "Coca Cola",
    "Sprite",
    "Pepsi",
    "Mountain Dew",
    "7UP",
    "Fanta",
]

st.title("🛒 Smart Retail Shelf Intelligence")
st.write(
    "Upload a retail shelf image to detect beverage brands "
    "and estimate their visible product counts."
)

if not MODEL_PATH.exists():
    st.error(f"Model file not found: {MODEL_PATH}")
    st.stop()

@st.cache_resource
def load_model(model_path):
    return YOLO(str(model_path))

model = load_model(str(MODEL_PATH))

uploaded_file = st.file_uploader(
    "Upload a shelf image",
    type=["jpg", "jpeg", "png", "webp"]
)

confidence = st.slider(
    "Detection confidence threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.25,
    step=0.05
)

st.caption(
    "Counts are model detections, not verified physical inventory. "
    "Brand results depend on correct class-ID mapping."
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    left, right = st.columns(2)

    with left:
        st.subheader("Original shelf image")
        st.image(image, use_container_width=True)

    if st.button("Analyze Shelf", type="primary"):
        with st.spinner("Detecting products..."):
            result = model.predict(
                source=image,
                imgsz=416,
                conf=confidence,
                device="cpu",
                verbose=False
            )[0]

            counts = Counter()

            if result.boxes is not None:
                for class_id in result.boxes.cls.cpu().tolist():
                    brand = model.names[int(class_id)]
                    counts[brand] += 1

            annotated = result.plot()
            annotated = Image.fromarray(annotated[:, :, ::-1].copy())

        with right:
            st.subheader("Detected products")
            st.image(annotated, use_container_width=True)

        st.subheader("Brand-wise counts")

        data = pd.DataFrame({
            "Brand": BRANDS,
            "Detected Products": [
                counts.get(brand, 0) for brand in BRANDS
            ]
        })

        metric_cols = st.columns(3)
        total = sum(counts.values())

        metric_cols[0].metric("Total detections", total)
        metric_cols[1].metric(
            "Brands detected",
            sum(counts.get(brand, 0) > 0 for brand in BRANDS)
        )
        metric_cols[2].metric("Confidence threshold", f"{confidence:.0%}")

        st.dataframe(data, use_container_width=True, hide_index=True)

        st.bar_chart(
            data.set_index("Brand")["Detected Products"]
        )

        csv = data.to_csv(index=False).encode("utf-8-sig")

        st.download_button(
            "Download brand counts (CSV)",
            data=csv,
            file_name="shelf_brand_counts.csv",
            mime="text/csv"
        )

        image_bytes_path = Path("outputs")
        image_bytes_path.mkdir(exist_ok=True)

        st.success("Shelf analysis complete!")
