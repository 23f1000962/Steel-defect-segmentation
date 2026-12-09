# Streamlit app: upload a steel-surface photo, see the 4 defect masks.
# Run locally:  streamlit run app.py

import io
import os

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

import model as m

EXAMPLES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples")

st.set_page_config(page_title="Steel Defect Segmentation", page_icon="🔍", layout="wide")


@st.cache_resource(show_spinner="Loading the model (first start only)...")
def get_model():
    return m.load_model()


@st.cache_data
def get_examples():
    labels = pd.read_csv(os.path.join(EXAMPLES_DIR, "labels.csv"), keep_default_na=False)
    examples = {}
    for name in ["defect_d", "defect_c", "defect_c+d", "defect_a", "defect_b", "clean"]:
        rows = labels[labels["example"] == name]
        image_id = rows["image_id"].iloc[0]
        examples[f"{name}  ({image_id})"] = (image_id, list(rows["mask_rle"]))
    return examples


def png_bytes(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def legend():
    parts = []
    for c, name in enumerate(m.CLASSES):
        r, g, b = m.COLORS[c]
        parts.append(f"<span style='display:inline-block;width:12px;height:12px;border-radius:2px;"
                     f"background:rgb({r},{g},{b});margin:0 6px 0 14px;vertical-align:middle'></span>{name}")
    st.markdown("".join(parts), unsafe_allow_html=True)


# ---------- sidebar ----------
with st.sidebar:
    st.header("The Kaggle competition")
    st.markdown(
        "**Task:** find and outline surface defects on photos of steel sheets, pixel by pixel "
        "(semantic segmentation).\n\n"
        "- **Images:** grayscale, 128 × 800 pixels\n"
        "- **Data:** 11,393 training images, 3,000 test images\n"
        "- **4 defect types:** `defect_a` … `defect_d`\n"
        "- One image can have several defect types, but their masks never overlap\n"
        "- 48% of images are clean; `defect_b` is the rarest (313 images)\n"
        "- Answers are submitted as run-length encoded (RLE) masks"
    )
    with st.expander("How submissions are scored"):
        st.markdown(
            "Each (image, defect type) pair is scored:\n\n"
            "- **0.7 ×** Dice overlap, on pairs that have the defect\n"
            "- **0.2 ×** (1 − false-alarm area), on pairs without it\n"
            "- **0.1 ×** share of empty pairs predicted empty\n\n"
            "84% of pairs are empty, so a model that predicts nothing scores only 0.30."
        )

    st.header("The model")
    st.markdown(
        "**U-Net** with an **EfficientNet-B3** encoder pretrained on ImageNet (13.2 M weights), "
        "built with `segmentation_models_pytorch`.\n\n"
        "- **Encoder** shrinks the image to learn *what* is there\n"
        "- **Decoder** grows it back to say *where*\n"
        "- **Skip connections** carry fine detail from encoder to decoder\n"
        "- **Output:** 4 masks, one per defect type, each with its own sigmoid (yes/no per pixel)\n"
        "- **Label head:** 4 extra \"is this defect in the image?\" outputs, used during training"
    )
    with st.expander("How it was trained"):
        st.markdown(
            "- **Loss:** BCE + Dice (per image, only where a defect exists) + 0.5 × label BCE\n"
            "- **Optimizer:** Adam, learning rate 0.001, cosine schedule, 40 epochs\n"
            "- **Batch** 16, mixed precision, early stopping (patience 10)\n"
            "- **Augmentation:** random horizontal and vertical flips\n"
            "- **Split:** 80% train / 20% validation, stratified by defect combination\n"
            "- **Hardware:** Kaggle NVIDIA T4 GPU, PyTorch 2.8"
        )
    with st.expander("How a prediction is made"):
        st.markdown(
            "1. Convert to grayscale and resize to 128 × 800\n"
            "2. Predict the image and its 2 flips, then average (test-time augmentation)\n"
            "3. Keep pixels above the class threshold\n"
            "4. Drop a class's mask if it is smaller than the minimum area\n\n"
            "Threshold and minimum area were tuned per class on the validation set:"
        )
        st.dataframe(pd.DataFrame({"class": m.CLASSES, "threshold": m.THRESHOLDS, "min area (px)": m.MIN_AREAS}),
                     hide_index=True, width="stretch")
    st.caption("Runs on CPU. One image takes about 1–3 seconds.")

# ---------- main ----------
st.title("Steel Surface Defect Segmentation")
st.write("Pick an example or upload a photo of a steel sheet. The model marks the pixels of each of the "
         "4 defect types. Images that are not 128 × 800 are resized to that size first.")

try:
    model = get_model()
except Exception as error:
    st.error(f"The model could not be loaded: {error}")
    st.stop()

source = st.radio("Image source", ["Example image", "Upload my own"], horizontal=True)

image = None
true_rles = None
if source == "Example image":
    examples = get_examples()
    choice = st.selectbox("Example (from the competition training data, with true masks)", list(examples))
    image_id, true_rles = examples[choice]
    image = Image.open(os.path.join(EXAMPLES_DIR, image_id + ".jpg"))
else:
    upload = st.file_uploader("Image file (JPG or PNG)", type=["jpg", "jpeg", "png", "bmp"])
    if upload is not None:
        try:
            image = Image.open(upload)
            image.load()
        except (UnidentifiedImageError, OSError):
            st.error("That file is not an image I can read. Please upload a JPG or PNG.")
            st.stop()

if image is None:
    st.info("Upload an image to start.")
    st.stop()

with st.spinner("Finding defects..."):
    gray, probs, masks, results, seconds = m.segment(model, image)

result_image = m.overlay(gray, masks)

found = [row["defect_type"] for row in results if row["present"]]
if found:
    st.success(f"Defects found: **{', '.join(found)}**  ·  {seconds} s")
else:
    st.success(f"No defects found  ·  {seconds} s")

legend()
st.caption("Each class has its own yes/no output, so one defect can be marked as more than one class "
           "(mixed colours). defect_a and defect_b are the hardest classes for this model.")
st.image(Image.fromarray((gray * 255).astype(np.uint8)), caption="Input (grayscale, 128 × 800)",
         width="stretch")
st.image(result_image, caption="Prediction", width="stretch")

if true_rles is not None:
    true_masks = [m.rle_to_mask(rle) for rle in true_rles]
    st.image(m.overlay(gray, true_masks), caption="True mask (from train.csv)", width="stretch")

table = pd.DataFrame(results).drop(columns=["rle"])
st.subheader("Per-class result")
st.dataframe(table, hide_index=True, width="stretch")

with st.expander("Probability maps (before threshold)"):
    for c, name in enumerate(m.CLASSES):
        heat = Image.fromarray((probs[c] * 255).astype(np.uint8))
        st.image(heat, caption=f"{name}: white = high probability", width="stretch")

st.subheader("Download")
rle_csv = pd.DataFrame({"defect_type": m.CLASSES, "mask_rle": [row["rle"] for row in results]}).to_csv(index=False)
col1, col2, col3 = st.columns(3)
col1.download_button("Overlay (PNG)", png_bytes(result_image), "overlay.png", "image/png")
col2.download_button("Label mask (PNG, 0-4)", png_bytes(m.label_mask(masks)), "mask.png", "image/png")
col3.download_button("Masks as RLE (CSV)", rle_csv, "masks_rle.csv", "text/csv")
