# Streamlit app: upload a steel-surface photo, see the 4 defect masks.
# Run locally:  streamlit run app.py

import html
import io
import os

import pandas as pd
import streamlit as st
from PIL import Image

import decorations as deco
import model as m

EXAMPLES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples")

# Built-in examples: (name in labels.csv, title on the card)
EXAMPLES = [
    ("defect_d", "Defect D"),
    ("defect_c", "Defect C"),
    ("defect_c+d", "Defects C + D"),
    ("defect_a", "Defect A"),
    ("defect_b", "Defect B"),
    ("clean", "Clean sheet"),
]

st.set_page_config(page_title="Steel Defect Segmentation", page_icon="🔍", layout="wide")

# Page styles. Page colours and fonts come from .streamlit/config.toml (a light and a dark theme).
# These boxes use see-through greys and the text colour of the page, so they fit both themes.
st.markdown("""
<style>
.hero { padding: 1.4rem 8rem 1.6rem 1.6rem; margin-bottom: 1.2rem; }
@media (max-width: 640px) { .hero { padding: 1.2rem 1.1rem 1.3rem 1.1rem; } }
.eyebrow { font-family: 'IBM Plex Mono', monospace; font-size: 0.78rem; letter-spacing: 0.14em;
           opacity: 0.65; text-transform: uppercase; margin-bottom: 0.4rem; }
.hero h1 { font-size: 2.6rem; font-weight: 700; line-height: 1.1; margin: 0 0 0.6rem 0; padding: 0; }
.hero p { opacity: 0.75; font-size: 1.05rem; max-width: 46rem; margin: 0 0 1rem 0; }
.chip { display: inline-flex; align-items: center; gap: 0.45rem; padding: 0.25rem 0.7rem;
        margin: 0 0.4rem 0.4rem 0; border: 1px solid rgba(128,140,150,0.35); border-radius: 999px;
        font-family: 'IBM Plex Mono', monospace; font-size: 0.8rem; background: rgba(128,140,150,0.08); }
.dot { width: 0.6rem; height: 0.6rem; border-radius: 2px; display: inline-block; }
.section { font-family: 'IBM Plex Mono', monospace; font-size: 0.78rem; letter-spacing: 0.14em;
           text-transform: uppercase; opacity: 0.6; margin: 1.6rem 0 0.6rem 0; }
.verdict { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 1rem;
           padding: 1.1rem 1.3rem; border: 1px solid rgba(128,140,150,0.3); border-radius: 0.6rem;
           background: rgba(128,140,150,0.08); border-left: 4px solid var(--accent); margin-bottom: 1rem; }
.verdict .big { font-size: 1.5rem; font-weight: 600; margin-bottom: 0.4rem; }
.verdict .stats { font-family: 'IBM Plex Mono', monospace; font-size: 0.82rem; opacity: 0.7; text-align: right; }
.meta { font-family: 'IBM Plex Mono', monospace; font-size: 0.8rem; margin: 0.1rem 0 0.5rem 0;
        overflow-wrap: anywhere; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(13rem, 1fr)); gap: 0.8rem; }
.card { position: relative; border: 1px solid rgba(128,140,150,0.3); border-top: 3px solid var(--c); border-radius: 0.6rem;
        background: rgba(128,140,150,0.08); padding: 0.9rem 1rem 1rem 1rem; height: 100%; }
.card .head { display: flex; flex-wrap: wrap; gap: 0.4rem; justify-content: space-between; align-items: center;
              margin-bottom: 0.7rem; }
.card .name { font-family: 'IBM Plex Mono', monospace; font-weight: 600; }
.pill { font-family: 'IBM Plex Mono', monospace; font-size: 0.68rem; letter-spacing: 0.1em; padding: 0.15rem 0.5rem;
        border-radius: 999px; }
.pill.on { background: var(--c); color: #0e1317; font-weight: 600; }
.pill.off { border: 1px solid rgba(128,140,150,0.45); opacity: 0.7; }
.card .num { font-size: 1.9rem; font-weight: 600; line-height: 1; }
.card .unit { font-size: 0.85rem; opacity: 0.7; margin-left: 0.25rem; }
.card .sub { font-family: 'IBM Plex Mono', monospace; font-size: 0.78rem; opacity: 0.6; margin: 0.3rem 0 0.9rem 0; }
.bar { position: relative; height: 0.45rem; border-radius: 999px; background: rgba(128,140,150,0.25); }
.bar .fill { position: absolute; left: 0; top: 0; bottom: 0; border-radius: 999px; background: var(--c); }
.bar .tick { position: absolute; top: -0.25rem; bottom: -0.25rem; width: 2px; background: currentColor; }
/* Selected-sheet button: white text on graphite (light mode), dark text on light slate (dark mode) */
[data-testid="stBaseButton-primary"] { color: light-dark(#ffffff, #0e1317) !important; }
.barlabel { display: flex; justify-content: space-between; font-family: 'IBM Plex Mono', monospace;
            font-size: 0.72rem; opacity: 0.6; margin-top: 0.4rem; }
</style>
""", unsafe_allow_html=True)

# Light mode by default. Streamlit normally follows the visitor's device setting ("System").
# On a visitor's first visit only, switch that to "Light"; later choices in the ⋮ menu are kept.
st.html("""
<script>
if (!localStorage.getItem("steel-app-light-default")) {
    localStorage.setItem("steel-app-light-default", "done");
    for (const key of Object.keys(localStorage)) {
        if (key.startsWith("stActiveTheme-") && localStorage.getItem(key) === '"System"') {
            localStorage.setItem(key, '"Light"');
            if (window.matchMedia("(prefers-color-scheme: dark)").matches) {
                window.location.reload();      // the page was drawn dark; redraw it light
            }
        }
    }
}
</script>
""", unsafe_allow_javascript=True)


@st.cache_resource(show_spinner="Loading the model (first start only)...")
def get_model():
    return m.load_model()


@st.cache_data
def get_examples():
    # name -> (image id, the 4 true RLE masks)
    labels = pd.read_csv(os.path.join(EXAMPLES_DIR, "labels.csv"), keep_default_na=False)
    examples = {}
    for name, title in EXAMPLES:
        rows = labels[labels["example"] == name]
        examples[name] = (rows["image_id"].iloc[0], list(rows["mask_rle"]))
    return examples


@st.cache_data(max_entries=30, show_spinner=False)
def inspect(data):
    # Run the model on one image file (given as bytes). Cached, so switching between images is instant.
    image = Image.open(io.BytesIO(data))
    gray, probs, masks, results, seconds = m.segment(get_model(), image)
    return image.size, gray, probs, masks, results, seconds


def png_bytes(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def css_color(c):
    r, g, b = m.COLORS[c]
    return f"rgb({r},{g},{b})"


def chip(c):
    return f"<span class='chip'><span class='dot' style='background:{css_color(c)}'></span>{m.CLASSES[c]}</span>"


def section(title):
    # Section label with a little flower in front of it
    st.markdown(f"<div class='section'>{deco.flower(deco.PETALS[3], 14)} {title}</div>", unsafe_allow_html=True)


def class_card(c, row):
    # One card per defect type: detected or not, area, and peak confidence against the threshold
    if row["present"]:
        pill = "<span class='pill on'>DETECTED</span>"
    else:
        pill = "<span class='pill off'>CLEAR</span>"
    confidence = row["max_probability"] * 100
    threshold = row["threshold"] * 100
    # Joined without line breaks or indents, so Markdown does not treat it as a code block
    parts = [
        f"<div class='card' style='--c:{css_color(c)}'>",
        f"<div class='head'><span class='name'>{row['defect_type']}</span>"
        f"<span>{deco.flower(css_color(c), 16, slow=(c % 2 == 1))} {pill}</span></div>",
        f"<div><span class='num'>{row['area_percent']:.2f}</span><span class='unit'>% of sheet</span></div>",
        f"<div class='sub'>{row['area_pixels']:,} px marked</div>",
        "<div class='bar'>",
        f"<div class='fill' style='width:{confidence:.0f}%'></div>",
        f"<div class='tick' style='left:{threshold:.0f}%'></div>",
        "</div>",
        f"<div class='barlabel'><span>peak {row['max_probability']:.2f}</span>",
        f"<span>threshold {row['threshold']}</span></div>",
        "</div>",
    ]
    return "".join(parts)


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

# ---------- header ----------
st.markdown(f"<style>{deco.CSS}</style>", unsafe_allow_html=True)

# Header drawn like a blueprint, with a little bouquet on the right
st.markdown(
    "<div class='hero blueprint'>"
    + deco.bouquet() +
    "<div class='eyebrow'>Surface inspection · U-Net / EfficientNet-B3</div>"
    "<h1>Steel Defect Segmentation</h1>"
    "<p>Pick a steel sheet below or upload up to 5 of your own photos. The model outlines every pixel of "
    "the 4 defect types it was trained to find.</p>"
    + "".join(chip(c) for c in range(4))
    + deco.dimension("800 × 128 px") +
    "</div>",
    unsafe_allow_html=True,
)

try:
    model = get_model()
except Exception as error:
    st.error(f"The model could not be loaded: {error}")
    st.stop()

# ---------- choose an image ----------
source = st.segmented_control("Image source", ["Example sheets", "Upload your own"], default="Example sheets",
                              label_visibility="collapsed")

MAX_FILES = 5
items = []      # one entry per image: (file name, file bytes, true RLE masks or None)

if source == "Upload your own":
    uploads = st.file_uploader("Up to 5 images, 10 MB each (JPG or PNG, any size; each is resized to 128 × 800)",
                               type=["jpg", "jpeg", "png", "bmp"], accept_multiple_files=True,
                               max_upload_size=10)
    for upload in uploads:
        data = upload.getvalue()
        try:
            Image.open(io.BytesIO(data)).verify()       # quick check that it really is an image
        except Exception:
            st.error(f"{upload.name} is not an image I can read, so it was skipped. Use JPG or PNG.")
            continue
        items.append((upload.name, data, None))
    if len(items) > MAX_FILES:
        st.warning(f"You added {len(items)} images. Only the first {MAX_FILES} are inspected; "
                   "remove some to choose different ones.")
        items = items[:MAX_FILES]
    if not items:
        st.info("Add up to 5 images to start.")
        st.stop()
else:
    # Gallery of the 6 built-in sheets; the chosen one is remembered between clicks
    examples = get_examples()
    if "example" not in st.session_state:
        st.session_state["example"] = EXAMPLES[0][0]

    cells = []
    for row in [EXAMPLES[:3], EXAMPLES[3:]]:          # two rows of three (one column on a phone)
        cells += zip(st.columns(3), row)
    for column, (name, title) in cells:
        image_id, rles = examples[name]
        with column.container(border=True):
            st.image(os.path.join(EXAMPLES_DIR, image_id + ".jpg"), width="stretch")
            chosen = st.session_state["example"] == name
            if st.button(("● " if chosen else "") + title, key=f"pick_{name}", width="stretch",
                         type="primary" if chosen else "secondary"):
                st.session_state["example"] = name
                st.rerun()

    image_id, true_rles = examples[st.session_state["example"]]
    with open(os.path.join(EXAMPLES_DIR, image_id + ".jpg"), "rb") as f:
        items.append((image_id + ".jpg", f.read(), true_rles))

# ---------- run the model on every image ----------
runs = []       # (file name, true RLE masks or None, model output)
with st.spinner(f"Inspecting {len(items)} sheet{'s' if len(items) > 1 else ''}..."):
    for name, data, true_rles in items:
        try:
            runs.append((name, true_rles, inspect(data)))
        except Exception:
            st.error(f"{name} could not be read, so it was skipped.")
if not runs:
    st.stop()

# ---------- batch overview (only when several images were uploaded) ----------
chosen = 0
if len(runs) > 1:
    section(f"Batch · {len(runs)} images")
    cells = []
    for start in range(0, len(runs), 3):              # rows of three
        cells += zip(st.columns(3), range(start, min(start + 3, len(runs))))
    for column, i in cells:
        name, _, (size, gray, probs, masks, results, seconds) = runs[i]
        found = [c for c in range(4) if results[c]["present"]]
        with column.container(border=True):
            st.image(m.overlay(gray, masks), width="stretch")
            chips = "".join(chip(c) for c in found) or "<span class='chip'>clean</span>"
            st.markdown(f"<div class='meta'><b>Image {i + 1}</b> · {html.escape(name)}</div>{chips}",
                        unsafe_allow_html=True)

    # One CSV with every image and class
    rows = []
    for name, _, (size, gray, probs, masks, results, seconds) in runs:
        for row in results:
            rows.append({"image": name, "defect_type": row["defect_type"], "present": row["present"],
                         "area_pixels": row["area_pixels"], "max_probability": row["max_probability"],
                         "mask_rle": row["rle"]})
    st.download_button("Download results for all images (CSV)", pd.DataFrame(rows).to_csv(index=False),
                       "batch_results.csv", "text/csv")

    picked = st.segmented_control("Show details for", [f"Image {i + 1}" for i in range(len(runs))],
                                  default="Image 1", key=f"detail_{len(runs)}")
    if picked:
        chosen = int(picked.split()[1]) - 1

name, true_rles, (size, gray, probs, masks, results, seconds) = runs[chosen]
stem = os.path.splitext(name)[0]
result_image = m.overlay(gray, masks)
found = [c for c in range(4) if results[c]["present"]]

section("Result" if len(runs) == 1 else f"Result · Image {chosen + 1} · {html.escape(name)}")
if found:
    word = "type" if len(found) == 1 else "types"
    headline = f"{len(found)} defect {word} detected"
    accent = css_color(found[0])
    chips = "".join(chip(c) for c in found)
else:
    headline = "Surface looks clean"
    accent = "rgba(128,140,150,0.6)"
    chips = ("<span class='chip'>no defect above its threshold</span> "
             + "".join(deco.flower(color, 18, slow=(i % 2 == 1)) for i, color in enumerate(deco.PETALS)))
st.markdown(
    f"<div class='verdict' style='--accent:{accent}'>"
    f"<div><div class='big'>{headline}</div>{chips}</div>"
    f"<div class='stats'>{seconds} s on CPU<br>input {size[0]} × {size[1]} → 800 × 128<br>"
    f"3-view test-time augmentation</div></div>",
    unsafe_allow_html=True,
)

# ---------- images ----------
tab_names = ["Prediction"]
if true_rles is not None:
    tab_names.append("Prediction vs truth")
tab_names += ["Confidence heatmaps", "Original"]
with st.container(key="drawing"):                    # blueprint-style frame around the images
    tabs = dict(zip(tab_names, st.tabs(tab_names)))

with tabs["Prediction"]:
    st.image(result_image, width="stretch")
    st.caption("Filled area = predicted defect, solid line = its outline. Each class has its own yes/no "
               "output, so one spot can be marked as more than one class.")

if true_rles is not None:
    with tabs["Prediction vs truth"]:
        st.image(result_image, caption="Model prediction", width="stretch")
        true_masks = [m.rle_to_mask(rle) for rle in true_rles]
        st.image(m.overlay(gray, true_masks), caption="True mask (from train.csv)", width="stretch")

with tabs["Confidence heatmaps"]:
    st.caption("How sure the model is at each pixel, before the threshold. Brighter = more confident.")
    for row_start in [0, 2]:
        left, right = st.columns(2)
        for column, c in zip([left, right], [row_start, row_start + 1]):
            column.image(m.heatmap(gray, probs[c], m.COLORS[c]),
                         caption=f"{m.CLASSES[c]} · peak {probs[c].max():.2f}", width="stretch")

with tabs["Original"]:
    st.image(Image.fromarray((gray * 255).astype("uint8")), caption="Model input (grayscale, 128 × 800)",
             width="stretch")

# ---------- per-class cards ----------
section("Per defect type")
# One grid of 4 cards: 4 across on a wide screen, 2 x 2 or 1 column when there is less room
cards = "".join(class_card(c, results[c]) for c in range(4))
st.markdown(f"<div class='cards'>{cards}</div>", unsafe_allow_html=True)
st.caption("Tick on the bar = the class threshold. A class is marked only if confidence passes it "
           "and the marked area is at least its minimum size.")

# ---------- downloads ----------
section("Download")
rle_csv = pd.DataFrame({"defect_type": m.CLASSES, "mask_rle": [row["rle"] for row in results]}).to_csv(index=False)
col1, col2, col3 = st.columns(3)
col1.download_button("Overlay (PNG)", png_bytes(result_image), f"{stem}_overlay.png", "image/png",
                     width="stretch")
col2.download_button("Label mask (PNG, 0-4)", png_bytes(m.label_mask(masks)), f"{stem}_mask.png", "image/png",
                     width="stretch")
col3.download_button("Masks as RLE (CSV)", rle_csv, f"{stem}_masks_rle.csv", "text/csv", width="stretch")

with st.expander("Raw numbers"):
    st.dataframe(pd.DataFrame(results).drop(columns=["rle"]), hide_index=True, width="stretch")

st.markdown(deco.footer("Steel Defect Segmentation · U-Net with an EfficientNet-B3 encoder · DLGenAI course project"),
            unsafe_allow_html=True)
