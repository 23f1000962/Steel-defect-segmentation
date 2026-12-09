# Model code for the Streamlit app (app.py).
# Same model, TTA and post-processing as train_simple_v10.py.

import os
import time

import numpy as np
import torch
import segmentation_models_pytorch as smp
from PIL import Image

CLASSES = ["defect_a", "defect_b", "defect_c", "defect_d"]
HEIGHT, WIDTH = 128, 800

# Tuned on validation in the v10 EfficientNet-B3 run (report_figures/wandb_v10.json)
THRESHOLDS = [0.6, 0.6, 0.3, 0.4]
MIN_AREAS = [100, 300, 100, 300]

# One colour per class (RGB) for the overlay: coral, amber, mint, violet (bright enough for a dark page)
COLORS = [(255, 92, 108), (255, 196, 61), (45, 212, 163), (167, 139, 250)]

# The trained weights, saved at the end of train_simple_v10 on Kaggle
WEIGHTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights", "model_efficientnet-b3_v10.pth")

torch.set_num_threads(max(1, os.cpu_count() or 1))


def load_model():
    if not os.path.exists(WEIGHTS_PATH):
        # Shown in the app if the weights file was not uploaded with the code
        raise FileNotFoundError("weights/model_efficientnet-b3_v10.pth is missing")
    # encoder_weights=None: no ImageNet download, all weights come from our own file
    model = smp.Unet(encoder_name="efficientnet-b3", encoder_weights=None, in_channels=1, classes=4,
                     aux_params={"classes": 4})
    state = torch.load(WEIGHTS_PATH, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model


def prepare_image(image):
    # Any picture -> grayscale 128 x 800, the size the model was trained on
    image = image.convert("L")
    if image.size != (WIDTH, HEIGHT):
        image = image.resize((WIDTH, HEIGHT), Image.BILINEAR)
    return np.array(image, dtype=np.float32) / 255.0


@torch.no_grad()
def predict_probs(model, gray):
    # Average of the image and its two flips (test-time augmentation)
    x = torch.tensor(gray[None, None])
    probs = torch.sigmoid(model(x)[0])
    probs += torch.sigmoid(model(x.flip(-1))[0]).flip(-1)
    probs += torch.sigmoid(model(x.flip(-2))[0]).flip(-2)
    return (probs / 3)[0].numpy()                     # (4, 128, 800)


def clean_mask(prob, threshold, min_area):
    mask = prob > threshold
    if mask.sum() < min_area:
        mask[:] = False
    return mask


def mask_to_rle(mask):
    # Competition format: 1-indexed "start length" pairs, counted down each column first
    pixels = np.concatenate([[0], mask.flatten(order="F").astype(np.uint8), [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[0::2]
    return " ".join(str(x) for x in runs)


def rle_to_mask(rle):
    mask = np.zeros(HEIGHT * WIDTH, dtype=np.uint8)
    if isinstance(rle, str) and rle.strip():
        numbers = [int(x) for x in rle.split()]
        for start, length in zip(numbers[0::2], numbers[1::2]):
            mask[start - 1 : start - 1 + length] = 1
    return mask.reshape((HEIGHT, WIDTH), order="F").astype(bool)


def segment(model, image):
    # Full pipeline for one PIL image.
    # Returns the grayscale image, the 4 probability maps, the 4 masks, one result row per class, and the time.
    start = time.time()
    gray = prepare_image(image)
    probs = predict_probs(model, gray)

    masks = []
    results = []
    for c, name in enumerate(CLASSES):
        mask = clean_mask(probs[c], THRESHOLDS[c], MIN_AREAS[c])
        masks.append(mask)
        results.append({
            "defect_type": name,
            "present": bool(mask.any()),
            "area_pixels": int(mask.sum()),
            "area_percent": round(100 * float(mask.mean()), 3),
            "max_probability": round(float(probs[c].max()), 3),
            "threshold": THRESHOLDS[c],
            "min_area": MIN_AREAS[c],
            "rle": mask_to_rle(mask),
        })
    seconds = round(time.time() - start, 2)
    return gray, probs, masks, results, seconds


def edges(mask):
    # The border pixels of a mask: inside the mask, but next to a pixel outside it
    inner = mask.copy()
    inner[1:, :] &= mask[:-1, :]
    inner[:-1, :] &= mask[1:, :]
    inner[:, 1:] &= mask[:, :-1]
    inner[:, :-1] &= mask[:, 1:]
    return mask & ~inner


def overlay(gray, masks, alpha=0.35):
    # Light colour fill plus a solid outline for each class, on top of the grayscale image
    rgb = np.stack([gray * 255] * 3, axis=-1)
    for c in range(len(masks)):
        color = np.array(COLORS[c], dtype=np.float32)
        rgb[masks[c]] = (1 - alpha) * rgb[masks[c]] + alpha * color
        rgb[edges(masks[c])] = color
    return Image.fromarray(rgb.astype(np.uint8))


def heatmap(gray, prob, color):
    # Darkened image, with the class colour getting brighter where the model is more sure
    base = np.stack([gray * 255 * 0.35] * 3, axis=-1)
    p = prob[..., None]
    rgb = (1 - p) * base + p * np.array(color, dtype=np.float32)
    return Image.fromarray(rgb.astype(np.uint8))


def label_mask(masks):
    # One grayscale PNG: 0 = background, 1..4 = defect class (masks never overlap in this data)
    out = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    for c in range(len(masks)):
        out[masks[c]] = c + 1
    return Image.fromarray(out)
