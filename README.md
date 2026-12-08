# Steel Surface Defect Segmentation

Pick an example or upload a photo of a steel sheet, and the model marks the pixels of each of 4 defect types
(`defect_a` … `defect_d`).

**Live app:** _link added after deployment_

**Model:** U-Net with an ImageNet-pretrained EfficientNet-B3 encoder (13.2 M weights), trained in PyTorch
on 128 × 800 grayscale images. Validation score 0.766 on the competition metric, Kaggle public score 0.666.

**Prediction:** average of the image and its two flips, then a per-class threshold and minimum area
tuned on validation.

| Class | Threshold | Min area (px) |
|---|---|---|
| defect_a | 0.6 | 100 |
| defect_b | 0.6 | 300 |
| defect_c | 0.3 | 100 |
| defect_d | 0.4 | 300 |

## Files

| File | What it does |
|---|---|
| `app.py` | Streamlit web app (the page you see) |
| `model.py` | Loads the model and runs prediction |
| `weights/` | Trained weights from Kaggle (`model_efficientnet-b3_v10.pth`, 53 MB) |
| `examples/` | 6 sample images with their true masks |
| `requirements.txt` | Libraries (CPU-only PyTorch) |
| `.streamlit/config.toml` | 10 MB upload limit and colours |

## Run it on your computer

```bash
pip install -r requirements.txt
streamlit run app.py
```
