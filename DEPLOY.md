# Deploying the model (bonus +5 marks)

**Where:** Streamlit Community Cloud (free), running `app.py` straight from the public GitHub repo
`YOUR_GITHUB_USERNAME/steel-defect-segmentation`. The repo holds the app, the 6 example images and the trained weights.

> Why not Hugging Face? Gradio and Docker Spaces on the free CPU now need a PRO subscription
> (error 402 when creating one). Only static Spaces are still free.

---

## Step 1 · Sign in to Streamlit Community Cloud

1. Go to <https://share.streamlit.io>.
2. Click **Continue with GitHub** and sign in with your student GitHub account.
3. When GitHub asks, click **Authorize streamlit** so Streamlit can read your repos.
4. If asked, fill in the short profile form (name, email) and continue.

## Step 2 · Create the app

1. Click **Create app** (top right).
2. Choose **Deploy a public app from GitHub**.
3. Fill in:

   | Field | Value |
   |---|---|
   | Repository | `YOUR_GITHUB_USERNAME/steel-defect-segmentation` |
   | Branch | `main` |
   | Main file path | `app.py` |
   | App URL (optional) | `steel-defect-segmentation` → becomes `steel-defect-segmentation.streamlit.app` |

4. Click **Advanced settings** → **Python version: 3.12** → **Save**.
5. Click **Deploy**.

## Step 3 · Wait for the build

A log panel opens on the right. Installing PyTorch takes about 3–6 minutes. When the logs stop and the page
shows the app, it is live. Test all 6 examples, one upload, and the download buttons.

## Step 4 · Before the TA checks it

- The app sleeps after **12 hours without visitors**. A sleeping app shows a "Yes, get this app back up!"
  button and wakes in about a minute. Open the link yourself shortly before evaluation.
- Put the link in the repo README (replace "_link added after deployment_"), your submission and the report.

## Updating the app

Any `git push` to `main` redeploys the app automatically within a minute or two.

## If something goes wrong

| What you see | Fix |
|---|---|
| "Error installing requirements" | Open **Manage app** (bottom right) → read the log, send me the last 20 lines |
| "The model could not be loaded" | Check that `weights/model_efficientnet-b3_v10.pth` is in the GitHub repo (53 MB) |
| "This app has gone over its resource limits" | **Manage app → ⋮ → Reboot app** |

## How it covers "usability and stability"

| Feature | Where |
|---|---|
| 6 built-in example images with true masks, so the app works without an upload | `app.py` |
| Any image size accepted (resized to 128 × 800); bad files get a clear message; 10 MB limit | `app.py`, `.streamlit/config.toml` |
| Model loaded once and cached, not on every click | `st.cache_resource` in `app.py` |
| Per-class table, probability maps, downloads (overlay PNG, label mask, RLE CSV) | `app.py` |
| Same TTA, thresholds and min areas as the Kaggle submission | `model.py` |
