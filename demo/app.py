"""fastrad web demo (Streamlit).

Run locally:   pip install -r requirements.txt && streamlit run app.py
Hosted:        deploy this folder as a Hugging Face Space (SDK: streamlit).
"""

import tempfile
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from synthetic import make_case, to_fastrad

import fastrad
from fastrad import FeatureExtractor, FeatureSettings

warnings.filterwarnings("ignore")
ALL_CLASSES = ["firstorder", "shape", "glcm", "glrlm", "glszm", "gldm", "ngtdm"]

st.set_page_config(page_title="fastrad demo", page_icon="⚡", layout="wide")
st.title("⚡ fastrad: radiomics in your browser")
st.caption("GPU-accelerated, PyRadiomics-compatible feature extraction. [Paper](https://www.sciencedirect.com/science/article/abs/pii/S0169260726004670) · [GitHub](https://github.com/radiomicslab/fastrad) · [Docs](https://fastrad.readthedocs.io/en/latest/)")
st.warning(
    "**Do not upload identifiable patient data to a shared or public instance.** "
    "Use de-identified public data (e.g. TCIA) or run this app locally: `streamlit run app.py`."
)

with st.sidebar:
    st.header("Settings")
    has_cuda = torch.cuda.is_available()
    device = st.selectbox("Device", ["auto", "cpu"] + (["cuda"] if has_cuda else []))
    st.caption("CUDA detected" if has_cuda else "No GPU on this host: running on CPU")
    classes = st.multiselect("Feature classes", ALL_CLASSES, default=ALL_CLASSES)
    bin_width = st.number_input("Bin width", 1.0, 500.0, 25.0, step=1.0)
    iso = st.checkbox("Resample to 1 mm isotropic", value=False)

src = st.radio("Data", ["Built-in synthetic CT case", "Upload image + mask"], horizontal=True)
img = mask = None


def _save(upload) -> str:
    name = upload.name
    suffix = ".nii.gz" if name.endswith(".nii.gz") else Path(name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
        f.write(upload.getvalue())
    return f.name


if src.startswith("Built-in"):
    size = st.select_slider("ROI size", ["small", "medium", "large"], value="medium")
    box = {"small": (6, 12, 12), "medium": (12, 24, 24), "large": (24, 64, 64)}[size]
    a, m, sp = make_case(roi_box=box, seed=1)
    img, mask = to_fastrad(a, m, sp)
    vol, msk = a, m
else:
    c1, c2 = st.columns(2)
    up_i = c1.file_uploader("Image (.nii, .nii.gz, .nrrd, .mha)", type=["nii", "gz", "nrrd", "mha"])
    up_m = c2.file_uploader("Mask (same formats)", type=["nii", "gz", "nrrd", "mha"])
    if up_i and up_m:
        try:
            img, mask = fastrad.load_and_align(
                _save(up_i), _save(up_m), resample_spacing=(1.0, 1.0, 1.0) if iso else None, crop=True
            )
            vol, msk = img.tensor.numpy(), mask.tensor.numpy() > 0
        except Exception as e:  # surface file problems to the user, not a stack trace
            st.error(f"Could not load the files: {e}")
            img = mask = None

if img is not None and mask is not None:
    nz = int(np.argmax(msk.sum((1, 2))))
    z = st.slider("Slice", 0, vol.shape[0] - 1, nz)
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ys, xs = np.where(msk.any(0))
    pad = 24
    sl = (slice(max(ys.min() - pad, 0), ys.max() + pad), slice(max(xs.min() - pad, 0), xs.max() + pad))
    ax.imshow(vol[z][sl], cmap="gray")
    if msk[z].any():
        ax.contour(msk[z][sl], levels=[0.5], colors="orange")
    ax.axis("off")
    left, right = st.columns([1, 2])
    left.pyplot(fig)
    left.caption(f"ROI: {int(msk.sum()):,} voxels")

    if right.button("Extract features", type="primary", disabled=not classes):
        ex = FeatureExtractor(FeatureSettings(feature_classes=classes, bin_width=bin_width, device=device))
        ex.extract(img, mask)  # warm-up so the timing below is not dominated by first-call setup
        if ex.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        feats = ex.extract(img, mask)
        if ex.device == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        df = pd.DataFrame({"feature": list(feats), "value": [float(v) for v in feats.values()]})
        right.success(f"{len(df)} features in {dt*1000:.0f} ms on `{ex.device}` (after warm-up)")
        right.dataframe(df, height=360)
        right.download_button("Download CSV", df.to_csv(index=False), "fastrad_features.csv", "text/csv")
