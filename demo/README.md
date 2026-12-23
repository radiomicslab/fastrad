---
title: fastrad demo
emoji: ⚡
colorFrom: blue
colorTo: orange
sdk: streamlit
python_version: "3.12"
app_file: app.py
pinned: false
license: apache-2.0
---

# fastrad demo

Interactive radiomics feature extraction with [fastrad](https://github.com/radiomicslab/fastrad).

**Run locally**

```bash
pip install -r requirements.txt
streamlit run app.py
```

**Host on Hugging Face Spaces (free, CPU)**: create a new Space with the *Streamlit* SDK and upload the contents of this folder. For a GPU-backed demo, choose a GPU hardware tier in the Space settings (paid).

> The hosted demo runs on shared hardware. Never upload identifiable patient data.
