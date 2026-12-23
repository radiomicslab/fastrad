# fastrad

[![PyPI Version](https://img.shields.io/pypi/v/fastrad.svg)](https://pypi.org/project/fastrad/)
[![GitHub Release](https://img.shields.io/github/v/release/radiomicslab/fastrad.svg)](https://github.com/radiomicslab/fastrad/releases)
[![Tests Status](https://github.com/radiomicslab/fastrad/actions/workflows/python-app.yml/badge.svg)](https://github.com/radiomicslab/fastrad/actions)
[![Documentation Status](https://readthedocs.org/projects/fastrad/badge/?version=latest)](https://fastrad.readthedocs.io/en/latest/)
[![Python Versions](https://img.shields.io/pypi/pyversions/fastrad.svg)](https://pypi.org/project/fastrad/)
[![License](https://img.shields.io/github/license/radiomicslab/fastrad.svg)](https://github.com/radiomicslab/fastrad/blob/main/LICENSE)

**GPU-accelerated radiomics feature extraction that matches PyRadiomics.**
Same features, same numbers, a fraction of the time, built on PyTorch.

[**Paper**](https://www.sciencedirect.com/science/article/abs/pii/S0169260726004670) ·
[**Interactive benchmarks**](https://radiomicslab.github.io/fastrad/explorer/) ·
[**Docs**](https://fastrad.readthedocs.io/en/latest/) ·
[**Try it in Colab**](https://colab.research.google.com/github/radiomicslab/fastrad/blob/main/examples/notebooks/01_quickstart.ipynb)

<p align="center">
  <img src="docs/img/hero_speedup.png" alt="End-to-end extraction time: PyRadiomics vs fastrad CPU vs fastrad GPU" width="860">
</p>

## Why fastrad

- **Drop-in numbers.** 107 of 107 compared features agree with PyRadiomics within 1e-4 on every validation case (typically to ~1e-9 or better), and the IBSI Phase 1 digital phantom passes.
- **Fast on any hardware.** One PyTorch backend runs on multi-core CPU or NVIDIA GPU. The CPU path alone is already **13x** faster than single-thread PyRadiomics on a real lung tumour, and over **100x** faster on small ROIs.
- **Built for cohorts.** Parallel workers sharing one GPU reach about **4.3x** the throughput of a 32-worker PyRadiomics run.
- **Full pipeline.** Shape, first order, GLCM, GLRLM, GLSZM, GLDM, NGTDM, built-in image filters (LoG, Square, Logarithm, ...), and NIfTI / NRRD / DICOM loading.

<details>
<summary><b>Where do these numbers come from?</b></summary>

One full extraction call (all 7 classes), median of 20 runs after 3 warm-ups, file I/O excluded, PyRadiomics and fastrad CPU pinned to one thread. Hardware: NVIDIA RTX 4070 (11.6 GB) and Intel i9-14900KF, PyTorch 2.11, PyRadiomics 3.1.1, fastrad 1.1.0 (commit `23eb58a6`). Case: a real lung tumour from TCIA NSCLC-Radiomics (56,637 voxels) and a synthetic 15 mm sphere (4,631 voxels).

| Case | PyRadiomics (1 thread) | fastrad CPU (1 thread) | fastrad GPU |
|---|---|---|---|
| Lung tumour, 56,637 voxels | 2.705 s | 0.210 s (**12.9x**) | 0.029 s (**92.5x**) |
| Small ROI, 4,631 voxels | 2.379 s | 0.022 s (**108.9x**) | 0.016 s (**145.3x**) |

Your speedups will vary with hardware and ROI size: explore the [interactive benchmarks](https://radiomicslab.github.io/fastrad/explorer/) or run the suite yourself (see [Reproducing the paper](#reproducing-the-paper)).
</details>

## Install

```bash
pip install fastrad                 # CPU
pip install "fastrad[cuda]"         # NVIDIA GPU extras
```

Requires Python 3.12+. Apple Silicon (MPS) lacks FP64 for some operations, so CPU or CUDA are recommended for exact parity.

## 30-second example

```python
import fastrad
from fastrad import FeatureExtractor, FeatureSettings

# Load, geometry-check, optionally resample, and crop to the ROI (NIfTI, NRRD or a DICOM folder)
img, mask = fastrad.load_and_align("image.nii.gz", "mask.nrrd", resample_spacing=(1.0, 1.0, 1.0))

settings = FeatureSettings(
    feature_classes=["firstorder", "shape", "glcm", "glrlm", "glszm", "gldm", "ngtdm"],
    bin_width=25.0,
    device="auto",              # "cuda", "cpu", or "auto"
)
features = FeatureExtractor(settings).extract(img, mask)   # dict: "glcm:contrast" -> value
```

No data at hand? **[Open the quickstart notebook in Colab](https://colab.research.google.com/github/radiomicslab/fastrad/blob/main/examples/notebooks/01_quickstart.ipynb)**: it generates a CT-like case and runs in about a minute.

## Explore

| | |
|---|---|
| **[Benchmark explorer](https://radiomicslab.github.io/fastrad/explorer/)** | Interactive charts of every result: speedups, ROI scaling, memory, cohort throughput, parity and test-retest ICC, plus a "which setup should I use?" guide. |
| **Quickstart notebook** [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/radiomicslab/fastrad/blob/main/examples/notebooks/01_quickstart.ipynb) | Image, mask, 100+ features, a results table. No downloads. |
| **CPU vs GPU notebook** [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/radiomicslab/fastrad/blob/main/examples/notebooks/02_cpu_vs_gpu.ipynb) | Time your own hardware across ROI sizes and check parity against PyRadiomics. |
| **[Feature gallery](https://fastrad.readthedocs.io/en/latest/feature_gallery.html)** | What each feature class actually looks at, with pictures. |
| **[Choosing a configuration](https://fastrad.readthedocs.io/en/latest/choose_config.html)** | CPU or GPU, single image or cohort, when to use `compile=True`. |
| **Web demo** (`demo/`) | Upload an image and mask, get a CSV. Run locally with `streamlit run demo/app.py`. |

## Results at a glance

**Speed scales with the work, not with fixed overhead.** PyRadiomics time is nearly flat (about 2.4 s) because it is dominated by per-call setup; fastrad time grows with ROI size. On very small ROIs the CPU path can beat the GPU, which pays a launch and transfer cost.

<p align="center"><img src="docs/img/roi_scaling.png" alt="Extraction time versus ROI size" width="560"></p>

**Cohorts.** Several worker processes sharing one GPU scale well at first and flatten as the device saturates.

<p align="center"><img src="docs/img/cohort_throughput.png" alt="Cohort throughput in scans per minute" width="560"></p>

**Parity.** Every compared feature lies on the identity line.

<p align="center"><img src="docs/img/parity_scatter.png" alt="fastrad vs PyRadiomics feature values" width="420"></p>

<details>
<summary><b>More: validation, stability, memory, per-class timings</b></summary>

- **IBSI Phase 1 digital phantom:** all absolute relative deviations are at the 1e-13 % level.
- **Real-data parity:** 5 of 5 additional TCIA LUNG1 cases have all 107 features within 1e-4 (worst single difference 4.8e-7).
- **Test-retest (RIDER Lung CT, 10 scan pairs):** per-feature ICC(2,1) differs from PyRadiomics by at most 3e-8. Perturbation drift (noise, translation) is the same for both tools.
- **Robustness:** PyRadiomics-compatible behaviour on edge cases (empty masks, single-voxel masks).
- **Memory:** dense tensors trade RAM for speed. Peak process memory vs ROI size is below; see the [explorer](https://radiomicslab.github.io/fastrad/explorer/) for the numbers.
- **Per-class speedups** are in the paper and explorer. Note that classes timed in separate calls each carry PyRadiomics' fixed per-call overhead, so end-to-end timing is the fair headline.

<p align="center"><img src="docs/img/memory_scaling.png" alt="Peak memory versus ROI size" width="520"></p>
</details>

## Reproducing the paper

```bash
make all                                   # download TCIA data, run every benchmark, build the report
python benchmarks/make_readme_charts.py RESULTS_DIR/outputs docs/img          # refresh README charts
python docs/explorer/build_explorer.py RESULTS_DIR                            # refresh the interactive page
```

Everything needed to reproduce the tables and figures is in the repository: the scripts in `benchmarks/`, the PyRadiomics settings in `pyradiomics_config.yaml`, and the pinned `environment.yml` / `requirements.lock`. Each results archive includes a `provenance.json` with hardware, versions, commit, and data checksums.

## Advanced: `torch.compile`

On PyTorch 2.0+, `compile=True` fuses kernels to cut Python overhead. It adds a one-time compile cost on the first image, so it suits cohorts rather than single images.

```python
FeatureSettings(feature_classes=["glcm", "glrlm"], device="cuda", compile=True, compile_mode="reduce-overhead")
```

## Data and ethics

Benchmarks use public, de-identified collections from The Cancer Imaging Archive: **NSCLC-Radiomics** (case `LUNG1-001` plus cases 002 to 006) and **RIDER Lung CT** (32 subjects; 10 test-retest scan pairs evaluated). Collections were acquired under institutional IRB approvals and de-identified in line with HIPAA. Please do not upload identifiable patient data to any shared demo.

## Citation

If you use fastrad, please cite the paper:

```bibtex
@article{sanchez2026fastrad,
  title   = {fastrad: A GPU-accelerated Python library for calculating radiomics features},
  author  = {S{\'a}nchez-Femat, Erika and Celaya-Padilla, Jos{\'e}-Mar{\'i}a and Galv{\'a}n-Tejada, Carlos-Eric},
  journal = {Computer Methods and Programs in Biomedicine},
  year    = {2026},
  doi     = {10.1016/j.cmpb.2026.109718},
  url     = {https://www.sciencedirect.com/science/article/abs/pii/S0169260726004670},
  note    = {Also available as SSRN preprint: https://doi.org/10.2139/ssrn.6436486}
}
```

GitHub's "Cite this repository" button reads `CITATION.cff`.

## Authors, license, contributing

Developed by [Erika Sánchez-Femat](https://scholar.google.com/citations?user=aBmYpHEAAAAJ&hl), [José-María Celaya-Padilla](https://scholar.google.com/citations?user=odTyJfgAAAAJ&hl) and [Carlos-Eric Galván-Tejada](https://scholar.google.com/citations?user=lNt5La4AAAAJ&hl). Licensed under [Apache 2.0](LICENSE). Contributions are welcome: see [CONTRIBUTING](https://fastrad.readthedocs.io/en/latest/contributing.html) and the [issue tracker](https://github.com/radiomicslab/fastrad/issues).

*Notice on forks and derivative works:* as required by Section 4 of the Apache License 2.0, modified versions must retain all original copyright, patent and attribution notices and state prominently that they were modified from the original fastrad project.

## Running tests

```bash
pip install ".[test]"
pytest
```

Tests assert agreement with PyRadiomics baselines and IBSI phantom compliance.
