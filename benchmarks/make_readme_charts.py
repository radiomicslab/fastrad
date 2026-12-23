"""Generate the README / docs charts straight from a fastrad results folder.

Usage:
    python benchmarks/make_readme_charts.py PATH/TO/fastrad_results_xxx/outputs docs/img

Nothing is hard-coded: re-run it after every benchmark run and the README
charts stay in sync with the data (no more stale numbers).
"""

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, GREY = "#2563eb", "#f97316", "#94a3b8"
plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 11,
    }
)


def _num(cell: str) -> float:
    """"12.3x" or "12.3 [0.1]" -> 12.3"""
    return float(cell.replace("x", "").split()[0])


def _signed_log(v):
    return np.sign(v) * np.log10(1 + np.abs(v))


def parse_per_class(report_md: str, case_keyword: str) -> pd.DataFrame:
    """Pull the per-class speedup table for one case out of runtime_report.md."""
    block = re.split(r"\n#### ", report_md)
    block = next(b for b in block if b.startswith(case_keyword) and "per class" in b)
    rows = []
    for line in block.splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) == 6 and cells[0] not in ("Feature Class", "---"):
            if cells[0].startswith("---"):
                continue
            rows.append((cells[0], _num(cells[3]), _num(cells[5])))
    return pd.DataFrame(rows, columns=["cls", "cpu", "gpu"])


def per_class(md: str, out: Path):
    df = parse_per_class(md, "Clinical case")
    df = df.iloc[::-1]
    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.barh(y + 0.19, df.cpu, 0.38, color=BLUE, label="fastrad CPU (1 thread)")
    ax.barh(y - 0.19, df.gpu, 0.38, color=ORANGE, label="fastrad GPU (CUDA)")
    ax.axvline(1, color="k", lw=1)
    ax.set_xscale("log")
    ax.set_yticks(y, df.cls)
    for i, (c, g) in enumerate(zip(df.cpu, df.gpu)):
        ax.text(c * 1.08, i + 0.19, f"{c:.0f}x", va="center", fontsize=9)
        ax.text(g * 1.08, i - 0.19, f"{g:.0f}x", va="center", fontsize=9)
    ax.set_xlabel("Speedup vs PyRadiomics, 1 thread (log scale, higher is better)")
    ax.set_title("Per-class speedup, real lung tumour (56,637 voxels)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)
    fig.text(0.01, 0.01, "Each class is timed in its own call, so fixed per-call PyRadiomics overhead inflates these ratios. Use the end-to-end chart for headline claims.", fontsize=7, color="#64748b")
    ax.set_xlim(1, df.gpu.max() * 2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out / "per_class_speedup.png", dpi=160)


def parse_end_to_end(report_md: str, case_keyword: str) -> pd.DataFrame:
    block = re.split(r"\n#### ", report_md)
    block = next(b for b in block if b.startswith(case_keyword) and "end-to-end" in b)
    rows = []
    for line in block.splitlines():
        c = [x.strip() for x in line.strip("|").split("|")]
        if len(c) == 4 and c[0] not in ("Configuration",) and not c[0].startswith("---"):
            rows.append((c[0], float(c[1].split()[0]), float(c[3].replace("x", ""))))
    return pd.DataFrame(rows, columns=["config", "seconds", "speedup"])


def hero(md: str, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), sharey=False)
    for ax, key, title in [
        (axes[0], "Synthetic", "Small ROI (4,631 voxels)"),
        (axes[1], "Clinical", "Real lung tumour (56,637 voxels)"),
    ]:
        df = parse_end_to_end(md, key)
        cols = [GREY, BLUE, ORANGE]
        ax.bar(range(3), df.seconds, color=cols)
        ax.set_yscale("log")
        for i, (s_, sp) in enumerate(zip(df.seconds, df.speedup)):
            lab = f"{s_:.3f} s" if i == 0 else f"{s_:.3f} s\n{sp:.0f}x faster"
            ax.text(i, s_ * 1.15, lab, ha="center", fontsize=9)
        ax.set_xticks(range(3), ["PyRadiomics\n1 thread", "fastrad CPU\n1 thread", "fastrad\nGPU"])
        ax.set_ylim(df.seconds.min() / 2, df.seconds.max() * 6)
        ax.set_title(title, fontsize=11)
    axes[0].set_ylabel("Full extraction, one call (s, log scale)")
    fig.suptitle("End-to-end speedup, all feature classes", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "hero_speedup.png", dpi=160)


def roi_scaling(d: Path, out: Path):
    t = pd.read_csv(d / "runtime_table.csv")
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for col, lab, c in [
        ("pyradiomics_median", "PyRadiomics (1 thread)", GREY),
        ("fastrad_cpu_median", "fastrad CPU (1 thread)", BLUE),
        ("fastrad_gpu_median", "fastrad GPU", ORANGE),
    ]:
        ax.plot(t.voxel_count, t[col], "o-", label=lab, color=c, lw=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("ROI size (voxels)")
    ax.set_ylabel("Full extraction time (s)")
    ax.set_title("Time vs ROI size")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "roi_scaling.png", dpi=160)


def cohort(d: Path, out: Path):
    t = pd.read_csv(d / "cohort_throughput.csv")
    t["label"] = t.config.str.replace("_", " ") + " x" + t.workers.astype(str)
    cols = [GREY if c == "pyradiomics" else ORANGE if "gpu" in c else BLUE for c in t.config]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.bar(t.label, t.median_scans_per_min, color=cols)
    for i, v in enumerate(t.median_scans_per_min):
        ax.text(i, v + 20, f"{v:.0f}", ha="center", fontsize=9)
    ax.set_ylabel("Scans per minute")
    ax.set_title("Cohort throughput (higher is better)")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    fig.tight_layout()
    fig.savefig(out / "cohort_throughput.png", dpi=160)


def parity(d: Path, out: Path):
    t = pd.read_csv(d / "parity_table.csv")
    classes = sorted(t.feature_class.unique())
    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(5.6, 5.4))
    for i, c in enumerate(classes):
        s = t[t.feature_class == c]
        ax.scatter(_signed_log(s.pyradiomics_val), _signed_log(s.fastrad_val), s=22, color=cmap(i), label=c, alpha=0.85)
    lim = ax.get_xlim()
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xlabel("PyRadiomics value (signed log10)")
    ax.set_ylabel("fastrad value (signed log10)")
    ax.set_title(f"Feature parity: {len(t)} features on y = x")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "parity_scatter.png", dpi=160)


def memory(d: Path, out: Path):
    t = pd.read_csv(d / "memory_scaling.csv")
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(t.voxel_count, t.pyradiomics_ram_mb, "o-", color=GREY, lw=2, label="PyRadiomics")
    ax.plot(t.voxel_count, t.fastrad_cpu_ram_mb, "o-", color=BLUE, lw=2, label="fastrad CPU")
    ax.set_xscale("log")
    ax.set_ylim(0, t.pyradiomics_ram_mb.max() * 1.25)
    ax.set_xlabel("ROI size (voxels)")
    ax.set_ylabel("Peak process RAM (MB)")
    ax.set_title("Peak memory vs ROI size")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "memory_scaling.png", dpi=160)


if __name__ == "__main__":
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    md = (src / "runtime_report.md").read_text()
    hero(md, dst)
    per_class(md, dst)
    roi_scaling(src, dst)
    cohort(src, dst)
    parity(src, dst)
    memory(src, dst)
    print("wrote", sorted(p.name for p in dst.glob("*.png")))
