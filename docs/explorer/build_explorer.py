"""Build docs/explorer/index.html from a fastrad results folder.

Usage:
    python docs/explorer/build_explorer.py PATH/TO/fastrad_results_xxx
Embeds the CSV data in one self-contained HTML page (Plotly loaded from cdnjs).
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))
from make_readme_charts import parse_end_to_end, parse_per_class


def r(v, n=6):
    return float(f"{float(v):.{n}g}")


def build(res: Path) -> str:
    d = res / "outputs"
    md = (d / "runtime_report.md").read_text()
    prov = json.loads((res / "provenance.json").read_text())
    roi = pd.read_csv(d / "runtime_table.csv")
    mem = pd.read_csv(d / "memory_scaling.csv")
    coh = pd.read_csv(d / "cohort_throughput.csv")
    par = pd.read_csv(d / "parity_table.csv")
    icc = pd.read_csv(d / "rider_icc_per_feature.csv")

    e2e = {k: parse_end_to_end(md, k).values.tolist() for k in ("Synthetic", "Clinical")}
    cls = {k: parse_per_class(md, k).values.tolist() for k in ("Synthetic", "Clinical")}
    small = roi[roi.voxel_count < 3000]
    tiny = "; ".join(
        f"{int(x.voxel_count):,} voxels: CPU {float(x.fastrad_cpu_median) * 1000:.1f} ms vs GPU {float(x.fastrad_gpu_median) * 1000:.1f} ms"
        for x in small.itertuples()
    )
    data = {
        "e2e": e2e,
        "cls": cls,
        "roi": [[int(x.radius_mm), int(x.voxel_count), r(x.pyradiomics_median), r(x.fastrad_cpu_median), r(x.fastrad_gpu_median)] for x in roi.itertuples()],
        "mem": [[int(x.radius_mm), int(x.voxel_count), r(x.pyradiomics_ram_mb), r(x.fastrad_cpu_ram_mb)] for x in mem.itertuples()],
        "cohort": [[x.config, int(x.workers), r(x.median_scans_per_min), r(x.ratio_vs_pyradiomics)] for x in coh.itertuples()],
        "parity": [[x.feature_class, x.fastrad_key, r(x.pyradiomics_val), r(x.fastrad_val)] for x in par.itertuples()],
        "icc": [[x.feature_class, x.feature_key, r(x.pyradiomics_icc), r(x.fastrad_icc)] for x in icc.itertuples()],
        "tiny": tiny,
        "stats": {
            "parity": f"{len(par)} features on a clinical case. Max absolute difference {par.abs_diff.max():.2e}; max relative difference {par.rel_diff.max():.2e}. Points sit on the dashed y = x line.",
            "icc": f"ICC(2,1) per feature, RIDER test-retest pairs. Max |ICC difference| = {np.abs(icc.icc_diff).max():.1e}. Near-identical reproducibility.",
        },
        "prov": f"Hardware: {prov.get('gpu')} · {prov.get('cpu_model')} · torch {prov['versions']['torch']} · fastrad {prov['versions']['fastrad']} · commit {prov['git_commit'][:8]}",
    }
    tpl = (Path(__file__).parent / "template.html").read_text()
    return tpl.replace("__DATA__", json.dumps(data, separators=(",", ":")))


if __name__ == "__main__":
    out = Path(__file__).parent / "index.html"
    out.write_text(build(Path(sys.argv[1])))
    print("wrote", out, f"{out.stat().st_size/1024:.0f} KB")
