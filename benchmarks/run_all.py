"""
Run every fastrad benchmark and package the results into ONE zip to share.

Each benchmark runs in its own Python process (so thread settings and GPU state
cannot leak between them). For every run the zip contains:

  provenance.json      commit, dirty flag, versions, GPU/driver, CPU, RAM, data checks
  summary.csv          one row per benchmark: status, duration, log file
  key_results.csv      headline numbers parsed from the logs (latency, parity, ...)
  logs/<name>.log      full stdout + stderr of each benchmark
  outputs/...          every file the benchmarks wrote to benchmarks/outputs/

Usage (from the repository root):
  uv run python benchmarks/run_all.py                 # everything
  uv run python benchmarks/run_all.py --quick         # fewer repetitions (smoke test)
  uv run python benchmarks/run_all.py --only latency,parity
  uv run python benchmarks/run_all.py --skip cohort,icc

The zip is written to benchmarks/results/ and its path is printed at the end.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "benchmarks"
OUTPUTS = BENCH / "outputs"
TCIA = ROOT / "tests" / "fixtures" / "tcia"
LUNG1_IMG = TCIA / "lung1_image.nrrd"
LUNG1_MASK = TCIA / "lung1_label.nrrd"
EXPECTED_LUNG1_VOXELS = 56637


def benchmarks(quick: bool, has_cuda: bool) -> list[dict]:
    """Ordered list: correctness first, then timing. `timeout` in seconds."""
    reps = ["--reps", "5"] if quick else []
    img, msk = str(LUNG1_IMG), str(LUNG1_MASK)
    items = [
        {"name": "ibsi", "args": ["run_ibsi_compliance.py"], "timeout": 1800},
        {"name": "parity", "args": ["run_numerical_parity.py"], "timeout": 1800},
        {"name": "multicase", "args": ["run_multicase_validation.py"], "timeout": 3600},
        {"name": "robustness", "args": ["run_robustness.py"], "timeout": 1800},
        {"name": "latency", "args": ["run_single_call_latency.py", img, msk, *reps], "timeout": 3600},
        {"name": "profile_cpu", "args": ["profile_extraction.py", img, msk, "--device", "cpu", *reps], "timeout": 1800},
    ]
    if has_cuda:
        items.append({"name": "profile_gpu",
                      "args": ["profile_extraction.py", img, msk, "--device", "cuda", *reps], "timeout": 1800})
    items += [
        {"name": "runtime",
         "args": ["run_runtime_performance.py"] + (["--reps", "5", "--scaling-reps", "3"] if quick else []),
         "timeout": 3 * 3600},
        {"name": "memory", "args": ["run_memory_efficiency.py"], "timeout": 3600},
        {"name": "cohort",
         "args": ["run_cohort_throughput.py", "--replicate", "3" if quick else "15",
                  "--fastrad-cpu-workers", "16,32", "--repeats", "1" if quick else "3"],
         "timeout": 3 * 3600},
        {"name": "icc", "args": ["run_reproducibility_stability.py"], "timeout": 3 * 3600},
    ]
    return items


# --------------------------------------------------------------------------
# provenance
# --------------------------------------------------------------------------

def _cmd(args: list[str]) -> str:
    try:
        return subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        return ""


def _sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _version(mod: str) -> str | None:
    try:
        m = __import__(mod)
        return str(getattr(m, "__version__", "unknown"))
    except Exception:
        return None


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor()


def _ram_gb() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal"):
                return round(int(line.split()[1]) / 1024 ** 2, 1)
    except Exception:
        pass
    return None


def _data_checks() -> dict:
    out: dict = {"lung1_image_sha256": _sha256(LUNG1_IMG), "lung1_label_sha256": _sha256(LUNG1_MASK)}
    if LUNG1_MASK.exists():
        import numpy as np
        import SimpleITK as sitk
        m = sitk.ReadImage(str(LUNG1_MASK))
        a = sitk.GetArrayFromImage(m)
        out.update({
            "lung1_mask_shape_zyx": list(a.shape),
            "lung1_spacing_xyz": list(m.GetSpacing()),
            "lung1_mask_voxels": int((a > 0).sum()),
            "lung1_mask_labels": [int(v) for v in np.unique(a)],
        })
        out["lung1_is_verified_case"] = out["lung1_mask_voxels"] == EXPECTED_LUNG1_VOXELS
    multicase = TCIA / "multicase"
    out["multicase_cases"] = sorted(p.name for p in multicase.iterdir()) if multicase.exists() else []
    out["ibsi_fixture_present"] = (ROOT / "tests" / "fixtures" / "ibsi").exists()
    rider = TCIA / "rider"
    out["rider_pairs"] = len([p for p in rider.iterdir() if p.is_dir()]) if rider.exists() else 0
    return out


def provenance() -> dict:
    import torch
    info: dict = {
        "timestamp": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "git_commit": _cmd(["git", "rev-parse", "HEAD"]),
        "git_branch": _cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "git_tag": _cmd(["git", "describe", "--tags", "--exact-match"]) or None,
        "git_dirty": bool(_cmd(["git", "status", "--porcelain", "--untracked-files=no"])),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_model": _cpu_model(),
        "cpu_logical_cores": os.cpu_count(),
        "ram_gb": _ram_gb(),
        "versions": {m: _version(m) for m in
                     ["fastrad", "torch", "radiomics", "SimpleITK", "numpy", "scipy", "cupy", "pydicom"]},
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1024 ** 3, 1)
        info["nvidia_driver"] = _cmd(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    try:
        info["pyradiomics_config_sha256"] = _sha256(ROOT / "pyradiomics_config.yaml")
        info["data"] = _data_checks()
    except Exception as e:  # never let provenance stop the run
        info["data_error"] = repr(e)
    return info


# --------------------------------------------------------------------------
# key-result parsing (best effort; full logs are always included)
# --------------------------------------------------------------------------

def parse_key_results(name: str, log: str) -> list[dict]:
    rows: list[dict] = []
    if name == "latency":
        for m in re.finditer(r"^(PyRadiomics, 1 thread|fastrad CPU, 1 thread|fastrad GPU)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s+([\d.]+)x",
                             log, re.M):
            rows.append({"benchmark": name, "item": m.group(1), "metric": "median_s", "value": m.group(2)})
            rows.append({"benchmark": name, "item": m.group(1), "metric": "iqr_s", "value": m.group(3)})
            rows.append({"benchmark": name, "item": m.group(1), "metric": "speedup_vs_pyradiomics", "value": m.group(5)})
    elif name.startswith("profile"):
        for m in re.finditer(r"^\s*(FULL extract\(\) call|crop on host|host->device transfer|grey-level binning \(x1\)|"
                             r"shape|firstorder|glcm|glrlm|glszm|gldm|ngtdm)\s+([\d.]+)\s*$", log, re.M):
            rows.append({"benchmark": name, "item": m.group(1).strip(), "metric": "median_ms", "value": m.group(2)})
        m = re.search(r"GLSZM labeller: (\w+)", log)
        if m:
            rows.append({"benchmark": name, "item": "glszm", "metric": "labeller", "value": m.group(1)})
    elif name == "parity":
        for m in re.finditer(r"^\|\s*(\w+)\s*\|\s*(\d+)\s*\|.*\|\s*([\de.+-]+)\s*\|\s*(\d+/\d+)\s*\|\s*\d+\s*\|\s*$", log, re.M):
            rows.append({"benchmark": name, "item": m.group(1), "metric": "max_abs_diff", "value": m.group(3)})
            rows.append({"benchmark": name, "item": m.group(1), "metric": "within_1e-4", "value": m.group(4)})
    elif name == "multicase":
        m = re.search(r"All features within 1e-4 tolerance on (\d+/\d+) cases", log)
        if m:
            rows.append({"benchmark": name, "item": "all", "metric": "cases_fully_within_1e-4", "value": m.group(1)})
    elif name == "cohort":
        for m in re.finditer(r"- (\w+) \((\d+) workers\): ([\d.]+) scans/min \(([\d.]+)x", log):
            item = f"{m.group(1)} x{m.group(2)}"
            rows.append({"benchmark": name, "item": item, "metric": "scans_per_min", "value": m.group(3)})
            rows.append({"benchmark": name, "item": item, "metric": "ratio_vs_pyradiomics", "value": m.group(4)})
    return rows


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="fewer repetitions; for a smoke test, not for the paper")
    ap.add_argument("--only", default="", help="comma-separated benchmark names to run")
    ap.add_argument("--skip", default="", help="comma-separated benchmark names to skip")
    a = ap.parse_args()

    import torch
    prov = provenance()
    items = benchmarks(a.quick, torch.cuda.is_available())
    only = {s.strip() for s in a.only.split(",") if s.strip()}
    skip = {s.strip() for s in a.skip.split(",") if s.strip()}
    items = [b for b in items if (not only or b["name"] in only) and b["name"] not in skip]

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"fastrad_results_{stamp}_{(prov.get('git_commit') or 'nogit')[:8]}{'_quick' if a.quick else ''}"
    run_dir = BENCH / "results" / run_id
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    OUTPUTS.mkdir(parents=True, exist_ok=True)

    print(f"fastrad benchmark run {run_id}")
    print(f"commit {prov.get('git_commit', '')[:12]} tag={prov.get('git_tag')} dirty={prov.get('git_dirty')}")
    if prov.get("git_dirty"):
        print("WARNING: uncommitted changes; results will not match any commit exactly.")
    data = prov.get("data", {})
    if data and not data.get("lung1_is_verified_case", False):
        print(f"WARNING: LUNG1-001 mask has {data.get('lung1_mask_voxels')} voxels, "
              f"expected {EXPECTED_LUNG1_VOXELS}. Check the data before using these results.")
    if a.quick:
        print("NOTE: --quick uses fewer repetitions. Do not use these numbers in the paper.")
    print(f"benchmarks: {', '.join(b['name'] for b in items)}\n")

    summary, key_rows = [], []
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONWARNINGS="ignore")
    for b in items:
        log_path = run_dir / "logs" / f"{b['name']}.log"
        before = {p: p.stat().st_mtime for p in OUTPUTS.rglob("*") if p.is_file()}
        print(f"[{time.strftime('%H:%M:%S')}] {b['name']:12s} ...", end=" ", flush=True)
        t0 = time.perf_counter()
        try:
            r = subprocess.run([sys.executable, str(BENCH / b["args"][0]), *b["args"][1:]], cwd=ROOT, env=env,
                               capture_output=True, text=True, timeout=b["timeout"])
            out, rc = r.stdout + ("\n--- stderr ---\n" + r.stderr if r.stderr.strip() else ""), r.returncode
            status = "ok" if rc == 0 and "Error:" not in r.stdout[:500] else "failed"
        except subprocess.TimeoutExpired as e:
            out = (e.stdout or "") if isinstance(e.stdout, str) else ""
            rc, status = None, "timeout"
        secs = time.perf_counter() - t0
        log_path.write_text(f"$ python benchmarks/{' '.join(b['args'])}\n\n{out}", encoding="utf-8")
        produced = [p for p in OUTPUTS.rglob("*") if p.is_file() and before.get(p) != p.stat().st_mtime]
        for p in produced:
            dest = run_dir / "outputs" / p.relative_to(OUTPUTS)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)
        key_rows += parse_key_results(b["name"], out)
        summary.append({"benchmark": b["name"], "status": status, "return_code": rc,
                        "seconds": round(secs, 1), "log": f"logs/{b['name']}.log",
                        "outputs": ";".join(str(p.relative_to(OUTPUTS)) for p in produced),
                        "command": "python benchmarks/" + " ".join(b["args"])})
        print(f"{status} ({secs:.0f} s)")

    (run_dir / "provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    with open(run_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()) if summary else ["benchmark"])
        w.writeheader()
        w.writerows(summary)
    with open(run_dir / "key_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["benchmark", "item", "metric", "value"])
        w.writeheader()
        w.writerows(key_rows)

    zip_path = run_dir.with_suffix(".zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in run_dir.rglob("*"):
            if p.is_file():
                z.write(p, Path(run_id) / p.relative_to(run_dir))

    failed = [s["benchmark"] for s in summary if s["status"] != "ok"]
    print(f"\nDone. {len(summary) - len(failed)}/{len(summary)} benchmarks ok"
          + (f"; check logs for: {', '.join(failed)}" if failed else ""))
    print(f"Share this file: {zip_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
