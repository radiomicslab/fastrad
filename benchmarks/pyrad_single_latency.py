"""Times ONE full PyRadiomics execute() (all classes in a single call) vs fastrad,
single-threaded, on the same image/mask. Compare with Table 4's per-class sums.

usage: OMP_NUM_THREADS=1 uv run python benchmarks/pyrad_single_latency.py IMAGE.nrrd MASK.nrrd [pyradiomics_config.yaml]
"""
import os, sys, time, statistics
os.environ.setdefault("OMP_NUM_THREADS", "1")
img, msk = sys.argv[1], sys.argv[2]
cfg = sys.argv[3] if len(sys.argv) > 3 else "pyradiomics_config.yaml"

from radiomics import featureextractor, setVerbosity
setVerbosity(40)
ex = featureextractor.RadiomicsFeatureExtractor(cfg)
ex.execute(img, msk)                      # warm-up
t = []
for _ in range(5):
    t0 = time.perf_counter(); ex.execute(img, msk); t.append(time.perf_counter() - t0)
print(f"PyRadiomics full execute(), 1 thread: median {statistics.median(t):.3f} s  "
      f"(runs: {', '.join(f'{x:.2f}' for x in t)})")
