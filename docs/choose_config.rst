Choosing a configuration
========================

The right ``device`` and settings depend on your hardware, how large your ROIs are,
and whether you process one image or a cohort. The numbers below come from the
benchmark suite (RTX 4070, i9-14900KF); your crossover points will shift with your
hardware. For an interactive version, use the **Which setup?** tab of the
:doc:`explorer <explorer>`.

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - Your situation
     - Use
     - What to expect
   * - NVIDIA GPU, one image, medium or large ROI
     - ``device="cuda"``
     - About 92x faster than single-thread PyRadiomics on a 56k-voxel tumour
       (about 30 ms per call).
   * - NVIDIA GPU, tiny ROIs (below roughly 3,000 voxels)
     - ``device="cpu"``
     - CPU is as fast or faster: GPU launch and transfer costs dominate. At 83
       voxels the benchmark measured 6 ms on CPU vs 12 ms on GPU.
   * - No GPU, one image
     - ``device="cpu"``
     - About 13x on a 56k-voxel tumour, and over 100x on small ROIs.
   * - Cohort, NVIDIA GPU
     - several worker processes sharing the GPU, optionally ``compile=True``
     - 1 worker 524 scans/min; 4 workers 1,513; 10 workers 2,033, versus 466 for a
       32-worker PyRadiomics run. Returns diminish as workers share one device.
   * - Cohort, CPU only
     - about 16 worker processes
     - 961 scans/min (2.06x a 32-worker PyRadiomics run). Using 32 workers was
       slower (863).
   * - Apple Silicon
     - ``device="cpu"``
     - MPS lacks FP64 for some operations, and exact parity needs double precision.

Recipes
-------

Single image on GPU::

    from fastrad import FeatureExtractor, FeatureSettings
    settings = FeatureSettings(device="cuda", bin_width=25.0)
    features = FeatureExtractor(settings).extract(img, mask)

Cohort on GPU with ``torch.compile``::

    settings = FeatureSettings(device="cuda", compile=True, compile_mode="reduce-overhead")
    extractor = FeatureExtractor(settings)      # reuse across the whole cohort
    rows = [extractor.extract(img, mask) for img, mask in cohort]

``compile=True`` adds a one-time compile cost on the first image, so it only pays
off when you process many images with one extractor.

Not sure? ``device="auto"`` picks CUDA when available.
