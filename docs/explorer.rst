Benchmark explorer
==================

Interactive charts of every benchmark in the paper: end-to-end speedups, scaling
with ROI size, memory, cohort throughput, feature parity and test-retest ICC, plus
a guide to choosing your configuration.

`Open the explorer in its own tab <https://radiomicslab.github.io/fastrad/explorer/>`_

.. raw:: html

   <iframe src="https://radiomicslab.github.io/fastrad/explorer/"
           title="fastrad benchmark explorer"
           style="width:100%;height:820px;border:1px solid #ccc;border-radius:8px"
           loading="lazy"></iframe>

The page is regenerated from the benchmark CSVs with
``python docs/explorer/build_explorer.py RESULTS_DIR``.
