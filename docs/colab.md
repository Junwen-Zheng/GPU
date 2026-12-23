# Colab measurements

Open [the notebook in Colab](https://colab.research.google.com/github/Junwen-Zheng/GPU/blob/main/notebooks/gpu_run.ipynb),
or upload `notebooks/gpu_run.ipynb` through File → Upload notebook.
Select Runtime → Change runtime type → T4 GPU, then run the cells in order.
GPU availability and limits [vary](https://research.google.com/colaboratory/faq.html).

The notebook uses an isolated PyTorch 2.6.0 / CUDA 12.4 / Triton 3.2.0 environment
with standard Python 3.10–3.13 and NVIDIA compute capability 7.x–9.x.
It checks out engine revision `b364e69b6451d620036aad95b17cebcf5ba71046`
and records it in the results. The notebook adds no kernel changes.

Download the result ZIP from the last cell before the runtime closes.
It contains GPU validation, four-way comparisons, a warp sweep, a Triton GPU trace,
and logs. Failed or interrupted measurements retain a diagnostic ZIP and their
run status. The reports retain the settings and raw timings for review.

The [T4 run](t4-results.md) passed validation, comparison, sweep, and profiling.
The [paired warp run](warp-confirmation.md) also completed; its mixed results
support keeping four warps as the default. Both notebooks can reproduce the measurements.
