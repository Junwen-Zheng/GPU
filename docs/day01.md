# Day 1 — PyTorch inference baseline

## Goal

Establish a correct RMSNorm implementation and a repeatable way to measure it
before writing a custom GPU kernel.

## Added today

- Explicit eager PyTorch RMSNorm with FP32 accumulation and output dtype preservation.
- Correctness checks against a float64 reference on CPU and, when available, CUDA.
- Warmup, repeated CUDA-event measurements, and environment metadata in JSON.
- A separate profiler capture for identifying work that might benefit from fusion.

## My run

Status: **GPU measurement pending — no speedup claim.**

Preparation check: all Python files passed syntax validation. PyTorch is not
installed in the authoring environment, so numerical tests and CUDA runs have
not been executed here. Run the commands in the README before recording results.

Fill this section after running on your machine:

- Date:
- GPU and driver (`nvidia-smi`):
- Python / PyTorch / CUDA build (from result JSON):
- Correctness checks: passed / failed / not run
- Shape and dtype:
- Median per-call trial average (ms, from result JSON):
- Most expensive profiled operator and its device time:
- Observation from the trace:

If GPU access is unavailable today, keep the measurement fields pending and
record the CPU correctness result only. Do not substitute CPU latency for GPU latency.

## Question to carry forward

Can one Triton kernel combine the reduction, normalization, and scale operations
while preserving the numerical contract? The trace will guide that experiment.
