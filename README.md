# RMSNorm GPU Lab

A small GPU performance project: profile a PyTorch RMSNorm inference workload,
then implement and evaluate a Triton version in later commits.

**Current milestone: Day 1 — build a correct, measurable PyTorch baseline.**
No Triton kernel or measured speedup is included yet. GPU measurements are pending.

## Why this workload?

RMSNorm rescales each token's hidden features. It is a manageable transformer
inference component for learning reductions, memory traffic, and kernel fusion.
This project measures that component, rather than a complete language model.
See the [PyTorch RMSNorm definition](https://docs.pytorch.org/docs/stable/generated/torch.nn.RMSNorm.html).

For input `x[tokens, hidden]` and a scale `weight[hidden]`:

```text
y = x * rsqrt(mean(x², last_dimension) + 1e-5) * weight
```

Contract: contiguous FP16 or FP32 tensors on the same device, matching dtypes,
positive dimensions, and a scale vector matching the hidden width. The baseline
computes the reduction, normalization, and scale multiplication in FP32, then
casts once to the input dtype. It runs without gradients or autocast.

The default synthetic input is `[1024, 4096]` in FP16, with a random scale vector
and seed 42. Tokens represent a flattened batch and sequence dimension. No dataset
or pretrained model download is needed.

## Day 1: run it

Allow about 45–60 minutes, excluding environment setup. Python 3.10+ is required.
For GPU work, use a Linux machine or WSL2 with a supported NVIDIA GPU and driver;
this also provides a suitable starting environment for later Triton work.

From the project directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

**On an NVIDIA GPU machine:** install CUDA-enabled PyTorch using the command
from the [official installation selector](https://pytorch.org/get-started/locally/)
for your OS and supported CUDA build. Only `torch` is needed. Then run:

```bash
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
python -m unittest discover -s tests -v
python benchmark.py
```

The benchmark prints your GPU and measured latency, and saves real measurements
and environment metadata to `results/day01.json`. No example performance numbers
are supplied. Keep this file for later comparisons.

**On a Mac or CPU-only machine:** install PyTorch and check the math today:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The CPU test checks both dtypes, zero rows, width one, and a non-power-of-two
width against PyTorch's RMSNorm evaluated in float64. The CUDA test is skipped
when unavailable. GPU timing and profiling require an NVIDIA CUDA machine;
the benchmark exits with a clear message on other machines.

## Inspect the workload

On the NVIDIA machine, capture a trace in a separate process:

```bash
python benchmark.py --profile
```

This prints an operator table and writes `results/day01.trace.json`. Load the
trace into [Perfetto](https://ui.perfetto.dev/) and locate `rmsnorm_eager`.
Look for the square, reduction, reciprocal square root, casts, and multiplies;
record which operators dominate device time. Operator and kernel names can vary
by PyTorch version. Multiple passes over tensors are a fusion hypothesis to
investigate, not proof that the workload is memory-bound.

The [PyTorch profiler](https://docs.pytorch.org/docs/stable/profiler.html) adds
overhead. Use the unprofiled benchmark for baseline latency.

## What the timing means

Inputs are allocated before timing. After 25 warmup calls, each of 20 trials
times 50 calls using [CUDA events](https://docs.pytorch.org/docs/stable/generated/torch.cuda.Event.html),
synchronizes the end event, and divides elapsed time by 50. The result is the
median of these per-call trial averages, not a request latency percentile.

This is a steady-state benchmark that reuses the same input and cached allocator.
It includes casts, temporary tensors, and GPU idle gaps caused by eager Python
dispatch. It excludes input generation, host-to-device copies, correctness
checks, profiler overhead, and JSON writing. It is not end-to-end model latency.
Run on an otherwise idle GPU, and keep hardware, shape, dtype, and software
versions fixed when comparing changes.

The comparison target is the explicit eager function in `rmsnorm.py`. Any future
claim about beating native PyTorch also needs comparisons with `torch.nn.RMSNorm`
and `torch.compile`.

## Finish today's commit

Fill in [the Day 1 note](docs/day01.md). With GPU access, add your actual JSON
result and one profiler observation. Without GPU access, record that measurement
is pending. Large profiler traces are ignored by Git; real result JSON is not.

For a fresh repository, run `git init`, then:

```bash
git add .
git commit -m "Day 1: add PyTorch RMSNorm baseline and CUDA measurement harness"
```

Upload this directory's contents as your repository. Day 1 is complete when the
baseline and correctness checks are committed; mark GPU profiling as pending
until you can run it. Stop here for today.
