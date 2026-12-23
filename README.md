# RMSNorm GPU Lab

PyTorch and Triton implementations of RMSNorm for inference.

Author's estimate: 85% by Junwen Zheng, 15% agent-assisted.

## Setup

Python 3.10+, PyTorch 2.6+. GPU runs require Linux and a supported NVIDIA GPU.
Install CUDA-enabled PyTorch using the [official selector](https://pytorch.org/get-started/locally/), then:

```bash
pip install -r requirements-cuda.txt
```

For CPU checks only: `pip install -r requirements.txt`.
The compiled CPU test requires a C++ compiler.

## Run

```bash
python -m unittest discover -s tests -v
python benchmark.py --impl eager
python benchmark.py --impl native
python benchmark.py --impl compiled
python benchmark.py --impl triton
python benchmark.py --impl triton --profile
python compare.py
python compare.py --include-compiled
python compare.py --num-warps 8 --output-dir results/warps-8
python sweep.py
```

Benchmark results: `results/{eager,native,compiled,triton}.json`.
Three-way comparison: `results/comparison/comparison.json` and `.md`.
With the compiled baseline: `results/compiled-comparison/comparison.json` and `.md`.
Warp sweep: `results/warp-sweep/sweep.json` and `.md`.
Defaults: `[1024, 4096]`, FP16, FP32 accumulation, epsilon `1e-5`.
The Triton kernel supports contiguous inputs with hidden widths from 1 to 8192.
Use `--num-warps` to select 1, 2, 4, or 8 (default 4). This setting is recorded in each report.

Timing uses warmed-up CUDA events and reports the median per-call trial average.
Compilation, input transfers, and profiling are excluded. Inputs are reused.
Use the same idle GPU for comparisons. The default comparison and warp sweep
cover eager, native, and Triton. Add `--include-compiled` to compare all four.
Native FP16 rounding may differ; every path must pass the same tolerance.

GPU validation and performance measurements are pending.
GitHub Actions runs CPU tests on Python 3.10 and 3.12; see [CI setup](docs/ci.md).

## Notes

[Baseline](docs/baseline.md) · [Triton kernel](docs/triton-kernel.md) ·
[Native baseline](docs/native-baseline.md) · [Compiled baseline](docs/compiled-baseline.md) ·
[Comparison](docs/comparison.md) ·
[Launch settings](docs/launch-settings.md) · [Warp sweep](docs/warp-sweep.md)
