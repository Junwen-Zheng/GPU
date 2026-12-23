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

## Run

```bash
python -m unittest discover -s tests -v
python benchmark.py --impl eager
python benchmark.py --impl native
python benchmark.py --impl triton
python benchmark.py --impl triton --profile
python compare.py
```

Results: `results/eager.json`, `results/native.json`, and `results/triton.json`.
Three-way comparison: `results/day04/comparison.json` and `.md`.
Defaults: `[1024, 4096]`, FP16, FP32 accumulation, epsilon `1e-5`.
The Triton kernel supports contiguous inputs with hidden widths from 1 to 8192.

Timing uses warmed-up CUDA events and reports the median per-call trial average.
Compilation, input transfers, and profiling are excluded. Inputs are reused.
Compare all implementations on the same idle GPU. Both eager/Triton and
native/Triton ratios are reported. `torch.compile` is not compared yet.
Native FP16 rounding may differ; every path must pass the same tolerance.

GPU validation and performance measurements are pending.

## Progress

- [Day 1](docs/day01.md): PyTorch baseline and profiler.
- [Day 2](docs/day02.md): fused Triton kernel and correctness checks.
- [Day 3](docs/day03.md): matched benchmarks and a speedup report.
- [Day 4](docs/day04.md): native PyTorch baseline and three-way comparison.
