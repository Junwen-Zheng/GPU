# RMSNorm GPU Lab

PyTorch eager, native, compiled, and Triton RMSNorm for inference.

Author's estimate: 85% by Junwen Zheng, 15% agent-assisted.

## Results

On a Colab T4 at FP16 `[1024, 4096]`, Triton measured 78.213 µs:
9.24× faster than eager and 8.42× faster than native, effectively tied with compiled PyTorch.
All four GPU tests passed. Repeated warp measurements were mixed, so the default stays at four.

[Measured results](docs/t4-results.md) · [Paired warp results](docs/warp-confirmation.md)

## Run

Python 3.10+, PyTorch 2.6+. GPU runs require Linux and a supported NVIDIA GPU.
Install CUDA-enabled PyTorch using the [official selector](https://pytorch.org/get-started/locally/), then:

```bash
pip install -r requirements-cuda.txt
python -m unittest discover -s tests -v
python validate_gpu.py
python compare.py --include-compiled
python sweep.py
```

For CPU checks: `pip install -r requirements.txt`. The compiled CPU test needs a C++ compiler.
For Colab: [full measurements](docs/colab.md) · [paired warp check](docs/warp-confirmation.md).

Defaults: `[1024, 4096]`, FP16, FP32 accumulation, epsilon `1e-5`, four warps.
The Triton kernel supports contiguous FP16/FP32 inputs with hidden widths 1–8192.
Times are warmed-up median per-call trial averages with reused inputs.
Compilation, transfers, and profiling are excluded; raw trials are retained.

[Kernel](docs/triton-kernel.md) · [Comparison](docs/comparison.md) ·
[Compiled baseline](docs/compiled-baseline.md) · [Warp sweep](docs/warp-sweep.md) · [CI](docs/ci.md)
