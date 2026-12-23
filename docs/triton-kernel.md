# Triton kernel

`rmsnorm_triton.py` uses one program per token, masked loads, FP32 reduction,
and a single output cast. It supports inference with manual launch settings.

```bash
python -m unittest discover -s tests -v
python benchmark.py --impl eager
python benchmark.py --impl triton
```

Tests cover zero rows, large and small inputs, and widths 1, 127, 4096, 4097, 8192.
Both implementations use the same timing harness. Results are saved separately.

Kernel design follows the [Triton normalization tutorial](https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html).
GPU checks passed on a Colab T4; see [results](t4-results.md).
