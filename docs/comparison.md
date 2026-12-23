# Implementation comparison

`compare.py` benchmarks eager PyTorch, native PyTorch, and Triton at 1, 128,
and 1024 tokens. Each set must pass correctness checks and use matching hardware
and settings.

```bash
python compare.py
python compare.py --dtype float32 --output-dir results/comparison-fp32
```

Reports under `results/comparison` include raw timings, environment metadata,
and eager/Triton and native/Triton ratios. A ratio below 1.0x means Triton is
slower. Reports are written after all runs pass.

Report tests run without PyTorch or a GPU:

```bash
python -m unittest discover -s tests -p test_compare.py -v
```

GPU validation and performance measurements: pending.
