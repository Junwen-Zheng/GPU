# Implementation comparison

`compare.py` benchmarks eager PyTorch, native PyTorch, and Triton at 1, 128,
and 1024 tokens. Each set must pass correctness checks and use matching hardware
and settings.

```bash
python compare.py
python compare.py --include-compiled
python compare.py --dtype float32 --output-dir results/comparison-fp32
```

Reports under `results/comparison` include raw timings, environment metadata,
and eager/Triton and native/Triton ratios. A ratio below 1.0x means Triton is
slower. Reports are written after all runs pass.

`--include-compiled` adds the Inductor baseline and a compiled/Triton ratio.
These reports go to `results/compiled-comparison`. Compiler options and Triton
versions must match the expected configuration. The warp sweep stays three-way.

Report tests run without PyTorch or a GPU:

```bash
python -m unittest discover -s tests -p 'test_comp*.py' -v
```

GPU checks passed on a Colab T4; see [results](t4-results.md).
