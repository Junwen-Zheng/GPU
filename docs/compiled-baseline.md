# Compiled PyTorch baseline

```bash
python benchmark.py --impl compiled
```

[torch.compile](https://docs.pytorch.org/docs/2.6/generated/torch.compile.html)
wraps the explicit eager function with Inductor, default mode, a full graph,
and static shapes. Results and compiler options are saved to `results/compiled.json`.

Correctness is checked using the full workload shape before warmup. Compilation
and warmup finish before CUDA timing starts. The benchmark measures steady-state
calls with reused inputs.
The baseline raises an error if compilation is disabled.

Use `python compare.py --include-compiled` for a matched four-way report.
The default comparison and warp sweep keep their existing three implementations.
CPU tests exercise the compiled function on a bounded set of inputs.
GPU checks passed on a Colab T4; see [results](t4-results.md).
