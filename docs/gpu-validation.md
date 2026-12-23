# GPU validation

Run on Linux with a supported NVIDIA GPU after installing GPU dependencies:

```bash
python validate_gpu.py
```

`results/gpu-validation.json` records hardware, software versions, source hashes,
and the four CUDA numerical test outcomes. Driver information is included when
`nvidia-smi` is available.

Every CUDA test must pass. Missing tests, skipped tests, expected failures, and
interpreter mode cannot produce a successful validation. Test failures are saved
with `status: failed` and a nonzero exit code. A failed preflight leaves any
existing report unchanged.

After validation passes, run `python compare.py --include-compiled`,
`python sweep.py`, and `python benchmark.py --impl triton --profile` on the same GPU.
These measurements are needed for the remaining optimization and results work.

GPU execution has not been validated in the authoring environment.
