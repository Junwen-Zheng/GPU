# PyTorch baseline

PyTorch RMSNorm baseline, CUDA-event timing, and a separate profiler capture.
Float64 correctness reference; FP16 and FP32 inputs.

```bash
python benchmark.py --impl eager
python benchmark.py --impl eager --profile
```

GPU validation and baseline measurements: pending.
