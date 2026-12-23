# Native PyTorch baseline

The native [PyTorch RMSNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.rms_norm.html)
baseline uses the input dtype without external casts.

```bash
pip install -r requirements-cuda.txt
python -m unittest discover -s tests -v
python compare.py
```

Reports under `results/comparison` retain all three measurements and show both
eager/Triton and native/Triton ratios.

PyTorch 2.6+ is required for its internal FP32 upcasting, which avoids FP16
overflow on the large-input test ([implementation](https://github.com/pytorch/pytorch/blob/v2.6.0/aten/src/ATen/native/layer_norm.cpp#L272)).
Native FP16 rounding can differ from the explicit eager function; the
float64 reference and tolerances still apply.

GPU checks passed on a Colab T4; see [results](t4-results.md).
