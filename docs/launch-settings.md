# Triton launch settings

`--num-warps` accepts 1, 2, 4, or 8; the default is 4. Use it with
`benchmark.py --impl triton` or `compare.py`:

```bash
python benchmark.py --impl triton --num-warps 8 --output results/triton-warps-8.json
python compare.py --num-warps 8 --output-dir results/warps-8
```

These are manual configurations. The [T4 sweep](t4-results.md) keeps the default
at four warps; repeat measurements are needed to confirm a tuned setting.
