# Warp sweep

```bash
python sweep.py
```

Runs 1, 2, 4, and 8 warps for each requested workload. Reports under
`results/warp-sweep` contain every comparison and a timing matrix.
The fastest observed setting is selected separately for each workload.

All runs must pass correctness checks and use matching workloads, hardware,
software, and timing settings. Reports are written after every run succeeds.
Small timing differences may be noise; no kernel default is changed.

The [T4 sweep](t4-results.md) and [six-pair follow-up](warp-confirmation.md) are
recorded. The follow-up showed mixed results for eight warps; the default stays at four.
