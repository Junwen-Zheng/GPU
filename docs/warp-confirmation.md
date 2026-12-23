# Paired warp results

Keep four warps as the default. Eight warps showed a small median advantage
with two substantial regressions in this T4 session.

Measured on 2026-12-23 using engine revision
[`b364e69`](https://github.com/Junwen-Zheng/GPU/commit/b364e69b6451d620036aad95b17cebcf5ba71046).
Tesla T4, Python 3.13.18, PyTorch 2.6.0+cu124, Triton 3.2.0, driver 580.82.07.
All four GPU tests passed; source hashes match the project.

Six adjacent pairs alternate which setting runs first. Each run uses FP16
`[1024, 4096]`, epsilon `1e-5`, 25 warmups, and 20 trials of 50 calls.
Times below are median per-call trial averages in µs. Ratios are four / eight;
above 1 favors eight warps.

| Pair | Order | Four warps | Eight warps | Ratio |
| ---: | --- | ---: | ---: | ---: |
| 1 | 4 then 8 | 78.231 | 76.328 | 1.0249 |
| 2 | 8 then 4 | 78.039 | 76.982 | 1.0137 |
| 3 | 4 then 8 | 78.374 | 76.248 | 1.0279 |
| 4 | 8 then 4 | 78.286 | 97.178 | 0.8056 |
| 5 | 4 then 8 | 78.044 | 76.614 | 1.0187 |
| 6 | 8 then 4 | 78.357 | 87.894 | 0.8915 |

Eight warps won four of six pairs. The median paired ratio was 1.0162×, about
a 1.6% speedup. However, eight-warp latency was 24.1% higher in pair 4 and 12.2%
higher in pair 6. These were sustained slow runs; all 20 eight-warp trial
averages in pair 6 exceeded every four-warp trial average in that pair.

Eight warps won all three four-first pairs, but only one eight-first pair.
This suggests possible order or session effects; the cause is unproven.
The evidence does not justify a default change. All pairs are retained.
These are workload timings from one session; CUDA-event intervals can include
host launch pacing, so they do not isolate kernel execution time.

NumPy warnings occurred during import. The sole ignored `BrokenPipeError`
followed passed validation, with none in benchmark logs. These messages were
nonfatal; the exact broken-pipe cause remains unresolved.

[Validation](../results/warp-confirmation-t4/gpu-validation.json) ·
[Run status](../results/warp-confirmation-t4/run-info.json) ·
[All raw trials and paired ratios](../results/warp-confirmation-t4/confirmation.json) ·
[Original files and logs](../results/warp-confirmation-t4/)

To reproduce, open [the notebook in Colab](https://colab.research.google.com/github/Junwen-Zheng/GPU/blob/main/notebooks/confirm_warps.ipynb)
or upload `notebooks/confirm_warps.ipynb`. Select T4 GPU and run the cells in order.
The pinned engine and environment match the [baseline run](colab.md).
Download the ZIP from the last cell before the runtime closes.
