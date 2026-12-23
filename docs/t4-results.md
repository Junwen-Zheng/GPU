# T4 results

Collected in Colab on 2026-12-23 at engine revision
[`b364e69`](https://github.com/Junwen-Zheng/GPU/commit/b364e69b6451d620036aad95b17cebcf5ba71046).
Tesla T4 (CC 7.5), Python 3.13.18, PyTorch 2.6.0+cu124, Triton 3.2.0,
driver 580.82.07. All four CUDA tests passed without skips; recorded source hashes
match this project.

FP16, hidden width 4096, epsilon `1e-5`, four Triton warps.
Times are median per-call trial averages in µs: 25 warmups, 20 trials of 50 calls,
reused inputs. Compilation, warmup, transfers, and profiling are excluded.

| Tokens | Eager | Native | Compiled | Triton | Eager / Triton |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 100.332 | 76.043 | 150.471 | 66.474 | 1.51× |
| 128 | 91.420 | 94.112 | 76.732 | 64.991 | 1.41× |
| 1024 | 722.381 | 658.399 | 78.148 | 78.213 | 9.24× |

At 1024 tokens, Triton was 8.42× faster than native PyTorch and effectively tied
with compiled PyTorch. These are observations from one session.
[CUDA event intervals](https://docs.pytorch.org/docs/2.6/notes/cuda.html#asynchronous-execution)
surround the Python dispatch loop and can include GPU idle gaps from host launch
pacing. They are workload timings rather than isolated kernel durations.

The separate Triton trace at `[1024, 4096]` contains five GPU kernel events:
68.095–77.470 µs, averaging 74.494 µs. It does not profile the other implementations.

The ordered sweep recorded 76.338 µs with eight warps versus 78.070 µs with four
at 1024 tokens, about 2.2% lower. However, the identical one-token four-warp case
changed from 66.474 µs in the comparison to 90.432 µs in the sweep, a 36% increase.
The [six-pair follow-up](warp-confirmation.md) favored eight warps in four pairs
but recorded 24.1% and 12.2% regressions in the other two. The default stays at four.

NumPy import warnings did not prevent these Torch-only checks. Ignored
`BrokenPipeError` messages appeared after validation or compiled results were
written; the stages exited successfully. Their exact cause is unresolved.
The original logs and reports are retained unchanged.

[Validation](../results/colab-t4/gpu-validation.json) ·
[Comparison and raw trials](../results/colab-t4/comparison/comparison.json) ·
[Sweep and raw trials](../results/colab-t4/warp-sweep/sweep.json) ·
[GPU trace](../results/colab-t4/triton.trace.json) ·
[Run status](../results/colab-t4/run-info.json)

Use the [Colab notebook](colab.md) to repeat the run.
