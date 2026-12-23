# Triton warp sweep

Times are median per-call trial averages with reused inputs.
The lowest observed median wins; exact ties prefer fewer warps.
Small differences may be measurement noise. Kernel defaults are unchanged.

| Shape | Dtype | 1 warp (ms) | 2 warps (ms) | 4 warps (ms) | 8 warps (ms) | Fastest observed warps |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 x 4096 | float16 | 0.065209 | 0.090185 | 0.090432 | 0.062780 | 8 |
| 128 x 4096 | float16 | 0.062104 | 0.066322 | 0.067203 | 0.065372 | 1 |
| 1024 x 4096 | float16 | 0.078780 | 0.079666 | 0.078070 | 0.076338 | 8 |

Full comparison reports and raw timings: `sweep.json`.
