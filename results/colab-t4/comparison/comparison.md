# RMSNorm comparison

Times are median per-call trial averages with reused inputs.
Ratios are baseline / Triton; below 1.0x means Triton is slower.

| Shape | Dtype | Triton warps | Eager (ms) | Native (ms) | Compiled (ms) | Triton (ms) | Eager/Triton | Native/Triton | Compiled/Triton |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 x 4096 | float16 | 4 | 0.100332 | 0.076043 | 0.150471 | 0.066474 | 1.51x | 1.14x | 2.26x |
| 128 x 4096 | float16 | 4 | 0.091420 | 0.094112 | 0.076732 | 0.064991 | 1.41x | 1.45x | 1.18x |
| 1024 x 4096 | float16 | 4 | 0.722381 | 0.658399 | 0.078148 | 0.078213 | 9.24x | 8.42x | 1.00x |

Environment details and raw timings: `comparison.json`.
