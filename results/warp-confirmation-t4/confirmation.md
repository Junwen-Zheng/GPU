# Four versus eight warps

FP16 [1024, 4096]. Times are median per-call trial averages in microseconds.
Each pair uses adjacent runs. Ratios are four / eight; above 1 favors eight.

| Pair | Order | Four warps (us) | Eight warps (us) | Four / eight |
| ---: | --- | ---: | ---: | ---: |
| 1 | 4 then 8 | 78.231 | 76.328 | 1.0249 |
| 2 | 8 then 4 | 78.039 | 76.982 | 1.0137 |
| 3 | 4 then 8 | 78.374 | 76.248 | 1.0279 |
| 4 | 8 then 4 | 78.286 | 97.178 | 0.8056 |
| 5 | 4 then 8 | 78.044 | 76.614 | 1.0187 |
| 6 | 8 then 4 | 78.357 | 87.894 | 0.8915 |

Median paired ratio: 1.0162.
Ratio range: 0.8056–1.0279.
Eight-warp wins: 4/6; four-warp wins: 2/6; ties: 0.

Exploratory results from one GPU session. Small differences can reflect measurement noise.
CUDA-event intervals include host launch pacing. Kernel defaults are unchanged.
Source, settings, environment, and all raw trials are retained in the JSON files.
