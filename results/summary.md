| Version | time [s] | GCUPS | speedup vs seq | peak RSS [MB] |
|---|---|---|---|---|
| sequential | 2.614 | 0.96 | 1.0x | 13.2 |
| OpenMP anti-diagonal (6 thr, P-cores) | 2.779 | 0.90 | 0.94x | 13.8 |
| OpenMP anti-diagonal (1 thr, SIMD) | 0.492 | 5.08 | 5.31x | 13.3 |
| OpenMP tiled (20 thr) | 0.398 | 6.28 | 6.57x | 13.8 |
| MPI pipeline P=6 | 0.467 | 5.35 | 5.6x | 114.7 |
| MPI pipeline P=14 | 0.372 | 6.72 | 7.02x | 238.0 |
| CUDA naive | 1.421 | 1.76 | 1.84x | 133.8 |
| CUDA tiled (K=1, best tile) | 0.043 | 58.34 | 61.0x | 134.1 |
| CUDA optimized (T=128,K=4,TW=256) | 0.042 | 59.92 | 62.66x | 133.5 |
