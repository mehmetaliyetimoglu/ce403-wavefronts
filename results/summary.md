| Version | time [s] | GCUPS | speedup vs seq | peak RSS [MB] |
|---|---|---|---|---|
| sequential | 10.180 | 0.98 | 1.0x | 13.7 |
| OpenMP anti-diagonal (6 thr, P-cores) | 5.320 | 1.88 | 1.91x | 14.7 |
| OpenMP anti-diagonal (1 thr, SIMD) | 1.894 | 5.28 | 5.37x | 14.2 |
| OpenMP tiled (20 thr) | 1.395 | 7.17 | 7.3x | 14.4 |
| MPI pipeline P=6 | 1.766 | 5.66 | 5.76x | 117.9 |
| MPI pipeline P=14 | 1.381 | 7.24 | 7.37x | 246.1 |
| CUDA naive | 2.797 | 3.57 | 3.64x | 133.9 |
| CUDA tiled (K=1, best tile) | 0.102 | 98.46 | 100.23x | 133.6 |
| CUDA optimized (T=128,K=4,TW=256) | 0.089 | 111.94 | 113.95x | 132.1 |
