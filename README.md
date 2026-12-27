# CE-403 Term Project – Parallel Smith-Waterman wavefront (OpenMP / MPI / CUDA)

Everything is parameterised by the personal ID `k` (third command-line argument, default `0` = public
test ID: seed 17, match 2, mismatch -3, gap -4). **Set `PROJECT_ID=<your k>` before running the scripts.**

| file | what |
|---|---|
| `src/common.h` | `fmix32`/`seq_char` (exact spec code), parameter table, output format, 64-bit tie-break key |
| `src/seq.c` | sequential baseline, two row buffers |
| `src/omp_diag.c` | OpenMP anti-diagonal (SIMD, 3 buffers); `-DSKEW` = D3 skewed recurrence (t = 2i + j) |
| `src/omp_tile.c` | OpenMP tiled wavefront, `omp_tile N M k S` (S = tile edge) |
| `src/mpi_hybrid.c` | D2: MPI + OpenMP hybrid (`OMP_NUM_THREADS=nt mpiexec -n P mpi_hybrid N M k B`) |
| `src/pingpong.c`, `src/mpi_wave.c` | MPI ping-pong; pipelined column-decomposed wavefront `mpi_wave N M k B` |
| `src/cuda_sw.cu` | CUDA: `naive` (1 launch / anti-diagonal) and `tiled T K TW` (T threads, K rows per thread, TW columns); `info`/`launch` = static occupancy report / launch-only overhead; `-DSKEW` = D3 naive |
| `scripts/bench.py` | benchmark driver, median of 5, pins CPU affinity, writes `logs/*.log` and `results/*.csv` (`mem` = single runs for peak memory only, their times are not used) |
| `scripts/fuzz.py` | random tests of all programs against a full-table Python reference (`logs/fuzz.log`) |
| `scripts/plots.py` | fits α/β, model, B*, all plots (`plots/`), summary table, `results/model.txt` |
| `scripts/make_report.py` | fills `scripts/report_template.html` with the result tables and writes `report.html` |
| `scripts/profile_cuda.py` | Nsight Compute runs (needs GPU-counter permission, see report §5.3; run with `PROFILE=1` as administrator) |
| `run_all.sh` | rebuild + rerun everything |

Usage of every program: `prog N M [k]` (+ extra args above) – prints
`best=<score> i=<row> j=<col> checksum=<value> time=<seconds>`.

Build (Windows, MSYS2 UCRT64 gcc, MS-MPI, CUDA 13.5 + Visual Studio `cl`, path set in `build_cuda.bat`): `mingw32-make` (or `make`) (CUDA part via `build_cuda.bat`, sm_89).
Run MPI: `mpiexec -n 8 mpi_wave.exe 40000 40000 0 64`.

Hardware used: Intel Core i7-13650HX (6 P-cores/12 threads + 8 E-cores = 20 logical), 16 GB, NVIDIA RTX 4070 Laptop
(36 SMs, 8 GB), Windows 11, gcc 16.2 `-O3 -march=native -fopenmp`, MS-MPI, nvcc 13.5 `-O3 -arch=sm_89`.
