#!/usr/bin/env bash
# Re-runs every experiment of the report. Raw outputs -> logs/, medians -> results/, figures -> plots/.
#   PROJECT_ID=<your k> ./run_all.sh        (default 0 = public test ID)
set -e
cd "$(dirname "$0")"
if command -v make >/dev/null; then make; else mingw32-make; fi
python scripts/fuzz.py 60 1
python scripts/bench.py check omp pingpong mpi hybrid cuda
python scripts/plots.py                      # picks best MPI block height / CUDA config for the summary
export K1_BEST="$(grep K1_BEST results/cuda_best.txt | cut -d= -f2)"
export CUDA_BEST="$(grep CUDA_BEST results/cuda_best.txt | cut -d= -f2)"
python scripts/bench.py cudaan summary skew
python scripts/plots.py
python scripts/make_report.py                # report.html from scripts/report_template.html (text is not updated)
if [ "${PROFILE:-0}" = 1 ]; then python scripts/profile_cuda.py; fi   # PROFILE=1, run as administrator
