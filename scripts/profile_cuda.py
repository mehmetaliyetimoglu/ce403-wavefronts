#!/usr/bin/env python
"""Nsight Compute / Nsight Systems profiling of the CUDA kernels. Output: logs/ncu_*.txt"""
import os, subprocess, sys, shutil
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
NCU = shutil.which("ncu") or r"C:\Program Files\NVIDIA Corporation\Nsight Compute 2026.4.1\ncu.bat"
exe = os.path.join(ROOT, "cuda_sw.exe")
cfg = os.environ.get("CUDA_BEST", "128 4 256").split()
N = os.environ.get("PROF_N", "100000")
def prof(tag, args, kernel):
    # profile one launch from the middle of the wavefront (full set of sections)
    cmd = [NCU, "--set", "full", "-k", f"regex:{kernel}", "--launch-skip", os.environ.get("SKIP", "250"), "--launch-count", "1", exe] + args
    r = subprocess.run(cmd, capture_output=True, text=True)
    open(f"logs/ncu_{tag}.txt", "w").write(" ".join(cmd) + "\n\n" + r.stdout + r.stderr)
    print(tag, "rc", r.returncode)
prof("naive", [N, N, "0", "naive"], "naive_kernel")
prof("tiled_K1", [N, N, "0", "tiled"] + os.environ.get("K1_BEST", "128 1 256").split(), "tile_kernel")
prof("optimized", [N, N, "0", "tiled"] + cfg, "tile_kernel")
