#!/usr/bin/env python
"""Random tests against an independent full-table reference written in Python.
Small tables give many equal scores, so the tie-break is tested as well.
usage: python scripts/fuzz.py [cases] [seed]   -> logs/fuzz.log"""
import os, random, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
CASES = int(sys.argv[1]) if len(sys.argv) > 1 else 60; SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 1
U = 0xFFFFFFFF
SC = [(2,-3,-4),(3,-3,-5),(2,-2,-4),(3,-4,-5),(2,-4,-3),(3,-3,-6),(2,-3,-5),(3,-4,-6)]
def ch(sid, k):
    x = (sid ^ (k * 0x9E3779B9 & U)) & U
    x ^= x >> 16; x = x * 0x85EBCA6B & U; x ^= x >> 13; x = x * 0xC2B2AE35 & U; x ^= x >> 16
    return x >> 30
def ref(N, M, k, skew):
    a, b, g = SC[k % 8]; sd = 1000 * k + 17
    A = [ch(2 * sd, i) for i in range(N + 1)]; B = [ch(2 * sd + 1, j) for j in range(M + 1)]
    H = [[0] * (M + 1) for _ in range(N + 1)]; best = (0, 1, 1); cs = ties = 0
    for i in range(1, N + 1):
        for j in range(1, M + 1):
            v = max(0, H[i-1][j-1] + (a if A[i] == B[j] else b), H[i-1][j] + g, H[i][j-1] + g)
            if skew and j < M: v = max(v, H[i-1][j+1] + g)
            H[i][j] = v; cs += v
            if v > best[0]: best = (v, i, j); ties = 0
            elif v == best[0]: ties += 1
    return (*best, cs & U), ties
def run(cmd, thr=None):
    e = dict(os.environ); e.update({"OMP_NUM_THREADS": str(thr)} if thr else {})
    cmd = [os.path.join(ROOT, c) if c.endswith(".exe") else str(c) for c in map(str, cmd)]
    out = subprocess.run(cmd, capture_output=True, text=True, env=e, timeout=60).stdout
    m = re.search(r"best=(\d+) i=(\d+) j=(\d+) checksum=(\d+)", out)
    return tuple(map(int, m.groups())) if m else out
def case(c):
    r = random.Random(SEED * 100003 + c); N, M = r.randint(1, 150), r.randint(1, 150); k = r.randint(0, 40)
    a = [N, M, k]; P, t, S, B = r.randint(1, 7), r.randint(1, 7), r.choice([1, 3, 7, 16, 50]), r.choice([1, 5, 16, 64])
    T, K, W = r.choice([32, 64]), r.choice([1, 2, 4, 8, 16]), r.choice([1, 5, 32, 100])
    std, ties = ref(N, M, k, False); skw, _ = ref(N, M, k, True)
    tests = [("seq", ["seq.exe", *a], None, std), (f"omp_diag t={t}", ["omp_diag.exe", *a], t, std), (f"omp_tile t={t} S={S}", ["omp_tile.exe", *a, S], t, std),
      (f"mpi P={P} B={B}", ["mpiexec", "-n", P, "mpi_wave.exe", *a, B], None, std), (f"hybrid P={P%3+1} t={t%3+1} B={B}", ["mpiexec", "-n", P % 3 + 1, "mpi_hybrid.exe", *a, B], t % 3 + 1, std),
      ("cuda_naive", ["cuda_sw.exe", *a, "naive"], None, std), (f"cuda_tiled T={T} K={K} TW={W}", ["cuda_sw.exe", *a, "tiled", T, K, W], None, std),
      (f"D3 omp t={t}", ["omp_skew.exe", *a], t, skw), ("D3 cuda", ["cuda_skew.exe", *a, "naive"], None, skw)]
    res = []
    for name, cmd, th, want in tests:
        got = run(cmd, th); res.append((f"{'PASS' if got == want else 'FAIL'} case={c} N={N} M={M} k={k} {name} got={got} want={want}", got == want))
    return res, ties
with ThreadPoolExecutor(4) as ex: R = list(ex.map(case, range(CASES)))
L = [x for r, _ in R for x in r]; bad = [l for l, ok in L if not ok]
s = f"fuzz: {len(L)-len(bad)} / {len(L)} PASS, {CASES} random cases, {sum(t > 0 for _, t in R)} with tied best scores"
open("logs/fuzz.log", "w").write("\n".join(l for l, _ in L) + "\n" + s + "\n"); print("\n".join(bad[:10])); print(s); sys.exit(bool(bad))
