#!/usr/bin/env python
"""Benchmark driver for the CE-403 project. Every number in the report comes from here:
raw program output of every run goes to logs/<section>.log, medians to results/<section>.csv.
usage: python scripts/bench.py <section> [<section> ...]   (or 'all')
env:   PROJECT_ID (personal ID k, default 0), REPS (default 5)"""
import os, sys, subprocess, statistics, re, csv, time, threading
import psutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
ID = os.environ.get("PROJECT_ID", "0")
REPS = int(os.environ.get("REPS", "5"))
os.makedirs("logs", exist_ok=True); os.makedirs("results", exist_ok=True)
EXE = lambda n: os.path.join(ROOT, n + ".exe")
PAT = re.compile(r"best=(-?\d+) i=(\d+) j=(\d+) checksum=(\d+) time=([\d.]+)")

class Log:
    def __init__(self, name): self.f = open(f"logs/{name}.log", "w")   # each section run starts a fresh log; self.f.write(f"# ---- {time.ctime()}  ID={ID} REPS={REPS}\n")
    def w(self, s): self.f.write(s + "\n"); self.f.flush()

# CPU affinity: the i7-13650HX has 6 P-cores (2 SMT threads each = logical 0..11) and 8 E-cores (logical 12..19).
# Un-pinned processes are placed on E-cores by Windows at random (3-4x slower), which makes timings irreproducible.
# We therefore pin every run: first one thread of each P-core, then the E-cores, then the second SMT threads.
ORDER = [0, 2, 4, 6, 8, 10, 12, 13, 14, 15, 16, 17, 18, 19, 1, 3, 5, 7, 9, 11]
def mask(n): return "%X" % sum(1 << c for c in ORDER[:max(1, min(n, 20))])

def run_once(cmd, env=None, track_mem=False, cpus=1):
    cmd = [str(c) for c in cmd]; e = dict(os.environ); e.update(env or {})
    cmd = ["cmd.exe", "/c", "start", "", "/b", "/wait", "/affinity", mask(cpus)] + cmd
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=e)
    peak = [0]
    def poll():
        try: ps = psutil.Process(p.pid)
        except Exception: return
        while p.poll() is None:
            try:
                procs = [ps] + ps.children(recursive=True)
                peak[0] = max(peak[0], sum(x.memory_info().rss for x in procs if x.is_running()))
            except Exception: pass
            time.sleep(0.02)
    th = None
    if track_mem: th = threading.Thread(target=poll); th.start()
    out = p.communicate()[0]
    if th: th.join()
    return out, peak[0]

def bench(log, label, cmd, env=None, reps=None, track_mem=False, cpus=1):
    """run `reps` times, return dict(time=median, best/i/j/cs, ok=all runs identical)"""
    reps = reps or REPS
    times, res, peak = [], set(), 0
    for r in range(reps):
        out, pk = run_once(cmd, env, track_mem, cpus); peak = max(peak, pk)
        log.w(f"[{label}] run{r}: cpus={cpus}(mask {mask(cpus)}) cmd={' '.join(map(str, cmd))} env={env or {}} -> {out.strip()}")
        m = PAT.search(out)
        if not m: log.w(f"[{label}] !! no result line"); return None
        times.append(float(m.group(5))); res.add(m.groups()[:4])
    med = statistics.median(times)
    ok = len(res) == 1
    b = list(res)[0]
    log.w(f"[{label}] MEDIAN time={med:.6f} min={min(times):.6f} result={b} consistent={ok}" + (f" peak_mem_mb={peak / 2**20:.1f}" if track_mem else ""))
    return dict(time=med, tmin=min(times), best=b[0], i=b[1], j=b[2], cs=b[3], ok=ok, peak_mb=peak / 2**20)

def write_csv(name, rows):
    if not rows: return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys: keys.append(k)
    with open(f"results/{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval=''); w.writeheader(); w.writerows(rows)

def mpi(P, exe, *args): return ["mpiexec", "-n", str(P), EXE(exe)] + [str(a) for a in args]

# ------------------------------------------------------------------ sections
def sec_check():
    """Public tests (ID 0) for every version + odd sizes against the sequential reference."""
    log = Log("check"); rows = []
    pub = [(10, 10), (1000, 1000), (2000, 3000), (20000, 20000)]
    odd = [(1, 1), (1, 7), (7, 1), (5, 3), (13, 1000), (1001, 17), (997, 1013), (4097, 129), (1500, 1500)]
    for (n, m) in pub + odd:
        ref = bench(log, f"seq {n}x{m}", [EXE("seq"), n, m, ID], reps=1)
        progs = {
            "omp_diag": [EXE("omp_diag"), n, m, ID], "omp_tile64": [EXE("omp_tile"), n, m, ID, 64],
            "omp_tile7": [EXE("omp_tile"), n, m, ID, 7],
            "mpi_P1": mpi(1, "mpi_wave", n, m, ID, 16), "mpi_P3": mpi(3, "mpi_wave", n, m, ID, 16),
            "mpi_P8": mpi(8, "mpi_wave", n, m, ID, 100),
            "hybrid_2x3": mpi(2, "mpi_hybrid", n, m, ID, 16), "hybrid_1x4": mpi(1, "mpi_hybrid", n, m, ID, 16),
            "cuda_naive": [EXE("cuda_sw"), n, m, ID, "naive"],
            "cuda_tiled_32x1x32": [EXE("cuda_sw"), n, m, ID, "tiled", 32, 1, 32],
            "cuda_tiled_64x4x128": [EXE("cuda_sw"), n, m, ID, "tiled", 64, 4, 128],
            "cuda_tiled_32x16x64": [EXE("cuda_sw"), n, m, ID, "tiled", 32, 16, 64],
        }
        for name, cmd in progs.items():
            r = bench(log, f"{name} {n}x{m}", [str(c) for c in cmd], reps=1, cpus=20)
            good = r and (r["best"], r["i"], r["j"], r["cs"]) == (ref["best"], ref["i"], ref["j"], ref["cs"])
            rows.append(dict(N=n, M=m, version=name, best=r["best"], i=r["i"], j=r["j"], checksum=r["cs"], match_seq="PASS" if good else "FAIL"))
            if not good: log.w(f"!!!! MISMATCH {name} {n}x{m}")
    write_csv("check", rows)
    print("check:", sum(r["match_seq"] == "PASS" for r in rows), "/", len(rows), "PASS")

def sec_omp():
    log = Log("omp"); N = int(os.environ.get("OMP_N", "100000")); rows = []
    seq = bench(log, "seq", [EXE("seq"), N, N, ID]); rows.append(dict(version="seq", threads=1, S="", **{k: seq[k] for k in ("time",)}))
    tc = seq["time"] / (N * N)
    # tile size study
    for S in (16, 32, 64, 128, 256, 512, 1024, 2048):
        r = bench(log, f"tile S={S} thr=6", [EXE("omp_tile"), N, N, ID, S], env={"OMP_NUM_THREADS": "6"}, cpus=6)
        rows.append(dict(version="tile_Sstudy", threads=6, S=S, time=r["time"]))
    best_S = min((r for r in rows if r["version"] == "tile_Sstudy"), key=lambda r: r["time"])["S"]
    log.w(f"chosen tile size S={best_S}")
    for t in (1, 2, 4, 6, 8, 12, 14, 20):
        for v, cmd in (("diag", [EXE("omp_diag"), N, N, ID]), ("tile", [EXE("omp_tile"), N, N, ID, best_S])):
            r = bench(log, f"{v} thr={t}", cmd, env={"OMP_NUM_THREADS": str(t)}, cpus=t)
            assert r["ok"] and (r["best"], r["i"], r["j"], r["cs"]) == (seq["best"], seq["i"], seq["j"], seq["cs"]), "result mismatch"
            rows.append(dict(version=v, threads=t, S=best_S if v == "tile" else "", time=r["time"]))
    write_csv("omp", rows); open("results/omp_meta.txt", "w").write(f"N={N}\nseq_time={seq['time']}\nt_c={tc}\nbest_S={best_S}\n")

def sec_pingpong():
    log = Log("pingpong"); runs = []
    for r in range(REPS):
        out, _ = run_once(["mpiexec", "-n", "2", EXE("pingpong")], cpus=2)
        log.w(f"--- pingpong run {r}\n{out.strip()}")
        runs.append({int(a.split()[0]): float(a.split()[1]) for a in out.strip().splitlines()})
    rows = [dict(n=n, t=statistics.median(r[n] for r in runs)) for n in sorted(runs[0])]
    write_csv("pingpong", rows)

def sec_mpi():
    log = Log("mpi"); N = int(os.environ.get("MPI_N", "100000")); rows = []
    seq = bench(log, "seq", [EXE("seq"), N, N, ID]); tc = seq["time"] / (N * N)
    open("results/mpi_meta.txt", "w").write(f"N={N}\nseq_time={seq['time']}\nt_c={tc}\n")
    ref = (seq["best"], seq["i"], seq["j"], seq["cs"])
    def chk(r): assert (r["best"], r["i"], r["j"], r["cs"]) == ref, "MPI result mismatch"
    # B sweep (model validation) for P = 4 and 8
    for P in (4, 6):
        for B in (16, 32, 64, 128, 256, 512, 1024, 2048, 4096):
            r = bench(log, f"Bsweep P={P} B={B}", mpi(P, "mpi_wave", N, N, ID, B), cpus=P); chk(r)
            rows.append(dict(kind="Bsweep", P=P, B=B, N=N, M=N, time=r["time"]))
    best = {P: min((r for r in rows if r["kind"] == "Bsweep" and r["P"] == P), key=lambda r: r["time"])["B"] for P in (4, 6)}
    log.w(f"best measured B: {best}")
    Bs = int(os.environ.get("MPI_B", "64"))
    for P in (1, 2, 4, 6, 8, 12, 14, 20):
        r = bench(log, f"strong P={P}", mpi(P, "mpi_wave", N, N, ID, Bs), cpus=P); chk(r)
        rows.append(dict(kind="strong", P=P, B=Bs, N=N, M=N, time=r["time"]))
    Nw = int(os.environ.get("MPI_NW", "20000"))
    for P in (1, 2, 4, 6, 8, 14):
        M = Nw * P
        r = bench(log, f"weak P={P}", mpi(P, "mpi_wave", Nw, M, ID, Bs), cpus=P)
        rows.append(dict(kind="weak", P=P, B=Bs, N=Nw, M=M, time=r["time"]))
    write_csv("mpi", rows)

def sec_cuda():
    log = Log("cuda"); rows = []
    NN = int(os.environ.get("CUDA_N", "100000"))
    def add(kind, label, cmd, N=NN, **kw):
        r = bench(log, label, [str(c) for c in cmd]); rows.append(dict(kind=kind, label=label, N=N, time=r["time"], gcups=N * N / r["time"] / 1e9, ok=r["ok"], best=r["best"], i=r["i"], j=r["j"], cs=r["cs"], **kw))
        return r
    add("naive", "naive", [EXE("cuda_sw"), NN, NN, ID, "naive"], T="", K="", TW="")
    # tile size study: plain tiled kernel (K=1): T = rows = threads, TW = columns
    for T in (32, 64, 128, 256):
        for TW in (32, 64, 128, 256):
            add("tiled_K1", f"tiled K=1 T={T} TW={TW}", [EXE("cuda_sw"), NN, NN, ID, "tiled", T, 1, TW], T=T, K=1, TW=TW)
    # several cells per thread
    for T in (32, 64, 128):
        for K in (2, 4, 8, 16):
            for TW in (64, 128, 256):
                if T * K > 1024: continue
                add("tiled_K", f"tiled K={K} T={T} TW={TW}", [EXE("cuda_sw"), NN, NN, ID, "tiled", T, K, TW], T=T, K=K, TW=TW)
    write_csv("cuda", rows)

def sec_hybrid():
    """D2: MPI+OpenMP hybrid vs pure MPI with the same number of cores (N=M=100000, B=64)."""
    log = Log("hybrid"); N = int(os.environ.get("MPI_N", "100000")); rows = []
    seq = bench(log, "seq", [EXE("seq"), N, N, ID]); ref = (seq["best"], seq["i"], seq["j"], seq["cs"])
    B = int(os.environ.get("MPI_B", "64"))
    for W, cfgs in ((6, [(6, 1), (3, 2), (2, 3), (1, 6)]), (12, [(12, 1), (6, 2), (4, 3), (2, 6), (1, 12)]), (20, [(20, 1), (10, 2), (5, 4), (4, 5), (2, 10), (1, 20)])):
        for (P, nt) in cfgs:
            exe = "mpi_wave" if nt == 1 else "mpi_hybrid"
            r = bench(log, f"W={W} {P}ranks x {nt}thr ({exe})", mpi(P, exe, N, N, ID, B), env={"OMP_NUM_THREADS": str(nt)}, cpus=W)
            assert (r["best"], r["i"], r["j"], r["cs"]) == ref, "hybrid mismatch"
            rows.append(dict(cores=W, ranks=P, threads=nt, version="pure MPI" if nt == 1 else "hybrid", time=r["time"], speedup_vs_seq=seq["time"] / r["time"]))
    write_csv("hybrid", rows)

def sec_cudaan():
    """Counter-free evidence for what limits the fastest CUDA kernel (see report); GCUPS vs problem size."""
    log = Log("cudaan"); rows = []
    cfg = os.environ.get("CUDA_BEST", "128 4 256").split()
    for tag, c in (("optimized", cfg), ("K1", os.environ.get("K1_BEST", "128 1 256").split())):
        for mode in ("info", "launch"):
            out, _ = run_once([EXE("cuda_sw"), 100000, 100000, ID, mode] + c)
            log.w(f"[{tag} {mode}] cfg={c}\n{out.strip()}")
    for n in (2000, 5000, 10000, 20000, 40000, 80000, 160000):
        for v, cmd in (("optimized", [EXE("cuda_sw"), n, n, ID, "tiled"] + cfg),):
            r = bench(log, f"size {v} N={n}", cmd)
            rows.append(dict(version=v, N=n, time=r["time"], gcups=n * n / r["time"] / 1e9))
    for n in (2000, 5000, 10000, 20000, 40000, 80000):
        r = bench(log, f"size naive N={n}", [EXE("cuda_sw"), n, n, ID, "naive"])
        rows.append(dict(version="naive", N=n, time=r["time"], gcups=n * n / r["time"] / 1e9))
    write_csv("cuda_size", rows)

def sec_mem():
    """Peak memory of every version (one run each); logs/mem.log, results/mem.csv."""
    sec_summary("mem", 1)

def sec_summary(name="summary", reps=None):
    log = Log(name); N = int(os.environ.get("SUM_N", "100000")); rows = []
    def add(v, cmd, env=None, cpus=1):
        r = bench(log, v, [str(c) for c in cmd], env=env, reps=reps, track_mem=True, cpus=cpus)
        rows.append(dict(version=v, N=N, time=r["time"], gcups=N * N / r["time"] / 1e9, peak_mem_mb=round(r["peak_mb"], 1), best=r["best"], i=r["i"], j=r["j"], cs=r["cs"]))
    om = dict(l.strip().split("=") for l in open("results/omp_meta.txt")) if os.path.exists("results/omp_meta.txt") else {"best_S": "256"}
    S = om["best_S"]
    add("sequential", [EXE("seq"), N, N, ID])
    add("OpenMP anti-diagonal (6 thr, P-cores)", [EXE("omp_diag"), N, N, ID], {"OMP_NUM_THREADS": "6"}, 6)
    add("OpenMP anti-diagonal (1 thr, SIMD)", [EXE("omp_diag"), N, N, ID], {"OMP_NUM_THREADS": "1"}, 1)
    add("OpenMP tiled (20 thr)", [EXE("omp_tile"), N, N, ID, S], {"OMP_NUM_THREADS": "20"}, 20)
    for P in (6, 14):
        add(f"MPI pipeline P={P}", mpi(P, "mpi_wave", N, N, ID, os.environ.get("MPI_B", 64)), None, P)
    add("CUDA naive", [EXE("cuda_sw"), N, N, ID, "naive"])
    add("CUDA tiled (K=1, best tile)", [EXE("cuda_sw"), N, N, ID, "tiled"] + os.environ.get("K1_BEST", "128 1 256").split())
    cfg = os.environ.get("CUDA_BEST", "128 4 256").split()
    add(f"CUDA optimized (T={cfg[0]},K={cfg[1]},TW={cfg[2]})", [EXE("cuda_sw"), N, N, ID, "tiled"] + cfg)
    ref = rows[0]
    for r in rows:
        r["speedup"] = round(ref["time"] / r["time"], 2)
        assert (r["best"], r["i"], r["j"], r["cs"]) == (ref["best"], ref["i"], ref["j"], ref["cs"]), "summary mismatch " + r["version"]
    if name == "mem": rows = [{k: r[k] for k in ("version", "N", "peak_mem_mb")} for r in rows]   # single runs: times are not used
    write_csv(name, rows)

def sec_skew():
    log = Log("skew"); rows = []
    for (n, m) in [(10, 10), (1000, 1000), (2000, 3000), (20000, 20000)]:
        for name, cmd in (("omp_skew", [EXE("omp_skew"), n, m, 0]), ("cuda_skew_naive", [EXE("cuda_skew"), n, m, 0, "naive"])):
            r = bench(log, f"{name} {n}x{m}", [str(c) for c in cmd], reps=1, cpus=6)
            rows.append(dict(N=n, M=m, version=name, best=r["best"], i=r["i"], j=r["j"], checksum=r["cs"]))
    N = int(os.environ.get("SKEW_N", "30000"))
    for t in (1, 4, 6, 12, 20):
        r = bench(log, f"omp_skew thr={t}", [EXE("omp_skew"), str(N), str(N), ID], env={"OMP_NUM_THREADS": str(t)}, cpus=t)
        rows.append(dict(N=N, M=N, version=f"omp_skew_thr{t}", best=r["best"], i=r["i"], j=r["j"], checksum=r["cs"], time=r["time"]))
    r = bench(log, "cuda_skew naive big", [EXE("cuda_skew"), str(N), str(N), ID, "naive"])
    rows.append(dict(N=N, M=N, version="cuda_skew_naive_big", best=r["best"], i=r["i"], j=r["j"], checksum=r["cs"], time=r["time"]))
    write_csv("skew", rows)

if __name__ == "__main__":
    secs = sys.argv[1:] or ["all"]
    if "all" in secs: secs = ["check", "omp", "pingpong", "mpi", "cuda", "cudaan", "summary", "mem", "skew"]
    for s in secs:
        print("== section", s, flush=True); t = time.time(); globals()["sec_" + s](); print(f"   done in {time.time()-t:.0f}s", flush=True)
