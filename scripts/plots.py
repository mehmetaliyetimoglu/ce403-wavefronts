#!/usr/bin/env python
"""Reads results/*.csv, writes plots/*.png and results/model.txt (fit + model constants)."""
import os, sys, csv, math
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
os.makedirs("plots", exist_ok=True)
def rd(n):
    with open(f"results/{n}.csv") as f: return list(csv.DictReader(f))
def meta(n): return dict(l.strip().split("=") for l in open(f"results/{n}.txt"))
out = open("results/model.txt", "w")
def say(s): print(s); out.write(s + "\n")

# (1) OpenMP speedup
if os.path.exists("results/omp.csv"):
    rows = rd("omp"); m = meta("omp_meta"); ts = float(m["seq_time"])
    plt.figure(figsize=(6, 4.2))
    for v, lab in (("diag", "anti-diagonal"), ("tile", f"tiled (S={m['best_S']})")):
        r = sorted([x for x in rows if x["version"] == v], key=lambda x: int(x["threads"]))
        plt.plot([int(x["threads"]) for x in r], [ts / float(x["time"]) for x in r], "o-", label=lab)
        say(f"OpenMP {v}: " + ", ".join(f"{x['threads']}thr={ts/float(x['time']):.2f}x" for x in r))
    th = [1, 2, 4, 6, 8, 12, 14, 20]; plt.plot(th, th, "k--", lw=.8, label="ideal")
    plt.xlabel("threads"); plt.ylabel(f"speedup vs sequential (N=M={m['N']})"); plt.legend(); plt.grid(alpha=.3)
    plt.title("OpenMP speedup"); plt.tight_layout(); plt.savefig("plots/1_openmp_speedup.png", dpi=150); plt.close()
    r = sorted([x for x in rows if x["version"] == "tile_Sstudy"], key=lambda x: int(x["S"]))
    plt.figure(figsize=(5.5, 3.8)); plt.semilogx([int(x["S"]) for x in r], [float(x["time"]) for x in r], "o-", base=2)
    plt.xlabel("tile edge S (cells)"); plt.ylabel("time [s] (6 threads, P-cores)"); plt.grid(alpha=.3); plt.title("OpenMP tile size")
    plt.tight_layout(); plt.savefig("plots/1b_openmp_tilesize.png", dpi=150); plt.close()

# (2) ping-pong + fit
alpha = beta = None
if os.path.exists("results/pingpong.csv"):
    r = rd("pingpong"); n = np.array([float(x["n"]) for x in r]); t = np.array([float(x["t"]) for x in r])
    def wfit(mask):   # relative-error (weights 1/T) least squares for T = a + b n
        A = np.vstack([np.ones(mask.sum()), n[mask]]).T / t[mask][:, None]
        return np.linalg.lstsq(A, t[mask] / t[mask], rcond=None)[0]
    a_all, b_all = wfit(n > 0); a_s, b_s = wfit(n <= 256 * 1024)
    say(f"ping-pong fit, all n:     alpha={a_all*1e6:.3f} us  beta={b_all*1e9:.4f} ns/B  (bandwidth {1/b_all/1e9:.2f} GB/s)")
    say(f"ping-pong fit, n<=256KB:  alpha={a_s*1e6:.3f} us  beta={b_s*1e9:.4f} ns/B  (bandwidth {1/b_s/1e9:.2f} GB/s)")
    alpha, beta = a_s, b_s
    plt.figure(figsize=(6, 4.2)); plt.loglog(n, t, "o", ms=4, label="measured (median of 5)")
    nn = np.logspace(0, math.log10(n.max()), 200)
    plt.loglog(nn, a_all + b_all * nn, "-", label=f"fit all n: α={a_all*1e6:.2f} µs, β={b_all*1e9:.3f} ns/B")
    plt.loglog(nn, a_s + b_s * nn, "--", label=f"fit n≤256 KB: α={a_s*1e6:.2f} µs, β={b_s*1e9:.3f} ns/B")
    plt.xlabel("message size n [bytes]"); plt.ylabel("one-way time T(n) [s]"); plt.legend(fontsize=8); plt.grid(alpha=.3, which="both")
    plt.title("MPI ping-pong (2 ranks, same node, MS-MPI shared memory)"); plt.tight_layout(); plt.savefig("plots/2_pingpong.png", dpi=150); plt.close()

# (3)(4) MPI
if os.path.exists("results/mpi.csv"):
    rows = rd("mpi"); m = meta("mpi_meta"); N = int(m["N"]); tc = float(m["t_c"]); ts = float(m["seq_time"])
    say(f"t_c (sequential, N=M={N}) = {tc*1e9:.3f} ns/cell, GCUPS_seq = {1/tc/1e9:.3f}")
    def model(Bv, P, N, M):
        w = math.ceil(M / P); nb = math.ceil(N / Bv)
        return (nb + P - 1) * (Bv * w * tc + alpha + 4 * Bv * beta)
    def bstar(P, N, M):
        return math.sqrt(N * alpha / ((P - 1) * (M * tc / P + 4 * beta)))
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for ax, P in zip(axs, (4, 6)):
        r = sorted([x for x in rows if x["kind"] == "Bsweep" and int(x["P"]) == P], key=lambda x: int(x["B"]))
        Bv = np.array([int(x["B"]) for x in r]); tm = np.array([float(x["time"]) for x in r])
        ax.loglog(Bv, tm, "o-", label="measured"); ax.loglog(Bv, [model(b, P, N, N) for b in Bv], "s--", label="model T(B)")
        bs = bstar(P, N, N); ax.axvline(bs, color="gray", ls=":", label=f"B*={bs:.0f}")
        ax.set_title(f"P={P}, N=M={N}"); ax.set_xlabel("block height B"); ax.set_ylabel("time [s]"); ax.legend(); ax.grid(alpha=.3, which="both")
        say(f"P={P}: B*(model)={bs:.1f};  measured best B={Bv[tm.argmin()]} (T={tm.min():.3f}s); model at measured best B: {model(Bv[tm.argmin()],P,N,N):.3f}s")
        say("   B: " + ", ".join(f"{b}: meas {t_:.3f}/model {model(b,P,N,N):.3f}" for b, t_ in zip(Bv, tm)))
    plt.tight_layout(); plt.savefig("plots/3_mpi_model.png", dpi=150); plt.close()
    s = sorted([x for x in rows if x["kind"] == "strong"], key=lambda x: int(x["P"]))
    wk = sorted([x for x in rows if x["kind"] == "weak"], key=lambda x: int(x["P"]))
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    P = [int(x["P"]) for x in s]; T = [float(x["time"]) for x in s]
    axs[0].plot(P, [ts / t for t in T], "o-", label="speedup vs sequential"); axs[0].plot(P, [T[0] / t for t in T], "s-", label="speedup vs P=1")
    axs[0].plot(P, P, "k--", lw=.8, label="ideal"); axs[0].set_xlabel("ranks P"); axs[0].set_ylabel("speedup"); axs[0].set_title(f"strong scaling N=M={N}"); axs[0].legend(); axs[0].grid(alpha=.3)
    for p_, t_ in zip(P, T): say(f"strong P={p_}: T={t_:.3f}s speedup(vs P=1)={T[0]/t_:.2f} eff={T[0]/t_/p_:.2f} speedup(vs seq)={ts/t_:.2f}")
    Pw = [int(x["P"]) for x in wk]; Tw = [float(x["time"]) for x in wk]
    axs[1].plot(Pw, [Tw[0] / t for t in Tw], "o-", label="weak efficiency T(1)/T(P)"); axs[1].axhline(1, color="k", ls="--", lw=.8)
    axs[1].set_xlabel("ranks P"); axs[1].set_ylabel("efficiency"); axs[1].set_ylim(0, 1.2); axs[1].set_title("weak scaling (N=20000, M=20000·P)"); axs[1].grid(alpha=.3)
    ax2 = axs[1].twinx(); ax2.plot(Pw, Tw, "s:", color="C1"); ax2.set_ylabel("time [s]", color="C1")
    for p_, t_ in zip(Pw, Tw): say(f"weak P={p_}: T={t_:.3f}s eff={Tw[0]/t_:.2f}")
    plt.tight_layout(); plt.savefig("plots/4_mpi_scaling.png", dpi=150); plt.close()

# (5) CUDA
if os.path.exists("results/cuda.csv"):
    rows = rd("cuda"); NN = int(rows[0]["N"])
    naive = [x for x in rows if x["kind"] == "naive"][0]
    k1 = [x for x in rows if x["kind"] == "tiled_K1"]; kk = [x for x in rows if x["kind"] == "tiled_K"]
    bk1 = max(k1, key=lambda x: float(x["gcups"])); bkk = max(kk, key=lambda x: float(x["gcups"]))
    say(f"CUDA N=M={NN}: naive {float(naive['gcups']):.2f} GCUPS; best tiled K=1: {bk1['label']} {float(bk1['gcups']):.2f}; best K>1: {bkk['label']} {float(bkk['gcups']):.2f}")
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    axs[0].bar(["naive", "tiled\n(K=1)", "optimized\n(K>1)"], [float(naive["gcups"]), float(bk1["gcups"]), float(bkk["gcups"])], color=["C3", "C0", "C2"])
    for i_, v in enumerate([float(naive["gcups"]), float(bk1["gcups"]), float(bkk["gcups"])]): axs[0].text(i_, v, f"{v:.1f}", ha="center", va="bottom")
    axs[0].set_ylabel("GCUPS"); axs[0].set_title(f"CUDA RTX 4070 Laptop, N=M={NN}")
    for T in sorted({int(x["T"]) for x in k1}):
        r = sorted([x for x in k1 if int(x["T"]) == T], key=lambda x: int(x["TW"]))
        axs[1].plot([int(x["TW"]) for x in r], [float(x["gcups"]) for x in r], "o-", label=f"T={T} rows")
    axs[1].set_xscale("log", base=2); axs[1].set_xlabel("tile width TW"); axs[1].set_ylabel("GCUPS"); axs[1].set_title("tiled K=1: tile size"); axs[1].legend(); axs[1].grid(alpha=.3)
    for K in sorted({int(x["K"]) for x in kk}):
        r = [x for x in kk if int(x["K"]) == K]; b = {}
        for x in r:
            tw = int(x["TW"]); b[(int(x["T"]), tw)] = float(x["gcups"])
        best_by_th = {}
        for (T, tw), g in b.items(): best_by_th.setdefault(T * K, 0); best_by_th[T * K] = max(best_by_th[T * K], g)
        xs = sorted(best_by_th); axs[2].plot(xs, [best_by_th[x] for x in xs], "o-", label=f"K={K}")
    axs[2].set_xscale("log", base=2); axs[2].set_xlabel("tile height TH = T·K"); axs[2].set_ylabel("GCUPS (best TW)"); axs[2].set_title("several cells per thread"); axs[2].legend(); axs[2].grid(alpha=.3)
    plt.tight_layout(); plt.savefig("plots/5_cuda_gcups.png", dpi=150); plt.close()
    open("results/cuda_best.txt", "w").write(f"CUDA_BEST={bkk['T']} {bkk['K']} {bkk['TW']}\nK1_BEST={bk1['T']} 1 {bk1['TW']}\n")

# (6) summary table
if os.path.exists("results/summary.csv"):
    rows = rd("summary")
    with open("results/summary.md", "w") as f:
        f.write(f"| Version | time [s] | GCUPS | speedup vs seq | peak RSS [MB] |\n|---|---|---|---|---|\n")
        for x in rows: f.write(f"| {x['version']} | {float(x['time']):.3f} | {float(x['gcups']):.2f} | {x['speedup']}x | {x['peak_mem_mb']} |\n")
    say(open("results/summary.md").read())
    fig, ax = plt.subplots(figsize=(9, 3 + .3 * len(rows))); ax.axis("off")
    tb = ax.table(cellText=[[x["version"], f"{float(x['time']):.3f}", f"{float(x['gcups']):.2f}", f"{x['speedup']}x"] for x in rows],
                  colLabels=["Version", "time [s]", "GCUPS", "speedup"], loc="center"); tb.auto_set_font_size(False); tb.set_fontsize(9); tb.scale(1, 1.4)
    plt.title(f"Summary, N=M={rows[0]['N']}"); plt.tight_layout(); plt.savefig("plots/6_summary_table.png", dpi=150); plt.close()
out.close()
