#!/usr/bin/env python
"""Builds report.html. All result tables are filled from results/*.csv."""
import csv, os, math
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
rd = lambda n: list(csv.DictReader(open(f"results/{n}.csv")))
meta = lambda n: dict(l.strip().split("=") for l in open(f"results/{n}.txt"))
def table(head, rows, cap=""):
    h = "".join(f"<th>{x}</th>" for x in head)
    b = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in rows)
    return f'<div class="t">{f"<div class=cap>{cap}</div>" if cap else ""}<table><tr>{h}</tr>{b}</table></div>'
def fig(src, cap, w=100): return f'<div class="fig"><img src="plots/{src}" style="width:{w}%"><div class="cap">{cap}</div></div>'
V = {}
pct = lambda x: "0 %" if round(x) == 0 else f"{x:+.0f} %"
# --- OpenMP
o = rd("omp"); ts = float(o[0]["time"]); g = lambda v: [x for x in o if x["version"] == v]
d, t = g("diag"), g("tile")
V["omp"] = table(["Threads", "Anti-diagonal [s]", "Speedup", f"Tiled S={meta('omp_meta')['best_S']} [s]", "Speedup"],
    [[a["threads"], f"{float(a['time']):.3f}", f"{ts/float(a['time']):.2f}", f"{float(b['time']):.3f}", f"{ts/float(b['time']):.2f}"] for a, b in zip(d, t)],
    f"Table 3. OpenMP, N = M = 100 000. Speedup is relative to the sequential program ({ts:.3f} s).")
S = g("tile_Sstudy"); V["omps"] = table(["Tile edge S"] + [x["S"] for x in S], [["Time [s]"] + [f"{float(x['time']):.3f}" for x in S]], "Table 2. Tile size, 6 threads on the P-cores, N = M = 100 000.")
# --- MPI (same relative-error fit for n <= 256 KB as scripts/plots.py)
import numpy as np
p = rd("pingpong"); n = np.array([float(x["n"]) for x in p]); y = np.array([float(x["t"]) for x in p])
def fit(k): return np.linalg.lstsq(np.vstack([1 / y[k], n[k] / y[k]]).T, np.ones(k.sum()), rcond=None)[0]
aa, ba = fit(n > 0); al, be = fit(n <= 256 * 1024)
V["pp"] = table(["Fit range", "α [µs]", "β [ns/byte]", "Bandwidth [GB/s]"],
    [["all n (1 B to 16 MB)", f"{aa*1e6:.3f}", f"{ba*1e9:.3f}", f"{1/ba/1e9:.1f}"], ["n ≤ 256 KB (used in the model)", f"{al*1e6:.3f}", f"{be*1e9:.3f}", f"{1/be/1e9:.1f}"]], "Table 4. Fitted ping-pong constants.")
m = rd("mpi"); mm = meta("mpi_meta"); N = int(mm["N"]); tc = float(mm["t_c"])
mod = lambda B, P: (math.ceil(N / B) + P - 1) * (B * math.ceil(N / P) * tc + al + 4 * B * be)
bs = lambda P: math.sqrt(N * al / ((P - 1) * (N * tc / P + 4 * be)))
sw = {(int(x["P"]), int(x["B"])): float(x["time"]) for x in m if x["kind"] == "Bsweep"}
V["b4"], V["b6"] = f"{bs(4):.1f}", f"{bs(6):.1f}"
V["bsweep"] = table(["B", "P=4 measured [s]", "P=4 model [s]", "Error", "P=6 measured [s]", "P=6 model [s]", "Error"],
    [[B] + sum([[f"{sw[P,B]:.3f}", f"{mod(B,P):.3f}", pct(100*(mod(B,P)/sw[P,B]-1))] for P in (4, 6)], []) for B in sorted({b for _, b in sw})], "Table 5. Measured and predicted T(B), N = M = 100 000.")
st = [x for x in m if x["kind"] == "strong"]; wk = {x["P"]: float(x["time"]) for x in m if x["kind"] == "weak"}; s1 = float(st[0]["time"])
V["scal"] = table(["Ranks P", "Strong: time [s]", "Speedup vs sequential", "Speedup vs P = 1", "Efficiency", "Weak: time [s]", "Efficiency"],
    [[x["P"], f"{float(x['time']):.3f}", f"{float(mm['seq_time'])/float(x['time']):.2f}", f"{s1/float(x['time']):.2f}", f"{100*s1/float(x['time'])/int(x['P']):.0f} %"] + ([f"{wk[x['P']]:.3f}", f"{100*wk['1']/wk[x['P']]:.0f} %"] if x["P"] in wk else ["–", "–"]) for x in st],
    "Table 6. Scaling with B = 64. Strong: N = M = 100 000. Weak: N = 20 000, M = 20 000·P. Efficiency is relative to P = 1.")
# --- CUDA
c = rd("cuda"); G = lambda x: f"{float(x['gcups']):.1f}"
k1 = [x for x in c if x["kind"] == "tiled_K1"]
V["k1"] = table(["Rows T \\ columns TW", 32, 64, 128, 256], [[T] + [G(x) for x in k1 if x["T"] == str(T)] for T in (32, 64, 128, 256)], "Table 7. Tiled kernel with K = 1: GCUPS by tile size, N = M = 100 000.")
bk = [max((x for x in c if x["kind"].startswith("tiled") and x["K"] == str(K)), key=lambda x: float(x["gcups"])) for K in (1, 2, 4, 8, 16)]
V["kk"] = table(["Rows per thread K", "Best T", "Best TW", "Time [s]", "GCUPS"], [[x["K"], x["T"], x["TW"], f"{float(x['time']):.4f}", G(x)] for x in bk], "Table 8. Effect of K, best tile for each K, N = M = 100 000.")
z = rd("cuda_size"); sz = {(x["version"], x["N"]): f"{float(x['gcups']):.2f}" for x in z}; ns = [x["N"] for x in z if x["version"] == "optimized"]
V["size"] = table(["N = M"] + [f"{int(x):,}".replace(",", " ") for x in ns], [[v] + [sz.get((v, x), "–") for x in ns] for v in ("naive", "optimized")], "Table 9. GCUPS by problem size.")
# --- D3, D2, summary
k = [x for x in rd("skew") if x["time"]]; V["skew"] = table(["Version", "Time [s]", "GCUPS"], [[("CUDA, one launch per wavefront" if "cuda" in x["version"] else "OpenMP, " + x['version'].split('thr')[1] + (" thread" if x['version'].endswith("thr1") else " threads")), f"{float(x['time']):.3f}", f"{int(x['N'])**2/float(x['time'])/1e9:.2f}"] for x in k], "Table 10. D3, N = M = 30 000.")
h = rd("hybrid"); pure = {x["cores"]: float(x["time"]) for x in h if x["threads"] == "1"}
V["hyb"] = table(["Cores", "Ranks × threads", "Time [s]", "Compared with pure MPI"], [[x["cores"], f"{x['ranks']} × {x['threads']}" + (" (pure MPI)" if x["threads"] == "1" else ""), f"{float(x['time']):.3f}", "–" if x["threads"] == "1" else f"{100*(float(x['time'])/pure[x['cores']]-1):+.0f} %"] for x in h], "Table 11. D2, N = M = 100 000, B = 64.")
nm = ["Sequential, 1 P-core", "OpenMP anti-diagonal, 6 threads", "OpenMP anti-diagonal, 1 thread (SIMD)", "OpenMP tiled, 20 threads", "MPI pipeline, 6 ranks", "MPI pipeline, 14 ranks", "CUDA naive", "CUDA tiled, K = 1", "CUDA optimized, K = 4"]
q = rd("summary"); mem = {x["version"]: x["peak_mem_mb"] for x in rd("mem")}; assert len(q) == len(nm) == len(mem)
V["sum"] = table(["Version", "Time [s]", "GCUPS", "Speedup", "Peak memory [MB]"], [[a, f"{float(x['time']):.3f}", f"{float(x['gcups']):.2f}", f"{float(x['speedup']):.1f}×", mem[x["version"]]] for a, x in zip(nm, q)], "Table 1. All versions at N = M = 100 000 (10<sup>10</sup> cells), k = 0. Memory is host memory, summed over all processes.")
V["f1"] = fig("1_openmp_speedup.png", "Figure 1. OpenMP speedup.", 58)
V["f2"] = fig("2_pingpong.png", "Figure 2. Ping-pong time with the fitted lines.", 58)
V["f3"] = fig("3_mpi_model.png", "Figure 3. Predicted and measured T(B).", 88)
V["f4"] = fig("4_mpi_scaling.png", "Figure 4. Strong and weak scaling.", 86)
V["f5"] = fig("5_cuda_gcups.png", "Figure 5. Left: the three kernels. Middle: tile size for K = 1. Right: several rows per thread.")
s = open("scripts/report_template.html", encoding="utf-8").read()
for a, b in V.items():
    assert "{{" + a + "}}" in s, a
    s = s.replace("{{" + a + "}}", b)
assert "{{" not in s
open("report.html", "w", encoding="utf-8").write(s)
