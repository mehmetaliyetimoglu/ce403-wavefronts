/* D2: MPI + OpenMP hybrid. Same column decomposition over ranks as mpi_wave.c; inside a rank the
   columns are split again over the OpenMP threads, which form a second, shared-memory pipeline:
   thread t waits (spin on an atomic row counter) until thread t-1 has finished the current block
   of B rows, reads its right-border column from shared memory and so on. Thread 0 receives the
   border from rank r-1 (MPI), the last thread sends to rank r+1 (MPI_THREAD_MULTIPLE).
   usage: OMP_NUM_THREADS=nt mpiexec -n P mpi_hybrid N M [k] [B] */
#include <mpi.h>
#include <omp.h>
#include <string.h>
#include "common.h"
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define PAUSE() _mm_pause()
#else
#define PAUSE()
#endif
int main(int argc, char **argv) {
    int prov; MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &prov);
    if (prov < MPI_THREAD_MULTIPLE) { fprintf(stderr, "MPI_THREAD_MULTIPLE not available\n"); MPI_Abort(MPI_COMM_WORLD, 1); }
    int r, P; MPI_Comm_rank(MPI_COMM_WORLD, &r); MPI_Comm_size(MPI_COMM_WORLD, &P);
    uint32_t N, M; Params p; parse_args(argc, argv, &N, &M, &p);
    uint32_t B = argc > 4 ? (uint32_t)atoi(argv[4]) : 64;
    const int nt = omp_get_max_threads();
    uint32_t base = M / P, rem = M % P;
    uint32_t w = base + ((uint32_t)r < rem ? 1 : 0);
    uint32_t c0 = (uint32_t)r * base + ((uint32_t)r < rem ? (uint32_t)r : rem) + 1;
    char *Bs = (char *)malloc(w + 2);
    for (uint32_t c = 0; c < w; c++) Bs[c] = seq_char(2 * p.seed + 1, c0 + c);
    char *A = gen_seq(2 * p.seed, N);
    /* bnd[t] (t=0..nt): left input column of thread t / right output column of thread t-1, rows 1..N */
    int **bnd = (int **)malloc((nt + 1) * sizeof(int *));
    for (int t = 0; t <= nt; t++) bnd[t] = (int *)calloc(N + 2, sizeof(int));
    volatile int *prog = (volatile int *)calloc((nt + 1) * 16, sizeof(int));   /* padded progress counters */
    uint64_t *lkeys = (uint64_t *)malloc(nt * sizeof(uint64_t)); uint32_t *lcss = (uint32_t *)calloc(nt, sizeof(uint32_t));
    const int mt = p.match, mm = p.mismatch, gp = p.gap;
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    #pragma omp parallel num_threads(nt)
    {
        int t = omp_get_thread_num();
        uint32_t tb = w / nt, tr = w % nt;
        uint32_t tw = tb + ((uint32_t)t < tr ? 1 : 0);
        uint32_t tc0 = (uint32_t)t * tb + ((uint32_t)t < tr ? (uint32_t)t : tr);   /* 0-based offset inside the rank */
        int *row = (int *)calloc(tw + 1, sizeof(int));
        int *in = bnd[t], *out = bnd[t + 1];
        int lbest = 0; uint32_t li = 1, lj = 1, lcs = 0; int corner = 0;
        for (uint32_t i0 = 1; i0 <= N; i0 += B) {
            uint32_t h = (i0 + B - 1 <= N) ? B : N - i0 + 1, i1 = i0 + h - 1;
            if (t == 0) {
                if (r > 0) MPI_Recv(in + i0, (int)h, MPI_INT, r - 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                /* r == 0: in[] stays zero */
            } else {
                while (__atomic_load_n(&prog[(t - 1) * 16], __ATOMIC_ACQUIRE) < (int)i1) PAUSE();
            }
            int diagl = corner;
            for (uint32_t k = 0; k < h; k++) {
                uint32_t i = i0 + k; char a = A[i];
                int left = in[i], dg = diagl; diagl = left;
                for (uint32_t c = 0; c < tw; c++) {
                    int up = row[c];
                    int v = dg + (a == Bs[tc0 + c] ? mt : mm);
                    int u = up + gp;   if (u > v) v = u;
                    u = left + gp;     if (u > v) v = u;
                    if (v < 0) v = 0;
                    dg = up; row[c] = v; left = v; lcs += (uint32_t)v;
                    if (v > lbest) { lbest = v; li = i; lj = c0 + tc0 + c; }
                }
                out[i] = left;
            }
            corner = in[i1];
            __atomic_store_n(&prog[t * 16], (int)i1, __ATOMIC_RELEASE);
            if (t == nt - 1 && r < P - 1) MPI_Send(out + i0, (int)h, MPI_INT, r + 1, 0, MPI_COMM_WORLD);
        }
        lkeys[t] = make_key(lbest, li, lj, M); lcss[t] = lcs;
        free(row);
    }
    MPI_Barrier(MPI_COMM_WORLD);
    double t1 = MPI_Wtime();
    uint64_t lkey = 0; uint32_t lcs = 0;
    for (int t = 0; t < nt; t++) { if (lkeys[t] > lkey) lkey = lkeys[t]; lcs += lcss[t]; }
    uint32_t gcs = 0; uint64_t gkey = 0;
    MPI_Reduce(&lcs, &gcs, 1, MPI_UNSIGNED, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&lkey, &gkey, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    double tl = t1 - t0, tm;
    MPI_Reduce(&tl, &tm, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (r == 0) print_result(gkey, gcs, tm, M);
    MPI_Finalize();
    return 0;
}
