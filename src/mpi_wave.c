/* MPI pipelined wavefront. Columns are block-distributed over P ranks; rows are cut into
   block rows of height B. After a block row rank r sends the B values of its last column to
   rank r+1 (the corner value H[i0-1][c0-1] is the last element of the PREVIOUS message).
   usage: mpiexec -n P mpi_wave N M [k] [B]  */
#include <mpi.h>
#include <string.h>
#include "common.h"
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int r, P; MPI_Comm_rank(MPI_COMM_WORLD, &r); MPI_Comm_size(MPI_COMM_WORLD, &P);
    uint32_t N, M; Params p; parse_args(argc, argv, &N, &M, &p);
    uint32_t B = argc > 4 ? (uint32_t)atoi(argv[4]) : 256;
    /* column range of this rank: [c0, c1] (1-based, inclusive); block distribution */
    uint32_t base = M / P, rem = M % P;
    uint32_t w = base + ((uint32_t)r < rem ? 1 : 0);
    uint32_t c0 = (uint32_t)r * base + ((uint32_t)r < rem ? (uint32_t)r : rem) + 1;
    /* each rank generates only its part of B (and all of A, which is O(N) and needed row by row) */
    char *Bs = (char *)malloc(w + 2);
    for (uint32_t c = 0; c < w; c++) Bs[c] = seq_char(2 * p.seed + 1, c0 + c);
    char *A = gen_seq(2 * p.seed, N);
    int *row = (int *)calloc(w + 1, sizeof(int));          /* H[i-1][c0..c1] */
    int *inb = (int *)calloc(B + 1, sizeof(int)), *outb = (int *)calloc(B + 1, sizeof(int));
    int lbest = 0; uint32_t li = 1, lj = 1; uint32_t lcs = 0;
    const int mt = p.match, mm = p.mismatch, gp = p.gap;
    int corner = 0;                                        /* H[i0-1][c0-1] */
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    for (uint32_t i0 = 1; i0 <= N; i0 += B) {
        uint32_t h = (i0 + B - 1 <= N) ? B : N - i0 + 1;
        if (r > 0) MPI_Recv(inb, (int)h, MPI_INT, r - 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        else memset(inb, 0, h * sizeof(int));
        int diagl = corner;
        for (uint32_t k = 0; k < h; k++) {
            uint32_t i = i0 + k; char a = A[i];
            int left = inb[k], dg = diagl; diagl = left;
            for (uint32_t c = 0; c < w; c++) {
                int up = row[c];
                int v = dg + (a == Bs[c] ? mt : mm);
                int u = up + gp;   if (u > v) v = u;
                u = left + gp;     if (u > v) v = u;
                if (v < 0) v = 0;
                dg = up; row[c] = v; left = v; lcs += (uint32_t)v;
                if (v > lbest) { lbest = v; li = i; lj = c0 + c; }   /* strict >: first in this rank's row-major order */
            }
            outb[k] = left;
        }
        corner = inb[h - 1];                               /* H[i0+h-1][c0-1] becomes next corner */
        if (r < P - 1) MPI_Send(outb, (int)h, MPI_INT, r + 1, 0, MPI_COMM_WORLD);
    }
    MPI_Barrier(MPI_COMM_WORLD);
    double t1 = MPI_Wtime();
    /* Global result: checksum = sum mod 2^32 (MPI_UNSIGNED wraps); best = MPI_MAX over the
       64-bit key score<<40 | (2^40-1-pos). Larger score wins; for equal scores the smaller
       row-major position gives the larger key, i.e. exactly the required tie-break. */
    uint64_t lkey = make_key(lbest, li, lj, M);   /* score 0 -> cell (1,1): same as KEY_INIT */
    uint32_t gcs = 0; uint64_t gkey = 0;
    MPI_Reduce(&lcs, &gcs, 1, MPI_UNSIGNED, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&lkey, &gkey, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    double tl = t1 - t0, tm;
    MPI_Reduce(&tl, &tm, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (r == 0) print_result(gkey, gcs, tm, M);
    MPI_Finalize();
    return 0;
}
