/* OpenMP tiled wavefront: tiles of S x S cells, one thread per tile, wavefront over tile diagonals.
   usage: omp_tile N M [k] [S]   (S = tile edge, default 256)
   Borders: rowB[j] = H[last row of the tile row][j], colB[i] = H[i][last col of the tile col],
   corner[ti] = H[i0-1][j0-1] handed over through a per-tile-row slot (see report). O(N+M) memory. */
#include <omp.h>
#include <string.h>
#include "common.h"
int main(int argc, char **argv) {
    uint32_t N, M; Params p; parse_args(argc, argv, &N, &M, &p);
    uint32_t S = argc > 4 ? (uint32_t)atoi(argv[4]) : 256;
    char *A = gen_seq(2 * p.seed, N), *B = gen_seq(2 * p.seed + 1, M);
    int *rowB = (int *)calloc(M + 2, sizeof(int)), *colB = (int *)calloc(N + 2, sizeof(int));
    uint32_t nTi = (N + S - 1) / S, nTj = (M + S - 1) / S;
    int *corner = (int *)calloc(nTi + 1, sizeof(int));
    uint64_t gkey = KEY_INIT; uint32_t gcs = 0;
    const int mt = p.match, mm = p.mismatch, gp = p.gap;
    double t0 = omp_get_wtime();
    #pragma omp parallel
    {
        int *row = (int *)malloc((S + 1) * sizeof(int));
        uint64_t lkey = KEY_INIT; uint32_t lcs = 0;
        for (uint32_t td = 0; td < nTi + nTj - 1; td++) {
            uint32_t tlo = td >= nTj ? td - nTj + 1 : 0, thi = td < nTi ? td : nTi - 1;
            #pragma omp for schedule(dynamic, 1)
            for (uint32_t ti = tlo; ti <= thi; ti++) {
                uint32_t tj = td - ti;
                uint32_t i0 = ti * S + 1, j0 = tj * S + 1;
                uint32_t i1 = i0 + S - 1; if (i1 > N) i1 = N;
                uint32_t j1 = j0 + S - 1; if (j1 > M) j1 = M;
                uint32_t w = j1 - j0 + 1;
                int diagc = corner[ti];            /* H[i0-1][j0-1] */
                corner[ti] = rowB[j1];             /* = H[i0-1][j1], the corner of tile (ti,tj+1) */
                memcpy(row, rowB + j0, w * sizeof(int));   /* H[i0-1][j0..j1] */
                int diagl = diagc; int tb = 0; uint32_t ti_ = i0, tj_ = j0;
                for (uint32_t i = i0; i <= i1; i++) {
                    char a = A[i]; int left = colB[i]; int dg = diagl; diagl = left;
                    for (uint32_t c = 0; c < w; c++) {
                        int up = row[c];
                        int h = dg + (a == B[j0 + c] ? mt : mm);
                        int u = up + gp;   if (u > h) h = u;
                        u = left + gp;     if (u > h) h = u;
                        if (h < 0) h = 0;
                        dg = up; row[c] = h; left = h; lcs += (uint32_t)h;
                        if (h > tb) { tb = h; ti_ = i; tj_ = j0 + c; }   /* strict >: first in tile's row-major order */
                    }
                    colB[i] = left;
                }
                memcpy(rowB + j0, row, w * sizeof(int));
                { uint64_t k = make_key(tb, ti_, tj_, M); if (k > lkey) lkey = k; }   /* tiles arrive in any order: full key compare */
            }
        }
        #pragma omp critical
        { gcs += lcs; if (lkey > gkey) gkey = lkey; }
        free(row);
    }
    double t1 = omp_get_wtime();
    print_result(gkey, gcs, t1 - t0, M);
    return 0;
}
