/* OpenMP anti-diagonal wavefront. Three rotating diagonal buffers indexed by row i.
   Compile with -DSKEW for the D3 variant (extra dependency H[i-1][j+1]+gap, wavefront t = 2i+j).
   Each thread takes a contiguous chunk of the diagonal (manual static split, chunk rounded to 16
   cells to avoid false sharing); the cell loop is SIMD (B is stored reversed so that B[j], j=d-i,
   is read with unit stride). One barrier per diagonal. best/position are found in a second, rarely
   executed pass over the chunk, only if the chunk maximum can beat the thread's best. */
#include <omp.h>
#include <string.h>
#include "common.h"

int main(int argc, char **argv) {
    uint32_t N, M; Params p; parse_args(argc, argv, &N, &M, &p);
    char *A = gen_seq(2 * p.seed, N), *B = gen_seq(2 * p.seed + 1, M);
    char *Br = (char *)malloc(M + 2);          /* Br[M+1-j] = B[j] */
    for (uint32_t j = 1; j <= M; j++) Br[M + 1 - j] = B[j];
#ifndef SKEW
    const int NB = 3, OFF = 1;
#else
    const int NB = 4, OFF = 3;
#endif
    int *raw[4], *buf[4];
    for (int k = 0; k < NB; k++) { raw[k] = (int *)calloc(N + 8, sizeof(int)); buf[k] = raw[k] + OFF; }
    uint64_t gkey = KEY_INIT; uint32_t gcs = 0;
    const int mt = p.match, mm = p.mismatch, gp = p.gap;
#ifndef SKEW
    const int64_t tend = (int64_t)N + M, tstart = 2;
#else
    const int64_t tend = 2 * (int64_t)N + M, tstart = 3;
#endif
    double t0 = omp_get_wtime();
    #pragma omp parallel
    {
        const int tid = omp_get_thread_num(), nth = omp_get_num_threads();
        uint64_t lkey = KEY_INIT; int lbs = 0; uint32_t lcs = 0;
        for (int64_t d = tstart; d <= tend; d++) {
#ifndef SKEW
            int *cur = buf[d % 3], *p1 = buf[(d + 2) % 3], *p2 = buf[(d + 1) % 3];
            int64_t lo = (d > (int64_t)M + 1) ? d - M : 1, hi = (d - 1 < (int64_t)N) ? d - 1 : N;
#else
            int *cur = buf[d & 3], *p1 = buf[(d - 1) & 3], *p2 = buf[(d - 2) & 3], *p3 = buf[(d - 3) & 3];
            int64_t lo = (d - (int64_t)M <= 0) ? 1 : (d - (int64_t)M + 1) / 2; if (lo < 1) lo = 1;
            int64_t hi = (d - 1) / 2; if (hi > (int64_t)N) hi = N;
#endif
            int64_t len = hi - lo + 1;
            int64_t chunk = ((len + nth - 1) / nth + 15) & ~(int64_t)15;
            int64_t a = lo + (int64_t)tid * chunk, b = a + chunk - 1; if (b > hi) b = hi;
            int hmax = 0;
            if (a <= b) {
                /* index of Br for cell i: M+1-j. Non-skew j = d-i ; skew j = d-2i (stride 2, no SIMD gain) */
#ifndef SKEW
                const char *bp = Br + (M + 1 - d);          /* Br[M+1-d+i] = B[d-i] */
                #pragma omp simd reduction(+:lcs) reduction(max:hmax)
                for (int64_t i = a; i <= b; i++) {
                    int h = p2[i - 1] + (A[i] == bp[i] ? mt : mm);
                    int u = p1[i - 1] + gp; h = u > h ? u : h;
                    u = p1[i] + gp;         h = u > h ? u : h;
                    h = h < 0 ? 0 : h;
                    cur[i] = h; lcs += (uint32_t)h; hmax = h > hmax ? h : hmax;
                }
#else
                #pragma omp simd reduction(+:lcs) reduction(max:hmax)
                for (int64_t i = a; i <= b; i++) {
                    int64_t j = d - 2 * i;
                    int h = p3[i - 1] + (A[i] == B[j] ? mt : mm);
                    int u = p2[i - 1] + gp; h = u > h ? u : h;
                    u = p1[i] + gp;         h = u > h ? u : h;
                    u = p1[i - 1] + gp;     h = u > h ? u : h;
                    h = h < 0 ? 0 : h;
                    cur[i] = h; lcs += (uint32_t)h; hmax = h > hmax ? h : hmax;
                }
#endif
                if (hmax >= lbs && hmax > 0) {              /* rare: chunk may contain a new best or a tie */
                    for (int64_t i = a; i <= b; i++) if (cur[i] >= lbs && cur[i] > 0) {
#ifndef SKEW
                        uint32_t j = (uint32_t)(d - i);
#else
                        uint32_t j = (uint32_t)(d - 2 * i);
#endif
                        uint64_t k = make_key(cur[i], (uint32_t)i, j, M); if (k > lkey) { lkey = k; lbs = cur[i]; }
                    }
                }
            }
            /* zero margins just outside the diagonal (boundary values for later diagonals) */
            if (tid == 0) {
#ifndef SKEW
                cur[hi + 1] = 0;
#else
                cur[hi + 1] = 0; cur[hi + 2] = 0; cur[lo - 1] = 0; cur[lo - 2] = 0;
#endif
            }
            #pragma omp barrier
        }
        #pragma omp critical
        { gcs += lcs; if (lkey > gkey) gkey = lkey; }
    }
    double t1 = omp_get_wtime();
    print_result(gkey, gcs, t1 - t0, M);
    return 0;
}
