/* Sequential baseline: row by row, two row buffers, O(M) memory. */
#include <omp.h>
#include <string.h>
#include "common.h"
int main(int argc, char **argv) {
    uint32_t N, M; Params p; parse_args(argc, argv, &N, &M, &p);
    char *A = gen_seq(2 * p.seed, N), *B = gen_seq(2 * p.seed + 1, M);
    int *prev = (int *)calloc(M + 1, sizeof(int)), *cur = (int *)calloc(M + 1, sizeof(int));
    uint32_t cs = 0; int best = 0; uint32_t bi = 1, bj = 1;
    double t0 = omp_get_wtime();
    for (uint32_t i = 1; i <= N; i++) {
        char a = A[i]; cur[0] = 0; int left = 0;
        for (uint32_t j = 1; j <= M; j++) {
            int h = prev[j - 1] + (a == B[j] ? p.match : p.mismatch);
            int u = prev[j] + p.gap; if (u > h) h = u;
            u = left + p.gap;        if (u > h) h = u;
            if (h < 0) h = 0;
            cur[j] = left = h; cs += (uint32_t)h;
            if (h > best) { best = h; bi = i; bj = j; }   /* strict > : first in row-major order */
        }
        int *t = prev; prev = cur; cur = t;
    }
    double t1 = omp_get_wtime();
    print_result(make_key(best, bi, bj, M), cs, t1 - t0, M);
    return 0;
}
