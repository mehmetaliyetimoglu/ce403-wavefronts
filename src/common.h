/* Shared definitions for the CE-403 term project (Smith-Waterman wavefront).
   Usage of every program:  prog N M [k]   (k = personal ID, default 0 -> seed 17) */
#ifndef SW_COMMON_H
#define SW_COMMON_H
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

HD static inline uint32_t fmix32(uint32_t x) {
    x ^= x >> 16; x *= 0x85EBCA6Bu;
    x ^= x >> 13; x *= 0xC2B2AE35u;
    x ^= x >> 16; return x;
}
HD static inline char seq_char(uint32_t sid, uint32_t k) {
    return "ACGT"[fmix32(sid ^ (k * 0x9E3779B9u)) >> 30];
}

typedef struct { int match, mismatch, gap; uint32_t seed; int k; } Params;

static inline Params get_params(int k) {
    static const int mt[8] = {2, 3, 2, 3, 2, 3, 2, 3};
    static const int mm[8] = {-3, -3, -2, -4, -4, -3, -3, -4};
    static const int gp[8] = {-4, -5, -4, -5, -3, -6, -5, -6};
    Params p; p.k = k; p.match = mt[k & 7]; p.mismatch = mm[k & 7]; p.gap = gp[k & 7];
    p.seed = 1000u * (uint32_t)k + 17u;
    return p;
}

/* Tie-break-safe result key:  larger key == better.
   key = score << 40 | (2^40-1 - pos),  pos = (i-1)*M + (j-1)  (row-major index).
   For equal scores the SMALLER row-major position gives the LARGER key, so a plain
   max over keys (MPI_MAX / atomicMax / omp max) yields the first cell in row-major order. */
#define POSBITS 40
#define POSMASK ((((uint64_t)1) << POSBITS) - 1)
HD static inline uint64_t make_key(int score, uint32_t i, uint32_t j, uint32_t M) {
    uint64_t pos = (uint64_t)(i - 1) * M + (j - 1);
    return ((uint64_t)(uint32_t)score << POSBITS) | (POSMASK - pos);
}
#define KEY_INIT ((uint64_t)POSMASK) /* score 0 at cell (1,1) */

static inline void print_result(uint64_t key, uint32_t checksum, double t, uint32_t M) {
    uint64_t pos = POSMASK - (key & POSMASK);
    printf("best=%d i=%llu j=%llu checksum=%u time=%.6f\n", (int)(key >> POSBITS),
           (unsigned long long)(pos / M + 1), (unsigned long long)(pos % M + 1), checksum, t);
    fflush(stdout);
}

static inline void parse_args(int argc, char **argv, uint32_t *N, uint32_t *M, Params *p) {
    if (argc < 3) { fprintf(stderr, "usage: %s N M [k]\n", argv[0]); exit(1); }
    *N = (uint32_t)strtoul(argv[1], 0, 10); *M = (uint32_t)strtoul(argv[2], 0, 10);
    *p = get_params(argc > 3 ? atoi(argv[3]) : 0);
}
/* A[1..N] and B[1..M] (index 0 unused). */
static inline char *gen_seq(uint32_t sid, uint32_t n) {
    char *s = (char *)malloc((size_t)n + 2);
    s[0] = 'X';
    for (uint32_t k = 1; k <= n; k++) s[k] = seq_char(sid, k);
    return s;
}
#endif
