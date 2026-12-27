/* CUDA Smith-Waterman wavefront.
   usage: cuda_sw N M [k] [mode] [T] [K] [TW]
     mode = naive : one launch per anti-diagonal, one thread per cell, diagonals in global memory
     mode = tiled : one block per tile, one launch per tile-diagonal, T threads, each thread owns K
                    consecutive rows (tile = T*K rows x TW columns); K=1 is the plain tiled kernel,
                    K>1 is the "several cells per thread" optimisation.
   Compile with -DSKEW for the D3 variant (naive schedule t = 2i+j only). */
#include <cuda_runtime.h>
#include <string.h>
#include "common.h"
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(2);} } while (0)

typedef unsigned long long ull;

__global__ void gen_kernel(char *s, uint32_t sid, uint32_t n) {
    uint32_t k = blockIdx.x * blockDim.x + threadIdx.x + 1;
    if (k <= n) s[k] = seq_char(sid, k);
}
/* warp + block reduction of (checksum, key) then one atomic per block */
__device__ __forceinline__ void block_reduce_commit(uint32_t cs, ull key, uint32_t *gcs, ull *gkey) {
    for (int o = 16; o > 0; o >>= 1) {
        cs += __shfl_down_sync(0xffffffffu, cs, o);
        ull k2 = __shfl_down_sync(0xffffffffu, key, o); if (k2 > key) key = k2;
    }
    __shared__ uint32_t scs[32]; __shared__ ull skey[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    __syncthreads();
    if (lane == 0) { scs[wid] = cs; skey[wid] = key; }
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t c = 0; ull k = 0; int nw = (blockDim.x + 31) >> 5;
        for (int w = 0; w < nw; w++) { c += scs[w]; if (skey[w] > k) k = skey[w]; }
        if (c) atomicAdd(gcs, c);
        atomicMax(gkey, k);
    }
}

#ifndef SKEW
/* ------------------------- naive: one launch per anti-diagonal ------------------------- */
__global__ void naive_kernel(const char *A, const char *B, int *cur, const int *p1, const int *p2,
                             uint32_t d, uint32_t N, uint32_t M, int mt, int mm, int gp,
                             uint32_t *gcs, ull *gkey) {
    int64_t lo = (d > M + 1) ? (int64_t)d - M : 1, hi = (d - 1 < N) ? (int64_t)d - 1 : N;
    int64_t i = lo + (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t cs = 0; ull key = 0;
    if (i <= hi) {
        uint32_t j = d - (uint32_t)i;
        int h = p2[i - 1] + (A[i] == B[j] ? mt : mm);
        int u = p1[i - 1] + gp; if (u > h) h = u;
        u = p1[i] + gp;         if (u > h) h = u;
        if (h < 0) h = 0;
        cur[i] = h; cs = (uint32_t)h;
        if (i == hi) cur[hi + 1] = 0;
        key = make_key(h, (uint32_t)i, j, M);
    }
    block_reduce_commit(cs, key, gcs, gkey);
}
#else
/* D3: wavefront t = 2i + j, four buffers (t, t-1, t-2, t-3) with 2-cell zero margins */
__global__ void naive_kernel(const char *A, const char *B, int *cur, const int *p1, const int *p2, const int *p3,
                             int64_t t, uint32_t N, uint32_t M, int mt, int mm, int gp,
                             uint32_t *gcs, ull *gkey) {
    int64_t lo = (t - (int64_t)M <= 0) ? 1 : (t - (int64_t)M + 1) / 2; if (lo < 1) lo = 1;
    int64_t hi = (t - 1) / 2; if (hi > (int64_t)N) hi = N;
    int64_t i = lo + (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t cs = 0; ull key = 0;
    if (i <= hi) {
        int64_t j = t - 2 * i;
        int h = p3[i - 1] + (A[i] == B[j] ? mt : mm);
        int u = p2[i - 1] + gp; if (u > h) h = u;
        u = p1[i] + gp;         if (u > h) h = u;
        u = p1[i - 1] + gp;     if (u > h) h = u;
        if (h < 0) h = 0;
        cur[i] = h; cs = (uint32_t)h;
        if (i == hi) { cur[hi + 1] = 0; cur[hi + 2] = 0; }
        if (i == lo) { cur[lo - 1] = 0; cur[lo - 2] = 0; }
        key = make_key(h, (uint32_t)i, (uint32_t)j, M);
    }
    block_reduce_commit(cs, key, gcs, gkey);
}
#endif

#ifndef SKEW
/* ------------------------- tiled kernel ------------------------- */
template <int K>
__global__ void tile_kernel(const char *A, const char *B, int *rowB, int *colB, int *corner,
                            uint32_t N, uint32_t M, int td, int nTi, int nTj, uint32_t TW,
                            int mt, int mm, int gp, uint32_t *gcs, ull *gkey) {
    const int T = blockDim.x, tid = threadIdx.x;
    const uint32_t TH = (uint32_t)T * K;
    int tlo = td >= nTj ? td - nTj + 1 : 0;
    int ti = tlo + blockIdx.x, tj = td - ti;
    uint32_t i0 = (uint32_t)ti * TH + 1, j0 = (uint32_t)tj * TW + 1;
    uint32_t h = min(TH, N - i0 + 1), w = min(TW, M - j0 + 1);
    extern __shared__ int smem[];
    int *topS = smem;                 /* TW   : H[i0-1][j0..j1]               */
    int *leftS = topS + TW;           /* TH   : H[i0..i1][j0-1]               */
    int *sh = leftS + TH;             /* 2*T  : last-row value of each thread, double buffered */
    char *bS = (char *)(sh + 2 * T);  /* TW   : B[j0..j1]                     */
    __shared__ int cornerv;
    for (uint32_t c = tid; c < w; c += T) { topS[c] = rowB[j0 + c]; bS[c] = B[j0 + c]; }
    for (uint32_t r = tid; r < h; r += T) leftS[r] = colB[i0 + r];
    if (tid == 0) { cornerv = corner[ti]; corner[ti] = rowB[j0 + w - 1]; }
    __syncthreads();
    const int nA = (h + K - 1) / K;   /* active threads */
    char a[K]; int left[K];
    #pragma unroll
    for (int r = 0; r < K; r++) { uint32_t row = tid * K + r; a[r] = row < h ? A[i0 + row] : 'X'; left[r] = 0; }
    int prev_up = 0;
    uint32_t cs = 0; ull key = 0; int lbs = 0;
    const int steps = (int)w + nA - 1;
    for (int s = 0; s < steps; s++) {
        int c = s - tid;
        if (tid < nA && c >= 0 && c < (int)w) {
            if (c == 0) {
                #pragma unroll
                for (int r = 0; r < K; r++) left[r] = (tid * K + r < (int)h) ? leftS[tid * K + r] : 0;
                prev_up = tid == 0 ? cornerv : leftS[tid * K - 1];
            }
            int up = tid == 0 ? topS[c] : sh[((s - 1) & 1) * T + tid - 1];
            char bc = bS[c];
            int dgr = prev_up, upr = up;
            #pragma unroll
            for (int r = 0; r < K; r++) {
                int row = tid * K + r;
                if (row < (int)h) {
                    int old = left[r];
                    int v = dgr + (a[r] == bc ? mt : mm);
                    int u = upr + gp;  if (u > v) v = u;
                    u = old + gp;      if (u > v) v = u;
                    if (v < 0) v = 0;
                    left[r] = v; dgr = old; upr = v; cs += (uint32_t)v;
                    if (v >= lbs && v > 0) {   /* rare path: only cells that can tie or beat this thread's best */
                        ull k2 = make_key(v, i0 + row, j0 + c, M); if (k2 > key) { key = k2; lbs = v; }
                    }
                    if (row == (int)h - 1) rowB[j0 + c] = v;
                    if (c == (int)w - 1) colB[i0 + row] = v;
                }
            }
            prev_up = up;
            sh[(s & 1) * T + tid] = left[K - 1];
        }
        __syncthreads();
    }
    block_reduce_commit(cs, key, gcs, gkey);
}
__global__ void empty_kernel() {}
#endif

int main(int argc, char **argv) {
    uint32_t N, M; Params p; parse_args(argc, argv, &N, &M, &p);
    const char *mode = argc > 4 ? argv[4] : "tiled";
    int T = argc > 5 ? atoi(argv[5]) : 64, K = argc > 6 ? atoi(argv[6]) : 1, TW = argc > 7 ? atoi(argv[7]) : 128;
    char *dA, *dB; CK(cudaMalloc(&dA, N + 2)); CK(cudaMalloc(&dB, M + 2));
    gen_kernel<<<(N + 255) / 256, 256>>>(dA, 2 * p.seed, N);
    gen_kernel<<<(M + 255) / 256, 256>>>(dB, 2 * p.seed + 1, M);
    uint32_t *dcs; ull *dkey; CK(cudaMalloc(&dcs, 4)); CK(cudaMalloc(&dkey, 8));
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    uint32_t hcs; ull hkey = KEY_INIT; float ms;
    if (!strcmp(mode, "naive")) {
#ifndef SKEW
        const int NB = 3, OFF = 1;
#else
        const int NB = 4, OFF = 3;
#endif
        int *raw, *buf[4]; size_t sz = (size_t)(N + 8) * sizeof(int);
        CK(cudaMalloc(&raw, sz * NB));
        for (int b = 0; b < NB; b++) buf[b] = raw + (size_t)b * (N + 8) + OFF;
        CK(cudaMemset(raw, 0, sz * NB)); CK(cudaDeviceSynchronize());
        CK(cudaMemset(dcs, 0, 4)); CK(cudaMemcpy(dkey, &hkey, 8, cudaMemcpyHostToDevice));
        const int BS = 256;
        cudaEventRecord(e0);
#ifndef SKEW
        for (uint32_t d = 2; d <= N + M; d++) {
            int64_t lo = (d > M + 1) ? (int64_t)d - M : 1, hi = (d - 1 < N) ? (int64_t)d - 1 : N;
            int len = (int)(hi - lo + 1);
            naive_kernel<<<(len + BS - 1) / BS, BS>>>(dA, dB, buf[d % 3], buf[(d + 2) % 3], buf[(d + 1) % 3],
                d, N, M, p.match, p.mismatch, p.gap, dcs, dkey);
        }
#else
        for (int64_t t = 3; t <= 2 * (int64_t)N + M; t++) {
            int64_t lo = (t - (int64_t)M <= 0) ? 1 : (t - (int64_t)M + 1) / 2; if (lo < 1) lo = 1;
            int64_t hi = (t - 1) / 2; if (hi > (int64_t)N) hi = N;
            int len = (int)(hi - lo + 1); if (len <= 0) continue;
            naive_kernel<<<(len + BS - 1) / BS, BS>>>(dA, dB, buf[t & 3], buf[(t - 1) & 3], buf[(t - 2) & 3], buf[(t - 3) & 3],
                t, N, M, p.match, p.mismatch, p.gap, dcs, dkey);
        }
#endif
        cudaEventRecord(e1); CK(cudaEventSynchronize(e1));
    } else {
#ifdef SKEW
        fprintf(stderr, "tiled mode not available for the skewed recurrence\n"); return 1;
#else
        uint32_t TH = (uint32_t)T * K;
        int nTi = (N + TH - 1) / TH, nTj = (M + TW - 1) / TW;
        int *rowB, *colB, *corner;
        CK(cudaMalloc(&rowB, (M + 2) * 4)); CK(cudaMalloc(&colB, (N + 2) * 4)); CK(cudaMalloc(&corner, (nTi + 2) * 4));
        CK(cudaMemset(rowB, 0, (M + 2) * 4)); CK(cudaMemset(colB, 0, (N + 2) * 4)); CK(cudaMemset(corner, 0, (nTi + 2) * 4));
        CK(cudaMemset(dcs, 0, 4)); CK(cudaMemcpy(dkey, &hkey, 8, cudaMemcpyHostToDevice)); CK(cudaDeviceSynchronize());
        size_t shm = (size_t)(TW + TH + 2 * T) * 4 + TW;
        void (*kern)(const char *, const char *, int *, int *, int *, uint32_t, uint32_t, int, int, int, uint32_t, int, int, int, uint32_t *, ull *);
        switch (K) {
            case 1: kern = tile_kernel<1>; break; case 2: kern = tile_kernel<2>; break;
            case 4: kern = tile_kernel<4>; break; case 8: kern = tile_kernel<8>; break;
            case 16: kern = tile_kernel<16>; break;
            default: fprintf(stderr, "K must be 1,2,4,8,16\n"); return 1;
        }
        if (shm > 48 * 1024) CK(cudaFuncSetAttribute((const void *)kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shm));
        if (!strcmp(mode, "info")) {   /* static resource / occupancy report (no profiler counters needed) */
            cudaFuncAttributes fa; CK(cudaFuncGetAttributes(&fa, (const void *)kern));
            int nb, nsm; CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void *)kern, T, shm));
            CK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0));
            double avg = (double)nTi * nTj / (nTi + nTj - 1);
            printf("regs/thread=%d static_smem=%zu dyn_smem=%zu threads/block=%d  max_blocks/SM=%d (warps/SM=%d of 48)  SMs=%d\n",
                   fa.numRegs, fa.sharedSizeBytes, shm, T, nb, nb * ((T + 31) / 32), nsm);
            printf("tiles: %d x %d, tile-diagonals (launches)=%d, avg blocks per launch=%.1f (= %.2f per SM, SM capacity %d)\n",
                   nTi, nTj, nTi + nTj - 1, avg, avg / nsm, nb * nsm);
            double bytes = 8.0 * ((double)TW + TH) / ((double)TW * TH);   /* border read+write bytes per cell (4B each) */
            printf("global border traffic = %.4f bytes/cell\n", bytes);
            return 0;
        }
        if (!strcmp(mode, "launch")) {  /* same launch pattern, empty kernels: pure launch/scheduling overhead */
            CK(cudaDeviceSynchronize()); cudaEventRecord(e0);
            for (int td = 0; td < nTi + nTj - 1; td++) {
                int tlo = td >= nTj ? td - nTj + 1 : 0, thi = td < nTi ? td : nTi - 1;
                empty_kernel<<<thi - tlo + 1, T, shm>>>();
            }
            cudaEventRecord(e1); CK(cudaEventSynchronize(e1)); cudaEventElapsedTime(&ms, e0, e1);
            printf("launch-only time for %d launches: %.6f s (%.2f us/launch)\n", nTi + nTj - 1, ms / 1000.0, ms * 1000.0 / (nTi + nTj - 1));
            return 0;
        }
        cudaEventRecord(e0);
        for (int td = 0; td < nTi + nTj - 1; td++) {
            int tlo = td >= nTj ? td - nTj + 1 : 0, thi = td < nTi ? td : nTi - 1;
            kern<<<thi - tlo + 1, T, shm>>>(dA, dB, rowB, colB, corner, N, M, td, nTi, nTj, (uint32_t)TW,
                                            p.match, p.mismatch, p.gap, dcs, dkey);
        }
        cudaEventRecord(e1); CK(cudaEventSynchronize(e1));
#endif
    }
    CK(cudaGetLastError());
    cudaEventElapsedTime(&ms, e0, e1);
    CK(cudaMemcpy(&hcs, dcs, 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&hkey, dkey, 8, cudaMemcpyDeviceToHost));
    print_result(hkey, hcs, ms / 1000.0, M);
    return 0;
}
