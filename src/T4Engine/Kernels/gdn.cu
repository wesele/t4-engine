// Chunkwise Parallel Gated DeltaNet (WY-representation, C=64, sm_75 Tensor Cores).
// Replaces the 1640-step serial SIMT recurrence (gdn_step2) and SIMT gdn_ab4p
// during batched prefill with chunk-parallel Tensor Core MMAs.
#include <cuda_fp16.h>

typedef unsigned char uint8_t;
typedef signed char int8_t;

#define GDN_C 64

__device__ __forceinline__ float sigmoidF(float x)
{
    if (x >= 0.0f) { float e = expf(-x); return 1.0f / (1.0f + e); }
    float e = expf(x); return e / (1.0f + e);
}

__device__ __forceinline__ float siluF(float x) { return x * sigmoidF(x); }

__device__ __forceinline__ float softplusF(float x)
{
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

// ---- Pre-dequant Q8_0 alpha+beta [32+32, 2560] -> f16 [64, 2560] once at init ----
extern "C" __global__ void gdn_ab_deq_f16(const uint8_t* __restrict__ alphaW,
                                          const uint8_t* __restrict__ betaW,
                                          long long rowBytes,
                                          __half* __restrict__ outW16,
                                          int numHeads, int hidden)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int halfN = numHeads * hidden;
    if (i >= 2 * halfN) return;
    const uint8_t* src = (i < halfN) ? alphaW : betaW;
    int idx = (i < halfN) ? i : (i - halfN);
    int h = idx / hidden;
    int c = idx - h * hidden;
    int b = c >> 5;
    const uint8_t* blk = src + (long long)h * rowBytes + (long long)b * 34;
    float d = __half2float(*reinterpret_cast<const __half*>(blk));
    outW16[i] = __float2half_rn(d * (float)(int8_t)blk[2 + (c & 31)]);
}

// ---- Elementwise activation after cuBLAS beta/alpha GEMM: ba[m, 2*numHeads] -> gOut, betaOut [m, numHeads] ----
extern "C" __global__ void gdn_ba_act(const float* __restrict__ ba,
                                      const float* __restrict__ ssmA,
                                      const float* __restrict__ dtBias,
                                      float* __restrict__ gOut,
                                      float* __restrict__ betaOut,
                                      int m, int numHeads)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m * numHeads) return;
    int t = idx / numHeads;
    int h = idx - t * numHeads;
    const float* row = ba + (long long)t * (2 * numHeads);
    betaOut[idx] = sigmoidF(row[h]);
    gOut[idx] = softplusF(row[numHeads + h] + dtBias[h]) * ssmA[h];
}

// ---- Elementwise activation after cuBLAS alpha/beta GEMM: ab[m, 64] -> gOut, betaOut [m, 32] ----
// gOut holds LOG-decay g_t = softplus(alpha + dtBias) * ssmA (<= 0).
extern "C" __global__ void gdn_ab_act(const float* __restrict__ ab,
                                      const float* __restrict__ ssmA,
                                      const float* __restrict__ dtBias,
                                      float* __restrict__ gOut,
                                      float* __restrict__ betaOut,
                                      int m, int numHeads)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m * numHeads) return;
    int t = idx / numHeads;
    int h = idx - t * numHeads;
    const float* row = ab + (long long)t * (2 * numHeads);
    gOut[idx] = softplusF(row[h] + dtBias[h]) * ssmA[h];
    betaOut[idx] = sigmoidF(row[numHeads + h]);
}

// Helper device function: solve (I + A) * X = sUV using 16x16 block forward substitution
// with Tensor Core MMAs (`mma.sync.aligned.m16n8k8`).
// sA holds A (strictly lower tri) on diagonal blocks replaced in-place by D_w = (I + A_{ww})^-1,
// OR pass writeInv=true on first call (U) so D_w is written once, and writeInv=false on second call (W)!
__device__ __forceinline__ void solve_wy_block16(
    __half* sA, __half* sUV, __half* dst, int L, int warp, int lane, bool invertDiag)
{
    const int groupID = lane >> 2;  // 0..7
    const int tid = lane & 3;       // 0..3

    if (invertDiag)
    {
        // Warp `warp` (0..3) inverts diagonal 16x16 block `warp` in registers!
        if (lane < 16)
        {
            float d[16];
            #pragma unroll
            for (int i = 0; i < 16; i++) d[i] = (i == lane) ? 1.0f : 0.0f;
            for (int i = lane + 1; i < 16; i++)
            {
                float sum = 0.0f;
                for (int k = lane; k < i; k++)
                    sum -= __half2float(sA[(warp * 16 + i) * 68 + (warp * 16 + k)]) * d[k];
                d[i] = sum;
            }
            #pragma unroll
            for (int i = 0; i < 16; i++)
                sA[(warp * 16 + i) * 68 + (warp * 16 + lane)] = __float2half_rn(d[i]);
        }
        __syncthreads();
    }

    const int colBase = warp * 32;  // each warp handles 32 columns of the 128-col RHS
    for (int b = 0; b < 4; b++)
    {
        if (b * 16 >= L)
        {
            // Zero remaining rows in dst
            int r0 = b * 16 + groupID;
            int r1 = r0 + 8;
            #pragma unroll
            for (int nd = 0; nd < 4; nd++)
            {
                int col = colBase + nd * 8 + tid * 2;
                *reinterpret_cast<__half2*>(&dst[r0 * 128 + col]) = __floats2half2_rn(0.0f, 0.0f);
                *reinterpret_cast<__half2*>(&dst[r1 * 128 + col]) = __floats2half2_rn(0.0f, 0.0f);
            }
            continue;
        }

        int r0 = b * 16 + groupID;
        int r1 = r0 + 8;

        if (b > 0)
        {
            // rhs_b -= sum_{k=0}^{b-1} A_{b,k} @ X_k
            float acc[4][4];
            #pragma unroll
            for (int nd = 0; nd < 4; nd++)
            {
                int col = colBase + nd * 8 + tid * 2;
                __half2 h0 = *reinterpret_cast<const __half2*>(&sUV[r0 * 136 + col]);
                __half2 h1 = *reinterpret_cast<const __half2*>(&sUV[r1 * 136 + col]);
                acc[nd][0] = __low2float(h0); acc[nd][1] = __high2float(h0);
                acc[nd][2] = __low2float(h1); acc[nd][3] = __high2float(h1);
            }

            for (int k = 0; k < b; k++)
            {
                unsigned int a0_0, a0_1, a1_0, a1_1;
                int ac0 = k * 16 + tid * 2;
                int ac1 = ac0 + 8;
                // negate A_{b,k} by negating half2 before mma? No, mma adds A*B to C, so negate A!
                __half2 ha00 = __hneg2(*reinterpret_cast<const __half2*>(&sA[r0 * 68 + ac0]));
                __half2 ha01 = __hneg2(*reinterpret_cast<const __half2*>(&sA[r1 * 68 + ac0]));
                __half2 ha10 = __hneg2(*reinterpret_cast<const __half2*>(&sA[r0 * 68 + ac1]));
                __half2 ha11 = __hneg2(*reinterpret_cast<const __half2*>(&sA[r1 * 68 + ac1]));
                a0_0 = *reinterpret_cast<unsigned int*>(&ha00);
                a0_1 = *reinterpret_cast<unsigned int*>(&ha01);
                a1_0 = *reinterpret_cast<unsigned int*>(&ha10);
                a1_1 = *reinterpret_cast<unsigned int*>(&ha11);

                #pragma unroll
                for (int nd = 0; nd < 4; nd++)
                {
                    int uc = colBase + nd * 8;
                    unsigned int b0, b1;
                    unsigned int addr0 = (unsigned int)__cvta_generic_to_shared(&sUV[(k * 16 + (lane & 7)) * 136 + uc]);
                    unsigned int addr1 = (unsigned int)__cvta_generic_to_shared(&sUV[(k * 16 + 8 + (lane & 7)) * 136 + uc]);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x1.trans.shared.b16 {%0}, [%1];\n" : "=r"(b0) : "r"(addr0));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x1.trans.shared.b16 {%0}, [%1];\n" : "=r"(b1) : "r"(addr1));
                    asm volatile(
                        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                        : "+f"(acc[nd][0]), "+f"(acc[nd][1]), "+f"(acc[nd][2]), "+f"(acc[nd][3])
                        : "r"(a0_0), "r"(a0_1), "r"(b0));
                    asm volatile(
                        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                        : "+f"(acc[nd][0]), "+f"(acc[nd][1]), "+f"(acc[nd][2]), "+f"(acc[nd][3])
                        : "r"(a1_0), "r"(a1_1), "r"(b1));
                }
            }

            #pragma unroll
            for (int nd = 0; nd < 4; nd++)
            {
                int col = colBase + nd * 8 + tid * 2;
                *reinterpret_cast<__half2*>(&sUV[r0 * 136 + col]) = __floats2half2_rn(acc[nd][0], acc[nd][1]);
                *reinterpret_cast<__half2*>(&sUV[r1 * 136 + col]) = __floats2half2_rn(acc[nd][2], acc[nd][3]);
            }
            __syncthreads();
        }

        // X_b = D_b @ rhs_b
        int dc0 = b * 16 + tid * 2;
        int dc1 = dc0 + 8;
        unsigned int d0_0 = *reinterpret_cast<const unsigned int*>(&sA[r0 * 68 + dc0]);
        unsigned int d0_1 = *reinterpret_cast<const unsigned int*>(&sA[r1 * 68 + dc0]);
        unsigned int d1_0 = *reinterpret_cast<const unsigned int*>(&sA[r0 * 68 + dc1]);
        unsigned int d1_1 = *reinterpret_cast<const unsigned int*>(&sA[r1 * 68 + dc1]);

        float xAcc[4][4];
        #pragma unroll
        for (int nd = 0; nd < 4; nd++)
        {
            xAcc[nd][0] = xAcc[nd][1] = xAcc[nd][2] = xAcc[nd][3] = 0.0f;
            int uc = colBase + nd * 8;
            unsigned int b0, b1;
            unsigned int addr0 = (unsigned int)__cvta_generic_to_shared(&sUV[(b * 16 + (lane & 7)) * 136 + uc]);
            unsigned int addr1 = (unsigned int)__cvta_generic_to_shared(&sUV[(b * 16 + 8 + (lane & 7)) * 136 + uc]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x1.trans.shared.b16 {%0}, [%1];\n" : "=r"(b0) : "r"(addr0));
            asm volatile("ldmatrix.sync.aligned.m8n8.x1.trans.shared.b16 {%0}, [%1];\n" : "=r"(b1) : "r"(addr1));
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                : "+f"(xAcc[nd][0]), "+f"(xAcc[nd][1]), "+f"(xAcc[nd][2]), "+f"(xAcc[nd][3])
                : "r"(d0_0), "r"(d0_1), "r"(b0));
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                : "+f"(xAcc[nd][0]), "+f"(xAcc[nd][1]), "+f"(xAcc[nd][2]), "+f"(xAcc[nd][3])
                : "r"(d1_0), "r"(d1_1), "r"(b1));
        }
        __syncthreads();

        #pragma unroll
        for (int nd = 0; nd < 4; nd++)
        {
            int col = colBase + nd * 8 + tid * 2;
            __half2 hx0 = (r0 < L) ? __floats2half2_rn(xAcc[nd][0], xAcc[nd][1]) : __floats2half2_rn(0.0f, 0.0f);
            __half2 hx1 = (r1 < L) ? __floats2half2_rn(xAcc[nd][2], xAcc[nd][3]) : __floats2half2_rn(0.0f, 0.0f);
            *reinterpret_cast<__half2*>(&sUV[r0 * 136 + col]) = hx0;
            *reinterpret_cast<__half2*>(&sUV[r1 * 136 + col]) = hx1;
            *reinterpret_cast<__half2*>(&dst[r0 * 128 + col]) = hx0;
            *reinterpret_cast<__half2*>(&dst[r1 * 128 + col]) = hx1;
        }
        __syncthreads();
    }
}

// ---- Kernel 1: gdn_chunk_wy ----
// Grid = (numChunks, numHeads=32), Block = 128 (4 warps).
// Dynamic shared memory: 26,624 bytes (<= 32 KB -> 2 CTAs/SM!).
extern "C" __global__ void gdn_chunk_wy(const float* __restrict__ qkN,
                                        const float* __restrict__ gBuf,
                                        const float* __restrict__ betaBuf,
                                        const float* __restrict__ convOut,
                                        float* __restrict__ gammaOut,
                                        __half* __restrict__ M_out,
                                        __half* __restrict__ U_out,
                                        __half* __restrict__ W_out,
                                        int m, int qkDim, int vDim,
                                        int numHeads, int numKHeads)
{
    extern __shared__ unsigned char smem_raw[];
    __half* sA = reinterpret_cast<__half*>(smem_raw);                       // 64 * 68 * 2 = 8,704 B
    __half* sUV = reinterpret_cast<__half*>(smem_raw + 64 * 68 * 2);        // 64 * 136 * 2 = 17,408 B
    float* sGamma = reinterpret_cast<float*>(smem_raw + 64 * 68 * 2 + 64 * 136 * 2); // 256 B
    float* sBeta = sGamma + 64;                                             // 256 B

    const int c = blockIdx.x;
    const int h = blockIdx.y;
    const int srcHead = h % numKHeads;
    const int t0 = c * GDN_C;
    const int L = min(GDN_C, m - t0);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int groupID = lane >> 2;
    const int tid = lane & 3;

    // 1. Load g & beta and compute inclusive prefix sum Gamma[0..63]
    if (threadIdx.x < 64)
    {
        int i = threadIdx.x;
        float gv = (i < L) ? gBuf[(long long)(t0 + i) * numHeads + h] : 0.0f;
        float bv = (i < L) ? betaBuf[(long long)(t0 + i) * numHeads + h] : 0.0f;
        sGamma[i] = gv;
        sBeta[i] = bv;
    }
    __syncthreads();
    if (threadIdx.x == 0)
    {
        float acc = 0.0f;
        #pragma unroll
        for (int i = 0; i < 64; i++) { acc += sGamma[i]; sGamma[i] = acc; }
    }
    __syncthreads();

    const long long chIdx = (long long)c * numHeads + h;
    if (threadIdx.x < 64)
        gammaOut[chIdx * 64 + threadIdx.x] = sGamma[threadIdx.x];

    // 2. Stage K[64, 128] -> sUV[64 * 136] (f16)
    const long long qkRow = (long long)numKHeads * 128;
    for (int idx = threadIdx.x; idx < 64 * 64; idx += 128)
    {
        int i = idx >> 6;
        int d2 = (idx & 63) * 2;
        __half2 h2 = __floats2half2_rn(0.0f, 0.0f);
        if (i < L)
        {
            float2 kv = *reinterpret_cast<const float2*>(qkN + ((long long)(t0 + i) * 2 * qkRow) + qkRow + srcHead * 128 + d2);
            h2 = __floats2half2_rn(kv.x, kv.y);
        }
        *reinterpret_cast<__half2*>(&sUV[i * 136 + d2]) = h2;
    }
    __syncthreads();

    // 3. Compute A = strictly lower tri of diag(beta) * exp(Gi-Gj) * (K @ K^T)
    //    AND M = lower tri of exp(Gi-Gj) * (Q @ K^T)
    unsigned int kReg[16][2], qReg[16][2];
    const int r0 = warp * 16 + groupID;
    const int r1 = r0 + 8;
    #pragma unroll
    for (int ks = 0; ks < 16; ks++)
    {
        int d = ks * 8 + tid * 2;
        __half2 hk0 = *reinterpret_cast<const __half2*>(&sUV[r0 * 136 + d]);
        __half2 hk1 = *reinterpret_cast<const __half2*>(&sUV[r1 * 136 + d]);
        kReg[ks][0] = *reinterpret_cast<unsigned int*>(&hk0);
        kReg[ks][1] = *reinterpret_cast<unsigned int*>(&hk1);

        if (r0 < L)
        {
            float2 fq0 = *reinterpret_cast<const float2*>(qkN + ((long long)(t0 + r0) * 2 * qkRow) + srcHead * 128 + d);
            __half2 hq0 = __floats2half2_rn(fq0.x, fq0.y);
            qReg[ks][0] = *reinterpret_cast<unsigned int*>(&hq0);
        }
        else qReg[ks][0] = 0u;
        if (r1 < L)
        {
            float2 fq1 = *reinterpret_cast<const float2*>(qkN + ((long long)(t0 + r1) * 2 * qkRow) + srcHead * 128 + d);
            __half2 hq1 = __floats2half2_rn(fq1.x, fq1.y);
            qReg[ks][1] = *reinterpret_cast<unsigned int*>(&hq1);
        }
        else qReg[ks][1] = 0u;
    }

    __half* mDst = M_out + chIdx * (64 * 64);
    const float g_r0 = sGamma[r0], g_r1 = sGamma[r1];
    const float b_r0 = sBeta[r0],  b_r1 = sBeta[r1];

    #pragma unroll
    for (int ns = 0; ns < 8; ns++)
    {
        float ak0 = 0, ak1 = 0, ak2 = 0, ak3 = 0;
        float aq0 = 0, aq1 = 0, aq2 = 0, aq3 = 0;
        #pragma unroll
        for (int ks = 0; ks < 16; ks++)
        {
            int kr = ns * 8 + (lane & 7);
            int kc = ks * 8;
            unsigned int addr = (unsigned int)__cvta_generic_to_shared(&sUV[kr * 136 + kc]);
            unsigned int b0;
            asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];\n" : "=r"(b0) : "r"(addr));
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                : "+f"(ak0), "+f"(ak1), "+f"(ak2), "+f"(ak3)
                : "r"(kReg[ks][0]), "r"(kReg[ks][1]), "r"(b0));
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                : "+f"(aq0), "+f"(aq1), "+f"(aq2), "+f"(aq3)
                : "r"(qReg[ks][0]), "r"(qReg[ks][1]), "r"(b0));
        }

        int j0 = ns * 8 + tid * 2;
        int j1 = j0 + 1;
        float e00 = (j0 <= r0 && r0 < L) ? expf(g_r0 - sGamma[j0]) : 0.0f;
        float e01 = (j1 <= r0 && r0 < L) ? expf(g_r0 - sGamma[j1]) : 0.0f;
        float e10 = (j0 <= r1 && r1 < L) ? expf(g_r1 - sGamma[j0]) : 0.0f;
        float e11 = (j1 <= r1 && r1 < L) ? expf(g_r1 - sGamma[j1]) : 0.0f;

        *reinterpret_cast<__half2*>(&sA[r0 * 68 + j0]) = __floats2half2_rn(
            (j0 < r0 && r0 < L) ? (b_r0 * e00 * ak0) : 0.0f,
            (j1 < r0 && r0 < L) ? (b_r0 * e01 * ak1) : 0.0f);
        *reinterpret_cast<__half2*>(&sA[r1 * 68 + j0]) = __floats2half2_rn(
            (j0 < r1 && r1 < L) ? (b_r1 * e10 * ak2) : 0.0f,
            (j1 < r1 && r1 < L) ? (b_r1 * e11 * ak3) : 0.0f);

        *reinterpret_cast<__half2*>(&mDst[r0 * 64 + j0]) = __floats2half2_rn(e00 * aq0, e01 * aq1);
        *reinterpret_cast<__half2*>(&mDst[r1 * 64 + j0]) = __floats2half2_rn(e10 * aq2, e11 * aq3);
    }
    __syncthreads();

    // 4a. Load beta * V into sUV and solve (I + A) U = beta * V (and invert D_w into diagonal blocks of sA)
    const long long convRow = 2 * qkDim + vDim;
    for (int idx = threadIdx.x; idx < 64 * 64; idx += 128)
    {
        int i = idx >> 6;
        int d2 = (idx & 63) * 2;
        __half2 h2 = __floats2half2_rn(0.0f, 0.0f);
        if (i < L)
        {
            float bv = sBeta[i];
            float2 vv = *reinterpret_cast<const float2*>(convOut + (long long)(t0 + i) * convRow + 2 * qkDim + h * 128 + d2);
            h2 = __floats2half2_rn(bv * vv.x, bv * vv.y);
        }
        *reinterpret_cast<__half2*>(&sUV[i * 136 + d2]) = h2;
    }
    __syncthreads();

    solve_wy_block16(sA, sUV, U_out + chIdx * (64 * 128), L, warp, lane, true);

    // 4b. Load beta * exp(Gamma) * K into sUV and solve (I + A) W = beta * exp(Gamma) * K
    for (int idx = threadIdx.x; idx < 64 * 64; idx += 128)
    {
        int i = idx >> 6;
        int d2 = (idx & 63) * 2;
        __half2 h2 = __floats2half2_rn(0.0f, 0.0f);
        if (i < L)
        {
            float sc = sBeta[i] * expf(sGamma[i]);
            float2 kv = *reinterpret_cast<const float2*>(qkN + ((long long)(t0 + i) * 2 * qkRow) + qkRow + srcHead * 128 + d2);
            h2 = __floats2half2_rn(sc * kv.x, sc * kv.y);
        }
        *reinterpret_cast<__half2*>(&sUV[i * 136 + d2]) = h2;
    }
    __syncthreads();

    solve_wy_block16(sA, sUV, W_out + chIdx * (64 * 128), L, warp, lane, false);
}

// ---- Kernel 2: gdn_chunk_scan ----
// Grid = numHeads (32), Block = 256 (8 warps: 4 row-groups x 2 col-groups of S[128,128]).
// Dynamic shared memory: 50,176 bytes (sW[64*136] + sTmp[128*64]).
// Keeps S[128, 128] resident in FP32 registers across all numChunks!
template<bool SIG_GATE>
__device__ __forceinline__ void gdn_chunk_scan_impl(const float* __restrict__ qkN,
                                          const float* __restrict__ gammaBuf,
                                          const __half* __restrict__ M_in,
                                          __half* __restrict__ U_buf,
                                          const __half* __restrict__ W_in,
                                          const float* __restrict__ z,
                                          const int* __restrict__ zI32,
                                          const float* __restrict__ zXScale,
                                          const float* __restrict__ zWScale,
                                          const float* __restrict__ ssmNorm,
                                          float* __restrict__ state,
                                          __half* __restrict__ gated16,
                                          int m, int numChunks, int numHeads, int numKHeads,
                                          int zDim, float eps)
{
    extern __shared__ unsigned char smem_raw[];
    __half* sW = reinterpret_cast<__half*>(smem_raw);                    // 64 * 136 * 2 = 17,408 B
    float* sTmp = reinterpret_cast<float*>(smem_raw + 64 * 136 * 2);     // 128 * 64 * 4 = 32,768 B
    __half* sU16 = reinterpret_cast<__half*>(sTmp);                      // overlays sTmp (64 * 136 * 2 = 17,408 B)

    const int h = blockIdx.x;
    const int srcHead = h % numKHeads;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wg_r = warp >> 1;     // 0..3 (owns 32 rows of S: wg_r*32 + 0..31)
    const int wg_c = warp & 1;      // 0..1 (owns 64 cols of S: wg_c*64 + 0..63)
    const int groupID = lane >> 2;  // 0..7
    const int tid = lane & 3;       // 0..3

    // Load initial state S[128, 128] (transposed in global: st[c*128 + r] == S[r][c])
    float* st = state + (long long)h * (128 * 128);
    float sReg[2][8][4];
    #pragma unroll
    for (int mr = 0; mr < 2; mr++)
    {
        int r0 = wg_r * 32 + mr * 16 + groupID;
        int r1 = r0 + 8;
        #pragma unroll
        for (int nc = 0; nc < 8; nc++)
        {
            int c0 = wg_c * 64 + nc * 8 + tid * 2;
            sReg[mr][nc][0] = st[(c0 + 0) * 128 + r0];
            sReg[mr][nc][1] = st[(c0 + 1) * 128 + r0];
            sReg[mr][nc][2] = st[(c0 + 0) * 128 + r1];
            sReg[mr][nc][3] = st[(c0 + 1) * 128 + r1];
        }
    }

    const long long qkRow = (long long)numKHeads * 128;

    for (int ch = 0; ch < numChunks; ch++)
    {
        const int t0 = ch * GDN_C;
        const int L = min(GDN_C, m - t0);
        const long long chIdx = (long long)ch * numHeads + h;
        const float* gChunk = gammaBuf + chIdx * 64;
        const __half* mChunk = M_in + chIdx * (64 * 64);
        __half* uChunk = U_buf + chIdx * (64 * 128);
        const __half* wChunk = W_in + chIdx * (64 * 128);

        // 1. Load W[64, 128] -> sW and compute SW = S @ W^T ([128, 64]) per mr-slice (low register pressure!)
        for (int idx = threadIdx.x; idx < 64 * 16; idx += 256)
        {
            int t = idx >> 4;
            int d8 = (idx & 15) * 8;
            *reinterpret_cast<uint4*>(&sW[t * 136 + d8]) = *reinterpret_cast<const uint4*>(&wChunk[t * 128 + d8]);
        }
        __syncthreads();

        #pragma unroll
        for (int mr = 0; mr < 2; mr++)
        {
            unsigned int s16m[8][2];
            #pragma unroll
            for (int kc = 0; kc < 8; kc++)
            {
                __half2 h0 = __floats2half2_rn(sReg[mr][kc][0], sReg[mr][kc][1]);
                __half2 h1 = __floats2half2_rn(sReg[mr][kc][2], sReg[mr][kc][3]);
                s16m[kc][0] = *reinterpret_cast<unsigned int*>(&h0);
                s16m[kc][1] = *reinterpret_cast<unsigned int*>(&h1);
            }
            float swReg[8][4];
            #pragma unroll
            for (int nt = 0; nt < 8; nt++)
            {
                float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                #pragma unroll
                for (int kc = 0; kc < 8; kc++)
                {
                    int wr = nt * 8 + (lane & 7);
                    int wc = wg_c * 64 + kc * 8;
                    unsigned int addr = (unsigned int)__cvta_generic_to_shared(&sW[wr * 136 + wc]);
                    unsigned int b0;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];\n" : "=r"(b0) : "r"(addr));
                    asm volatile(
                        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                        : "+f"(a0), "+f"(a1), "+f"(a2), "+f"(a3)
                        : "r"(s16m[kc][0]), "r"(s16m[kc][1]), "r"(b0));
                }
                swReg[nt][0] = a0; swReg[nt][1] = a1;
                swReg[nt][2] = a2; swReg[nt][3] = a3;
            }
            int r0 = wg_r * 32 + mr * 16 + groupID;
            int r1 = r0 + 8;
            if (wg_c == 0)
            {
                #pragma unroll
                for (int nt = 0; nt < 8; nt++)
                {
                    int tCol = nt * 8 + tid * 2;
                    sTmp[r0 * 64 + tCol]     = swReg[nt][0];
                    sTmp[r0 * 64 + tCol + 1] = swReg[nt][1];
                    sTmp[r1 * 64 + tCol]     = swReg[nt][2];
                    sTmp[r1 * 64 + tCol + 1] = swReg[nt][3];
                }
            }
            __syncthreads();
            if (wg_c == 1)
            {
                #pragma unroll
                for (int nt = 0; nt < 8; nt++)
                {
                    int tCol = nt * 8 + tid * 2;
                    sTmp[r0 * 64 + tCol]     += swReg[nt][0];
                    sTmp[r0 * 64 + tCol + 1] += swReg[nt][1];
                    sTmp[r1 * 64 + tCol]     += swReg[nt][2];
                    sTmp[r1 * 64 + tCol + 1] += swReg[nt][3];
                }
            }
            __syncthreads();
        }

        // 2. U_new[t, r] = U[t, r] - SW[r, t] -> store in sW AND write back to uChunk
        for (int idx = threadIdx.x; idx < 64 * 128; idx += 256)
        {
            int t = idx >> 7;
            int r = idx & 127;
            __half hval = __float2half_rn(0.0f);
            if (t < L)
            {
                float uv = __half2float(uChunk[t * 128 + r]) - sTmp[r * 64 + t];
                hval = __float2half_rn(uv);
            }
            sW[t * 136 + r] = hval;
            uChunk[t * 128 + r] = hval;
        }
        __syncthreads();

        // 3. Compute O_intra = M @ U_new ([64, 64] @ [64, 128]) into oPart[8][4]
        float oPart[8][4];
        unsigned int mReg[8][2];
        const int ot0 = wg_r * 16 + groupID;
        const int ot1 = ot0 + 8;
        #pragma unroll
        for (int ks = 0; ks < 8; ks++)
        {
            int j = ks * 8 + tid * 2;
            __half2 hm0 = *reinterpret_cast<const __half2*>(&mChunk[ot0 * 64 + j]);
            __half2 hm1 = *reinterpret_cast<const __half2*>(&mChunk[ot1 * 64 + j]);
            mReg[ks][0] = *reinterpret_cast<unsigned int*>(&hm0);
            mReg[ks][1] = *reinterpret_cast<unsigned int*>(&hm1);
        }
        #pragma unroll
        for (int nd = 0; nd < 8; nd++)
        {
            float o0 = 0, o1 = 0, o2 = 0, o3 = 0;
            #pragma unroll
            for (int ks = 0; ks < 8; ks++)
            {
                int ur = ks * 8 + (lane & 7);
                int uc = wg_c * 64 + nd * 8;
                unsigned int addr = (unsigned int)__cvta_generic_to_shared(&sW[ur * 136 + uc]);
                unsigned int b0;
                asm volatile("ldmatrix.sync.aligned.m8n8.x1.trans.shared.b16 {%0}, [%1];\n" : "=r"(b0) : "r"(addr));
                asm volatile(
                    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                    : "+f"(o0), "+f"(o1), "+f"(o2), "+f"(o3)
                    : "r"(mReg[ks][0]), "r"(mReg[ks][1]), "r"(b0));
            }
            oPart[nd][0] = o0; oPart[nd][1] = o1; oPart[nd][2] = o2; oPart[nd][3] = o3;
        }
        __syncthreads();

        // 4. Load Q[64, 128] -> sW and compute S @ Q^T ([128, 64]) per mr-slice
        for (int idx = threadIdx.x; idx < 64 * 64; idx += 256)
        {
            int t = idx >> 6;
            int d2 = (idx & 63) * 2;
            __half2 h2 = __floats2half2_rn(0.0f, 0.0f);
            if (t < L)
            {
                float2 qv = *reinterpret_cast<const float2*>(qkN + ((long long)(t0 + t) * 2 * qkRow) + srcHead * 128 + d2);
                h2 = __floats2half2_rn(qv.x, qv.y);
            }
            *reinterpret_cast<__half2*>(&sW[t * 136 + d2]) = h2;
        }
        __syncthreads();

        #pragma unroll
        for (int mr = 0; mr < 2; mr++)
        {
            unsigned int s16m[8][2];
            #pragma unroll
            for (int kc = 0; kc < 8; kc++)
            {
                __half2 h0 = __floats2half2_rn(sReg[mr][kc][0], sReg[mr][kc][1]);
                __half2 h1 = __floats2half2_rn(sReg[mr][kc][2], sReg[mr][kc][3]);
                s16m[kc][0] = *reinterpret_cast<unsigned int*>(&h0);
                s16m[kc][1] = *reinterpret_cast<unsigned int*>(&h1);
            }
            float sqReg[8][4];
            #pragma unroll
            for (int nt = 0; nt < 8; nt++)
            {
                float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                #pragma unroll
                for (int kc = 0; kc < 8; kc++)
                {
                    int qr = nt * 8 + (lane & 7);
                    int qc = wg_c * 64 + kc * 8;
                    unsigned int addr = (unsigned int)__cvta_generic_to_shared(&sW[qr * 136 + qc]);
                    unsigned int b0;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];\n" : "=r"(b0) : "r"(addr));
                    asm volatile(
                        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                        : "+f"(a0), "+f"(a1), "+f"(a2), "+f"(a3)
                        : "r"(s16m[kc][0]), "r"(s16m[kc][1]), "r"(b0));
                }
                sqReg[nt][0] = a0; sqReg[nt][1] = a1;
                sqReg[nt][2] = a2; sqReg[nt][3] = a3;
            }
            int r0 = wg_r * 32 + mr * 16 + groupID;
            int r1 = r0 + 8;
            if (wg_c == 0)
            {
                #pragma unroll
                for (int nt = 0; nt < 8; nt++)
                {
                    int tCol = nt * 8 + tid * 2;
                    sTmp[r0 * 64 + tCol]     = sqReg[nt][0];
                    sTmp[r0 * 64 + tCol + 1] = sqReg[nt][1];
                    sTmp[r1 * 64 + tCol]     = sqReg[nt][2];
                    sTmp[r1 * 64 + tCol + 1] = sqReg[nt][3];
                }
            }
            __syncthreads();
            if (wg_c == 1)
            {
                #pragma unroll
                for (int nt = 0; nt < 8; nt++)
                {
                    int tCol = nt * 8 + tid * 2;
                    sTmp[r0 * 64 + tCol]     += sqReg[nt][0];
                    sTmp[r0 * 64 + tCol + 1] += sqReg[nt][1];
                    sTmp[r1 * 64 + tCol]     += sqReg[nt][2];
                    sTmp[r1 * 64 + tCol + 1] += sqReg[nt][3];
                }
            }
            __syncthreads();
        }

        // 5. Combine O = exp(Gamma[t]) * SQ + oPart -> write to sTmp[t * 128 + r]
        const float eg0 = (ot0 < L) ? expf(gChunk[ot0]) : 0.0f;
        const float eg1 = (ot1 < L) ? expf(gChunk[ot1]) : 0.0f;
        #pragma unroll
        for (int nd = 0; nd < 8; nd++)
        {
            int r0 = wg_c * 64 + nd * 8 + tid * 2;
            int r1 = r0 + 1;
            oPart[nd][0] += eg0 * sTmp[r0 * 64 + ot0];
            oPart[nd][1] += eg0 * sTmp[r1 * 64 + ot0];
            oPart[nd][2] += eg1 * sTmp[r0 * 64 + ot1];
            oPart[nd][3] += eg1 * sTmp[r1 * 64 + ot1];
        }
        __syncthreads();

        #pragma unroll
        for (int nd = 0; nd < 8; nd++)
        {
            int r0 = wg_c * 64 + nd * 8 + tid * 2;
            sTmp[ot0 * 128 + r0]     = oPart[nd][0];
            sTmp[ot0 * 128 + r0 + 1] = oPart[nd][1];
            sTmp[ot1 * 128 + r0]     = oPart[nd][2];
            sTmp[ot1 * 128 + r0 + 1] = oPart[nd][3];
        }
        __syncthreads();

        // 6. RMSNorm + gate across the L tokens
        const int rBase = lane * 4;
        const float sn0 = ssmNorm[rBase], sn1 = ssmNorm[rBase + 1], sn2 = ssmNorm[rBase + 2], sn3 = ssmNorm[rBase + 3];
        float4 zw = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        if (zXScale) zw = *reinterpret_cast<const float4*>(zWScale + h * 128 + rBase);
        for (int ti = 0; ti < 8; ti++)
        {
            int t = warp * 8 + ti;
            if (t >= L) break;
            float v0 = sTmp[t * 128 + rBase];
            float v1 = sTmp[t * 128 + rBase + 1];
            float v2 = sTmp[t * 128 + rBase + 2];
            float v3 = sTmp[t * 128 + rBase + 3];
            float css = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) css += __shfl_xor_sync(0xffffffffu, css, o);
            float rmsInv = 1.0f / sqrtf(css / 128.0f + eps);
            long long gi = (long long)(t0 + t) * zDim + h * 128 + rBase;
            float4 zv;
            if (zXScale)
            {
                int4 zi = *reinterpret_cast<const int4*>(zI32 + gi);
                float xs = zXScale[t0 + t];
                zv.x = (float)zi.x * xs * zw.x;
                zv.y = (float)zi.y * xs * zw.y;
                zv.z = (float)zi.z * xs * zw.z;
                zv.w = (float)zi.w * xs * zw.w;
            }
            else
            {
                zv = *reinterpret_cast<const float4*>(z + gi);
            }
            __half2 g2[2];
            if constexpr (SIG_GATE)
            {
                g2[0] = __floats2half2_rn(v0 * rmsInv * sn0 * sigmoidF(zv.x),
                                          v1 * rmsInv * sn1 * sigmoidF(zv.y));
                g2[1] = __floats2half2_rn(v2 * rmsInv * sn2 * sigmoidF(zv.z),
                                          v3 * rmsInv * sn3 * sigmoidF(zv.w));
            }
            else
            {
                g2[0] = __floats2half2_rn(v0 * rmsInv * sn0 * siluF(zv.x),
                                          v1 * rmsInv * sn1 * siluF(zv.y));
                g2[1] = __floats2half2_rn(v2 * rmsInv * sn2 * siluF(zv.z),
                                          v3 * rmsInv * sn3 * siluF(zv.w));
            }
            *reinterpret_cast<uint2*>(gated16 + gi) = *reinterpret_cast<const uint2*>(g2);
        }
        __syncthreads();

        // 7. Update state: S = exp(G_{L-1}) * S + U_new^T @ (exp(G_{L-1} - G) * K)
        const float gLast = gChunk[L - 1];
        const float sDecay = expf(gLast);
        #pragma unroll
        for (int mr = 0; mr < 2; mr++)
            #pragma unroll
            for (int nc = 0; nc < 8; nc++)
            {
                sReg[mr][nc][0] *= sDecay;
                sReg[mr][nc][1] *= sDecay;
                sReg[mr][nc][2] *= sDecay;
                sReg[mr][nc][3] *= sDecay;
            }

        // Load K_scaled[64, 128] into sW[t * 136 + c], AND coalesced load uChunk[64, 128] into sU16[t * 136 + r]
        for (int idx = threadIdx.x; idx < 64 * 64; idx += 256)
        {
            int t = idx >> 6;
            int d2 = (idx & 63) * 2;
            __half2 h2 = __floats2half2_rn(0.0f, 0.0f);
            if (t < L)
            {
                float sc = expf(gLast - gChunk[t]);
                float2 kv = *reinterpret_cast<const float2*>(qkN + ((long long)(t0 + t) * 2 * qkRow) + qkRow + srcHead * 128 + d2);
                h2 = __floats2half2_rn(kv.x * sc, kv.y * sc);
            }
            *reinterpret_cast<__half2*>(&sW[t * 136 + d2]) = h2;
        }
        for (int idx = threadIdx.x; idx < 64 * 16; idx += 256)
        {
            int t = idx >> 4;
            int r8 = (idx & 15) * 8;
            *reinterpret_cast<uint4*>(&sU16[t * 136 + r8]) = *reinterpret_cast<const uint4*>(&uChunk[t * 128 + r8]);
        }
        __syncthreads();

        // U_new^T @ K_scaled using shared sU16 (zero uncoalesced global loads!)
        #pragma unroll
        for (int mr = 0; mr < 2; mr++)
        {
            int r0 = wg_r * 32 + mr * 16 + groupID;
            int r1 = r0 + 8;
            unsigned int uReg[8][2];
            #pragma unroll
            for (int ks = 0; ks < 8; ks++)
            {
                int kt = ks * 8 + tid * 2;
                __half2 hu0 = __halves2half2(sU16[kt * 136 + r0], sU16[(kt + 1) * 136 + r0]);
                __half2 hu1 = __halves2half2(sU16[kt * 136 + r1], sU16[(kt + 1) * 136 + r1]);
                uReg[ks][0] = *reinterpret_cast<unsigned int*>(&hu0);
                uReg[ks][1] = *reinterpret_cast<unsigned int*>(&hu1);
            }
            #pragma unroll
            for (int nc = 0; nc < 8; nc++)
            {
                #pragma unroll
                for (int ks = 0; ks < 8; ks++)
                {
                    int kr = ks * 8 + (lane & 7);
                    int kc = wg_c * 64 + nc * 8;
                    unsigned int addr = (unsigned int)__cvta_generic_to_shared(&sW[kr * 136 + kc]);
                    unsigned int b0;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x1.trans.shared.b16 {%0}, [%1];\n" : "=r"(b0) : "r"(addr));
                    asm volatile(
                        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                        : "+f"(sReg[mr][nc][0]), "+f"(sReg[mr][nc][1]), "+f"(sReg[mr][nc][2]), "+f"(sReg[mr][nc][3])
                        : "r"(uReg[ks][0]), "r"(uReg[ks][1]), "r"(b0));
                }
            }
        }
        __syncthreads();
    }

    // Write final state S back once (transposed)
    #pragma unroll
    for (int mr = 0; mr < 2; mr++)
    {
        int r0 = wg_r * 32 + mr * 16 + groupID;
        int r1 = r0 + 8;
        #pragma unroll
        for (int nc = 0; nc < 8; nc++)
        {
            int c0 = wg_c * 64 + nc * 8 + tid * 2;
            st[(c0 + 0) * 128 + r0] = sReg[mr][nc][0];
            st[(c0 + 1) * 128 + r0] = sReg[mr][nc][1];
            st[(c0 + 0) * 128 + r1] = sReg[mr][nc][2];
            st[(c0 + 1) * 128 + r1] = sReg[mr][nc][3];
        }
    }
}

extern "C" __global__ void gdn_chunk_scan(const float* __restrict__ qkN,
                                          const float* __restrict__ gammaBuf,
                                          const __half* __restrict__ M_in,
                                          __half* __restrict__ U_buf,
                                          const __half* __restrict__ W_in,
                                          const float* __restrict__ z,
                                          const int* __restrict__ zI32,
                                          const float* __restrict__ zXScale,
                                          const float* __restrict__ zWScale,
                                          const float* __restrict__ ssmNorm,
                                          float* __restrict__ state,
                                          __half* __restrict__ gated16,
                                          int m, int numChunks, int numHeads, int numKHeads,
                                          int zDim, float eps)
{
    gdn_chunk_scan_impl<false>(qkN, gammaBuf, M_in, U_buf, W_in, z, zI32, zXScale, zWScale, ssmNorm, state, gated16,
                               m, numChunks, numHeads, numKHeads, zDim, eps);
}

extern "C" __global__ void gdn_chunk_scan_sig(const float* __restrict__ qkN,
                                              const float* __restrict__ gammaBuf,
                                              const __half* __restrict__ M_in,
                                              __half* __restrict__ U_buf,
                                              const __half* __restrict__ W_in,
                                              const float* __restrict__ z,
                                              const int* __restrict__ zI32,
                                              const float* __restrict__ zXScale,
                                              const float* __restrict__ zWScale,
                                              const float* __restrict__ ssmNorm,
                                              float* __restrict__ state,
                                              __half* __restrict__ gated16,
                                              int m, int numChunks, int numHeads, int numKHeads,
                                              int zDim, float eps)
{
    gdn_chunk_scan_impl<true>(qkN, gammaBuf, M_in, U_buf, W_in, z, zI32, zXScale, zWScale, ssmNorm, state, gated16,
                              m, numChunks, numHeads, numKHeads, zDim, eps);
}
