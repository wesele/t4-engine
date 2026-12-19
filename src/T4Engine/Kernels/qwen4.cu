// Qwen4 (qwen4exp) CUDA kernels for sm_75 (Tesla T4):
//   - Batched Q8_1 quantizer + multi-token (M=1..4) __dp4a GEMVs (IQ4_XS, Q4_K, Q5_K, Q6_K_2P, Q8_0)
//   - BF16 / F32 GEMVs (PLE, Indexer, MoE router)
//   - Hyper-Connection (HC) grouped RMSNorm, pre-gated mix, post-combine, UVA TP=2 AllReduce
//   - PLE (blk.1) gate/norm + dilated causal depthwise conv (kern=4, dil=3) with snapshot
//   - GDN decode / MTP-verify step (sigmoid(z), state snapshot for rollback)
//   - MoE router (softmax + top-8 norm), decode/verify __dp4a MoE, prefill grouped MoE
//   - QSA (QK-norm + partial RoPE, paged raw/pooled indexer K, Lightning Indexer, radix top-512, sparse gated GQA)
#include <cuda_fp16.h>

typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint;
typedef long long int64_t;

#define INF_F (__int_as_float(0x7f800000))
#define NINF_F (__int_as_float(0xff800000))
#define KV_PAGE_SIZE 256
#define IDX_POOL_PAGE_SIZE 64

__constant__ int8_t c_iq4nl[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

__device__ __forceinline__ float h2f(__half h) { return __half2float(h); }
__device__ __forceinline__ float bf16_to_f(uint16_t u) { return __int_as_float(((int)u) << 16); }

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

__device__ __forceinline__ float warp_sum(float v)
{
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_sum_all(float v)
{
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

template<int NW>
__device__ __forceinline__ float blockReduceSum(float v, float* red)
{
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) red[wid] = v;
    __syncthreads();
    if (wid == 0)
    {
        v = (lane < NW) ? red[lane] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (lane == 0) red[0] = v;
    }
    __syncthreads();
    float out = red[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ int get_scale_min_k4(const uint8_t* s, int index)
{
    if (index < 4) return s[index] & 0x3F;
    return (s[index + 4] & 0x0F) | ((s[index - 4] >> 6) << 4);
}

__device__ __forceinline__ int get_min_k4(const uint8_t* s, int index)
{
    if (index < 4) return s[index + 4] & 0x3F;
    return (s[index + 4] >> 4) | ((s[index] >> 6) << 4);
}

__device__ __forceinline__ void unpack_k4_hdr(uint4 hdr, int sub, float& dsOut, float& dmOut)
{
    float d = h2f(__ushort_as_half((uint16_t)(hdr.x & 0xFFFFu)));
    float dmin = h2f(__ushort_as_half((uint16_t)(hdr.x >> 16)));
    unsigned int sc, mn;
    if (sub < 4)
    {
        int sh = sub * 8;
        sc = (hdr.y >> sh) & 0x3Fu;
        mn = (hdr.z >> sh) & 0x3Fu;
    }
    else
    {
        int sh = (sub - 4) * 8;
        sc = ((hdr.w >> sh) & 0x0Fu) | (((hdr.y >> (sh + 6)) & 0x03u) << 4);
        mn = ((hdr.w >> (sh + 4)) & 0x0Fu) | (((hdr.z >> (sh + 6)) & 0x03u) << 4);
    }
    dsOut = d * (float)sc;
    dmOut = dmin * (float)mn;
}

// =====================================================================
// 1. Batched Q8_1 Activation Quantizer (sequential layout xqSeq + xmeta)
// =====================================================================

extern "C" __global__ void q4_quantize_x_q8_1_batch(
    const float* __restrict__ x,
    uint2* __restrict__ xqSeq,
    float2* __restrict__ xmeta,
    int m, int cols)
{
    __shared__ int sh[8][32];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nB = cols >> 5;
    const int tb = blockIdx.x * 8 + warp;
    if (tb >= m * nB) return;

    float xv = __ldg(x + (long long)tb * 32 + lane);
    float mx = fabsf(xv);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));

    float dx = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
    float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    int q = __float2int_rn(xv * inv);
    if (q > 127) q = 127;
    if (q < -127) q = -127;

    int qs = q;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) qs += __shfl_xor_sync(0xffffffffu, qs, o);
    if (lane == 0) xmeta[tb] = make_float2(dx, dx * (float)qs);

    sh[warp][lane] = q;
    __syncwarp();
    if (lane < 4)
    {
        int o = lane * 8;
        unsigned int sq0 = (unsigned int)(sh[warp][o + 0] & 0xFF)
                         | ((unsigned int)(sh[warp][o + 1] & 0xFF) << 8)
                         | ((unsigned int)(sh[warp][o + 2] & 0xFF) << 16)
                         | ((unsigned int)(sh[warp][o + 3] & 0xFF) << 24);
        unsigned int sq1 = (unsigned int)(sh[warp][o + 4] & 0xFF)
                         | ((unsigned int)(sh[warp][o + 5] & 0xFF) << 8)
                         | ((unsigned int)(sh[warp][o + 6] & 0xFF) << 16)
                         | ((unsigned int)(sh[warp][o + 7] & 0xFF) << 24);
        xqSeq[tb * 4 + lane] = make_uint2(sq0, sq1);
    }
}

// =====================================================================
// 2. Multi-token (M=1..4) __dp4a & BF16/F32 GEMVs
// =====================================================================

// ---- Q8_0 __dp4a GEMV (1 warp per row, 8 warps/block) ----
extern "C" __global__ void q4_gemv_dp4a_q8_0(
    const uint8_t* __restrict__ W,
    const uint2* __restrict__ xqSeq,
    const float2* __restrict__ xmeta,
    float* __restrict__ y,
    int rows, int cols, long long rowBytes, int m)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= rows) return;

    const uint8_t* wr = W + (long long)row * rowBytes;
    const int nB = cols >> 5;
    const int xStride = nB * 4;
    const int b0 = lane >> 2;
    const int p8 = (lane & 3) * 8;

    float acc[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int b = b0; b < nB; b += 8)
    {
        const uint8_t* blk = wr + (long long)b * 34;
        float d = h2f(__ldg(reinterpret_cast<const __half*>(blk)));
        const uint16_t* p16 = reinterpret_cast<const uint16_t*>(blk + 2 + p8);
        unsigned int w0 = (unsigned int)__ldg(p16) | ((unsigned int)__ldg(p16 + 1) << 16);
        unsigned int w1 = (unsigned int)__ldg(p16 + 2) | ((unsigned int)__ldg(p16 + 3) << 16);

        for (int t = 0; t < m; t++)
        {
            uint2 xq = __ldg(xqSeq + t * xStride + b * 4 + (lane & 3));
            int sumi = __dp4a((int)w0, (int)xq.x, 0);
            sumi = __dp4a((int)w1, (int)xq.y, sumi);
            sumi += __shfl_xor_sync(0xffffffffu, sumi, 1);
            sumi += __shfl_xor_sync(0xffffffffu, sumi, 2);
            if ((lane & 3) == 0)
            {
                float dx = __ldg(xmeta + t * nB + b).x;
                acc[t] += d * dx * (float)sumi;
            }
        }
    }
    for (int t = 0; t < m; t++)
    {
        float s = warp_sum(acc[t]);
        if (lane == 0) y[(long long)t * rows + row] = s;
    }
}

// ---- Q8_0 2-plane repack, prefill dequant, and coalesced uint4/uint2 __dp4a GEMV ----
extern "C" __global__ void q4_repack_q8_0_2p(
    const uint8_t* __restrict__ src,
    int8_t* __restrict__ pq,
    __half* __restrict__ psc,
    int rows, int cols, long long rowBytes)
{
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int nB = cols >> 5;
    if (tid >= (long long)rows * nB) return;
    long long row = tid / nB;
    int b = (int)(tid - row * nB);
    const uint8_t* blk = src + row * rowBytes + (long long)b * 34;
    psc[tid] = *reinterpret_cast<const __half*>(blk);
    const uint16_t* s16 = reinterpret_cast<const uint16_t*>(blk + 2);
    uint d[8];
    #pragma unroll
    for (int i = 0; i < 8; i++)
        d[i] = (uint)s16[2 * i] | ((uint)s16[2 * i + 1] << 16);
    uint4* dst = reinterpret_cast<uint4*>(pq + row * cols + (long long)b * 32);
    dst[0] = make_uint4(d[0], d[1], d[2], d[3]);
    dst[1] = make_uint4(d[4], d[5], d[6], d[7]);
}

extern "C" __global__ void q4_deq_q8_0_2p_f16(
    const int8_t* __restrict__ pq,
    const __half* __restrict__ psc,
    __half* __restrict__ out,
    int rows, int cols)
{
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int gpr = cols >> 4;
    if (tid >= (long long)rows * gpr) return;
    long long row = tid / gpr;
    int g = (int)(tid - row * gpr);
    float d = h2f(__ldg(psc + row * (cols >> 5) + (g >> 1)));
    uint4 q = __ldg(reinterpret_cast<const uint4*>(pq + row * cols + (long long)g * 16));
    const int8_t* qb = reinterpret_cast<const int8_t*>(&q);
    __half2 h[8];
    #pragma unroll
    for (int i = 0; i < 8; i++)
        h[i] = __floats2half2_rn(d * (float)qb[2 * i], d * (float)qb[2 * i + 1]);
    uint4* o4 = reinterpret_cast<uint4*>(out + row * cols + (long long)g * 16);
    o4[0] = make_uint4(*reinterpret_cast<unsigned int*>(&h[0]), *reinterpret_cast<unsigned int*>(&h[1]),
                       *reinterpret_cast<unsigned int*>(&h[2]), *reinterpret_cast<unsigned int*>(&h[3]));
    o4[1] = make_uint4(*reinterpret_cast<unsigned int*>(&h[4]), *reinterpret_cast<unsigned int*>(&h[5]),
                       *reinterpret_cast<unsigned int*>(&h[6]), *reinterpret_cast<unsigned int*>(&h[7]));
}

// Q8_0 2-plane __dp4a GEMV (2 rows/warp, 16-byte coalesced uint4 loads, for cols >= 512)
template<int M>
__device__ __forceinline__ void q4_gemv_dp4a_q8_0_2p_x2_impl(
    const int8_t* __restrict__ PQ,
    const __half* __restrict__ PSC,
    const uint2* __restrict__ xqSeq,
    const float2* __restrict__ xmeta,
    float* __restrict__ y,
    int rows, int cols)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nWarps = blockDim.x >> 5;
    const int row0 = (blockIdx.x * nWarps + warp) * 2;
    if (row0 >= rows) return;
    const int row1 = row0 + 1;
    const bool hasB = row1 < rows;

    const int n16 = cols >> 4;
    const int nB = cols >> 5;
    const int xStride = nB * 4;
    const uint4* pqA = reinterpret_cast<const uint4*>(PQ + (long long)row0 * cols);
    const uint4* pqB = reinterpret_cast<const uint4*>(PQ + (long long)row1 * cols);
    const __half* scA = PSC + (long long)row0 * nB;
    const __half* scB = PSC + (long long)row1 * nB;

    float accA[M];
    float accB[M];
    #pragma unroll
    for (int t = 0; t < M; t++) { accA[t] = 0.f; accB[t] = 0.f; }
    for (int j = lane; j < n16; j += 32)
    {
        int b = j >> 1;
        int hb = j & 1;
        uint4 wA = __ldg(pqA + j);
        float dA = h2f(__ldg(scA + b));
        uint4 wB = hasB ? __ldg(pqB + j) : make_uint4(0, 0, 0, 0);
        float dB = hasB ? h2f(__ldg(scB + b)) : 0.0f;

        #pragma unroll
        for (int t = 0; t < M; t++)
        {
            const uint2* xqp = xqSeq + t * xStride + b * 4 + hb * 2;
            uint2 xq0 = __ldg(xqp);
            uint2 xq1 = __ldg(xqp + 1);
            float dx = __ldg(xmeta + t * nB + b).x;
            int sA = __dp4a((int)wA.x, (int)xq0.x, 0);
            sA = __dp4a((int)wA.y, (int)xq0.y, sA);
            sA = __dp4a((int)wA.z, (int)xq1.x, sA);
            sA = __dp4a((int)wA.w, (int)xq1.y, sA);
            accA[t] += dA * dx * (float)sA;
            if (hasB)
            {
                int sB = __dp4a((int)wB.x, (int)xq0.x, 0);
                sB = __dp4a((int)wB.y, (int)xq0.y, sB);
                sB = __dp4a((int)wB.z, (int)xq1.x, sB);
                sB = __dp4a((int)wB.w, (int)xq1.y, sB);
                accB[t] += dB * dx * (float)sB;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < M; t++)
    {
        float sA = warp_sum(accA[t]);
        if (lane == 0) y[(long long)t * rows + row0] = sA;
        if (hasB)
        {
            float sB = warp_sum(accB[t]);
            if (lane == 0) y[(long long)t * rows + row1] = sB;
        }
    }
}

extern "C" __global__ void q4_gemv_dp4a_q8_0_2p_x2_m1(const int8_t* __restrict__ PQ, const __half* __restrict__ PSC, const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta, float* __restrict__ y, int rows, int cols) { q4_gemv_dp4a_q8_0_2p_x2_impl<1>(PQ, PSC, xqSeq, xmeta, y, rows, cols); }
extern "C" __global__ void q4_gemv_dp4a_q8_0_2p_x2_m2(const int8_t* __restrict__ PQ, const __half* __restrict__ PSC, const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta, float* __restrict__ y, int rows, int cols) { q4_gemv_dp4a_q8_0_2p_x2_impl<2>(PQ, PSC, xqSeq, xmeta, y, rows, cols); }
extern "C" __global__ void q4_gemv_dp4a_q8_0_2p_x2_m3(const int8_t* __restrict__ PQ, const __half* __restrict__ PSC, const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta, float* __restrict__ y, int rows, int cols) { q4_gemv_dp4a_q8_0_2p_x2_impl<3>(PQ, PSC, xqSeq, xmeta, y, rows, cols); }
extern "C" __global__ void q4_gemv_dp4a_q8_0_2p_x2_m4(const int8_t* __restrict__ PQ, const __half* __restrict__ PSC, const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta, float* __restrict__ y, int rows, int cols) { q4_gemv_dp4a_q8_0_2p_x2_impl<4>(PQ, PSC, xqSeq, xmeta, y, rows, cols); }
extern "C" __global__ void q4_gemv_dp4a_q8_0_2p_x2_m5(const int8_t* __restrict__ PQ, const __half* __restrict__ PSC, const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta, float* __restrict__ y, int rows, int cols) { q4_gemv_dp4a_q8_0_2p_x2_impl<5>(PQ, PSC, xqSeq, xmeta, y, rows, cols); }
extern "C" __global__ void q4_gemv_dp4a_q8_0_2p_x2_m6(const int8_t* __restrict__ PQ, const __half* __restrict__ PSC, const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta, float* __restrict__ y, int rows, int cols) { q4_gemv_dp4a_q8_0_2p_x2_impl<6>(PQ, PSC, xqSeq, xmeta, y, rows, cols); }

// Q8_0 2-plane __dp4a GEMV (2 rows/warp, 8-byte uint2 loads, keeps all 32 lanes active for cols == 256)
template<int M>
__device__ __forceinline__ void q4_gemv_dp4a_q8_0_2p_small_impl(
    const int8_t* __restrict__ PQ,
    const __half* __restrict__ PSC,
    const uint2* __restrict__ xqSeq,
    const float2* __restrict__ xmeta,
    float* __restrict__ y,
    int rows, int cols)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nWarps = blockDim.x >> 5;
    const int row0 = (blockIdx.x * nWarps + warp) * 2;
    if (row0 >= rows) return;
    const int row1 = row0 + 1;
    const bool hasB = row1 < rows;

    const int n8 = cols >> 3;
    const int nB = cols >> 5;
    const int xStride = nB * 4;
    const uint2* pqA = reinterpret_cast<const uint2*>(PQ + (long long)row0 * cols);
    const uint2* pqB = reinterpret_cast<const uint2*>(PQ + (long long)row1 * cols);
    const __half* scA = PSC + (long long)row0 * nB;
    const __half* scB = PSC + (long long)row1 * nB;

    float accA[M];
    float accB[M];
    #pragma unroll
    for (int t = 0; t < M; t++) { accA[t] = 0.f; accB[t] = 0.f; }
    for (int j = lane; j < n8; j += 32)
    {
        int b = j >> 2;
        uint2 wA = __ldg(pqA + j);
        float dA = h2f(__ldg(scA + b));
        uint2 wB = hasB ? __ldg(pqB + j) : make_uint2(0, 0);
        float dB = hasB ? h2f(__ldg(scB + b)) : 0.0f;

        #pragma unroll
        for (int t = 0; t < M; t++)
        {
            uint2 xq = __ldg(xqSeq + t * xStride + j);
            float dx = __ldg(xmeta + t * nB + b).x;
            int sA = __dp4a((int)wA.x, (int)xq.x, 0);
            sA = __dp4a((int)wA.y, (int)xq.y, sA);
            accA[t] += dA * dx * (float)sA;
            if (hasB)
            {
                int sB = __dp4a((int)wB.x, (int)xq.x, 0);
                sB = __dp4a((int)wB.y, (int)xq.y, sB);
                accB[t] += dB * dx * (float)sB;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < M; t++)
    {
        float sA = warp_sum(accA[t]);
        if (lane == 0) y[(long long)t * rows + row0] = sA;
        if (hasB)
        {
            float sB = warp_sum(accB[t]);
            if (lane == 0) y[(long long)t * rows + row1] = sB;
        }
    }
}

extern "C" __global__ void q4_gemv_dp4a_q8_0_2p_small_m1(const int8_t* __restrict__ PQ, const __half* __restrict__ PSC, const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta, float* __restrict__ y, int rows, int cols) { q4_gemv_dp4a_q8_0_2p_small_impl<1>(PQ, PSC, xqSeq, xmeta, y, rows, cols); }
extern "C" __global__ void q4_gemv_dp4a_q8_0_2p_small_m2(const int8_t* __restrict__ PQ, const __half* __restrict__ PSC, const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta, float* __restrict__ y, int rows, int cols) { q4_gemv_dp4a_q8_0_2p_small_impl<2>(PQ, PSC, xqSeq, xmeta, y, rows, cols); }
extern "C" __global__ void q4_gemv_dp4a_q8_0_2p_small_m3(const int8_t* __restrict__ PQ, const __half* __restrict__ PSC, const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta, float* __restrict__ y, int rows, int cols) { q4_gemv_dp4a_q8_0_2p_small_impl<3>(PQ, PSC, xqSeq, xmeta, y, rows, cols); }
extern "C" __global__ void q4_gemv_dp4a_q8_0_2p_small_m4(const int8_t* __restrict__ PQ, const __half* __restrict__ PSC, const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta, float* __restrict__ y, int rows, int cols) { q4_gemv_dp4a_q8_0_2p_small_impl<4>(PQ, PSC, xqSeq, xmeta, y, rows, cols); }
extern "C" __global__ void q4_gemv_dp4a_q8_0_2p_small_m5(const int8_t* __restrict__ PQ, const __half* __restrict__ PSC, const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta, float* __restrict__ y, int rows, int cols) { q4_gemv_dp4a_q8_0_2p_small_impl<5>(PQ, PSC, xqSeq, xmeta, y, rows, cols); }
extern "C" __global__ void q4_gemv_dp4a_q8_0_2p_small_m6(const int8_t* __restrict__ PQ, const __half* __restrict__ PSC, const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta, float* __restrict__ y, int rows, int cols) { q4_gemv_dp4a_q8_0_2p_small_impl<6>(PQ, PSC, xqSeq, xmeta, y, rows, cols); }

// Q8_0 2-plane multi-warp-per-row GEMV (1 row/block, 4 or 8 warps/block) for low-row / wide-col matrices (e.g. 260x8192, 64x2048)
template<int M>
__device__ __forceinline__ void q4_gemv_dp4a_q8_0_2p_mw_impl(
    const int8_t* __restrict__ PQ,
    const __half* __restrict__ PSC,
    const uint2* __restrict__ xqSeq,
    const float2* __restrict__ xmeta,
    float* __restrict__ y,
    int rows, int cols)
{
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nWarps = blockDim.x >> 5;
    const int nB = cols >> 5;
    const int xStride = nB * 4;
    const __half* sc = PSC + (long long)row * nB;
    __shared__ float red[M][8];

    float acc[M];
    #pragma unroll
    for (int t = 0; t < M; t++) acc[t] = 0.f;
    if (cols >= 4096)
    {
        const int n16 = cols >> 4;
        const uint4* pq = reinterpret_cast<const uint4*>(PQ + (long long)row * cols);
        for (int j = threadIdx.x; j < n16; j += blockDim.x)
        {
            int b = j >> 1;
            int hb = j & 1;
            uint4 w = __ldg(pq + j);
            float d = h2f(__ldg(sc + b));
            #pragma unroll
            for (int t = 0; t < M; t++)
            {
                uint4 xq = __ldg(reinterpret_cast<const uint4*>(xqSeq + t * xStride + b * 4 + hb * 2));
                float dx = __ldg(xmeta + t * nB + b).x;
                int s = __dp4a((int)w.x, (int)xq.x, 0);
                s = __dp4a((int)w.y, (int)xq.y, s);
                s = __dp4a((int)w.z, (int)xq.z, s);
                s = __dp4a((int)w.w, (int)xq.w, s);
                acc[t] += d * dx * (float)s;
            }
        }
    }
    else
    {
        const int n8 = cols >> 3;
        const uint2* pq = reinterpret_cast<const uint2*>(PQ + (long long)row * cols);
        for (int j = threadIdx.x; j < n8; j += blockDim.x)
        {
            int b = j >> 2;
            uint2 w = __ldg(pq + j);
            float d = h2f(__ldg(sc + b));
            #pragma unroll
            for (int t = 0; t < M; t++)
            {
                uint2 xq = __ldg(xqSeq + t * xStride + j);
                float dx = __ldg(xmeta + t * nB + b).x;
                int s = __dp4a((int)w.x, (int)xq.x, 0);
                s = __dp4a((int)w.y, (int)xq.y, s);
                acc[t] += d * dx * (float)s;
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < M; t++)
    {
        float s = warp_sum(acc[t]);
        if (lane == 0) red[t][warp] = s;
    }
    __syncthreads();
    if (threadIdx.x < M)
    {
        float tot = 0.0f;
        for (int w = 0; w < nWarps; w++) tot += red[threadIdx.x][w];
        y[(long long)threadIdx.x * rows + row] = tot;
    }
}

extern "C" __global__ void q4_gemv_dp4a_q8_0_2p_mw_m1(const int8_t* __restrict__ PQ, const __half* __restrict__ PSC, const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta, float* __restrict__ y, int rows, int cols) { q4_gemv_dp4a_q8_0_2p_mw_impl<1>(PQ, PSC, xqSeq, xmeta, y, rows, cols); }
extern "C" __global__ void q4_gemv_dp4a_q8_0_2p_mw_m2(const int8_t* __restrict__ PQ, const __half* __restrict__ PSC, const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta, float* __restrict__ y, int rows, int cols) { q4_gemv_dp4a_q8_0_2p_mw_impl<2>(PQ, PSC, xqSeq, xmeta, y, rows, cols); }
extern "C" __global__ void q4_gemv_dp4a_q8_0_2p_mw_m3(const int8_t* __restrict__ PQ, const __half* __restrict__ PSC, const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta, float* __restrict__ y, int rows, int cols) { q4_gemv_dp4a_q8_0_2p_mw_impl<3>(PQ, PSC, xqSeq, xmeta, y, rows, cols); }
extern "C" __global__ void q4_gemv_dp4a_q8_0_2p_mw_m4(const int8_t* __restrict__ PQ, const __half* __restrict__ PSC, const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta, float* __restrict__ y, int rows, int cols) { q4_gemv_dp4a_q8_0_2p_mw_impl<4>(PQ, PSC, xqSeq, xmeta, y, rows, cols); }
extern "C" __global__ void q4_gemv_dp4a_q8_0_2p_mw_m5(const int8_t* __restrict__ PQ, const __half* __restrict__ PSC, const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta, float* __restrict__ y, int rows, int cols) { q4_gemv_dp4a_q8_0_2p_mw_impl<5>(PQ, PSC, xqSeq, xmeta, y, rows, cols); }
extern "C" __global__ void q4_gemv_dp4a_q8_0_2p_mw_m6(const int8_t* __restrict__ PQ, const __half* __restrict__ PSC, const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta, float* __restrict__ y, int rows, int cols) { q4_gemv_dp4a_q8_0_2p_mw_impl<6>(PQ, PSC, xqSeq, xmeta, y, rows, cols); }

// ---- Fused Shared Expert Gate + Up + SiLU (Q8_0 2-plane, 1 row/block, 128 threads, uint4 loads, m=1..4) ----
template<int M>
__device__ __forceinline__ void q4_sh_gate_up_silu_q8_2p_impl(
    const int8_t* __restrict__ PG, const __half* __restrict__ SG,
    const int8_t* __restrict__ PU, const __half* __restrict__ SU,
    const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta,
    float* __restrict__ y, int rows, int cols)
{
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nWarps = blockDim.x >> 5;
    const int nB = cols >> 5;
    const int xStride = nB * 4;
    const int n16 = cols >> 4;
    const uint4* pg = reinterpret_cast<const uint4*>(PG + (long long)row * cols);
    const uint4* pu = reinterpret_cast<const uint4*>(PU + (long long)row * cols);
    const __half* sg = SG + (long long)row * nB;
    const __half* su = SU + (long long)row * nB;
    __shared__ float redG[M][8], redU[M][8];

    float accG[M], accU[M];
    #pragma unroll
    for (int t = 0; t < M; t++) { accG[t] = 0.f; accU[t] = 0.f; }
    for (int j = threadIdx.x; j < n16; j += blockDim.x)
    {
        int b = j >> 1;
        int hb = j & 1;
        uint4 wg = __ldg(pg + j);
        uint4 wu = __ldg(pu + j);
        float dg = h2f(__ldg(sg + b));
        float du = h2f(__ldg(su + b));
        #pragma unroll
        for (int t = 0; t < M; t++)
        {
            uint4 xq = __ldg(reinterpret_cast<const uint4*>(xqSeq + t * xStride + b * 4 + hb * 2));
            float dx = __ldg(xmeta + t * nB + b).x;
            int sG = __dp4a((int)wg.x, (int)xq.x, 0);
            sG = __dp4a((int)wg.y, (int)xq.y, sG);
            sG = __dp4a((int)wg.z, (int)xq.z, sG);
            sG = __dp4a((int)wg.w, (int)xq.w, sG);
            int sU = __dp4a((int)wu.x, (int)xq.x, 0);
            sU = __dp4a((int)wu.y, (int)xq.y, sU);
            sU = __dp4a((int)wu.z, (int)xq.z, sU);
            sU = __dp4a((int)wu.w, (int)xq.w, sU);
            accG[t] += dg * dx * (float)sG;
            accU[t] += du * dx * (float)sU;
        }
    }
    #pragma unroll
    for (int t = 0; t < M; t++)
    {
        float g = warp_sum(accG[t]);
        float u = warp_sum(accU[t]);
        if (lane == 0) { redG[t][warp] = g; redU[t][warp] = u; }
    }
    __syncthreads();
    if (threadIdx.x < M)
    {
        float totG = 0.0f, totU = 0.0f;
        for (int w = 0; w < nWarps; w++) { totG += redG[threadIdx.x][w]; totU += redU[threadIdx.x][w]; }
        y[(long long)threadIdx.x * rows + row] = siluF(totG) * totU;
    }
}

extern "C" __global__ void q4_sh_gate_up_silu_q8_2p_m1(const int8_t* __restrict__ PG, const __half* __restrict__ SG, const int8_t* __restrict__ PU, const __half* __restrict__ SU, const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta, float* __restrict__ y, int rows, int cols) { q4_sh_gate_up_silu_q8_2p_impl<1>(PG, SG, PU, SU, xqSeq, xmeta, y, rows, cols); }
extern "C" __global__ void q4_sh_gate_up_silu_q8_2p_m2(const int8_t* __restrict__ PG, const __half* __restrict__ SG, const int8_t* __restrict__ PU, const __half* __restrict__ SU, const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta, float* __restrict__ y, int rows, int cols) { q4_sh_gate_up_silu_q8_2p_impl<2>(PG, SG, PU, SU, xqSeq, xmeta, y, rows, cols); }
extern "C" __global__ void q4_sh_gate_up_silu_q8_2p_m3(const int8_t* __restrict__ PG, const __half* __restrict__ SG, const int8_t* __restrict__ PU, const __half* __restrict__ SU, const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta, float* __restrict__ y, int rows, int cols) { q4_sh_gate_up_silu_q8_2p_impl<3>(PG, SG, PU, SU, xqSeq, xmeta, y, rows, cols); }
extern "C" __global__ void q4_sh_gate_up_silu_q8_2p_m4(const int8_t* __restrict__ PG, const __half* __restrict__ SG, const int8_t* __restrict__ PU, const __half* __restrict__ SU, const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta, float* __restrict__ y, int rows, int cols) { q4_sh_gate_up_silu_q8_2p_impl<4>(PG, SG, PU, SU, xqSeq, xmeta, y, rows, cols); }
extern "C" __global__ void q4_sh_gate_up_silu_q8_2p_m5(const int8_t* __restrict__ PG, const __half* __restrict__ SG, const int8_t* __restrict__ PU, const __half* __restrict__ SU, const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta, float* __restrict__ y, int rows, int cols) { q4_sh_gate_up_silu_q8_2p_impl<5>(PG, SG, PU, SU, xqSeq, xmeta, y, rows, cols); }
extern "C" __global__ void q4_sh_gate_up_silu_q8_2p_m6(const int8_t* __restrict__ PG, const __half* __restrict__ SG, const int8_t* __restrict__ PU, const __half* __restrict__ SU, const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta, float* __restrict__ y, int rows, int cols) { q4_sh_gate_up_silu_q8_2p_impl<6>(PG, SG, PU, SU, xqSeq, xmeta, y, rows, cols); }

// ---- Q5_K __dp4a GEMV (1 warp per row, 8 warps/block — optimal register pressure on sm_75) ----
template<int M>
__device__ __forceinline__ void q4_gemv_dp4a_q5_k_impl(
    const uint8_t* __restrict__ W,
    const uint2* __restrict__ xqSeq,
    const float2* __restrict__ xmeta,
    float* __restrict__ y,
    int rows, int cols, long long rowBytes)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= rows) return;

    const uint8_t* wr = W + (long long)row * rowBytes;
    const int nsb = cols >> 8;
    const int nB = cols >> 5;
    const int xStride = nB * 4;
    const int sub = lane >> 2;
    const int posB = (lane & 3) * 8;
    const int sh = (sub & 1) * 4;

    float acc[M];
    #pragma unroll
    for (int t = 0; t < M; t++) acc[t] = 0.f;
    for (int sb = 0; sb < nsb; sb++)
    {
        const uint8_t* w = wr + (long long)sb * 176;
        uint4 hdr = __ldg(reinterpret_cast<const uint4*>(w));
        float ds, dm;
        unpack_k4_hdr(hdr, sub, ds, dm);
        uint2 q01 = __ldg(reinterpret_cast<const uint2*>(w + 48 + (sub >> 1) * 32 + posB));
        uint2 h01 = __ldg(reinterpret_cast<const uint2*>(w + 16 + posB));
        unsigned int v0 = ((q01.x >> sh) & 0x0F0F0F0Fu) | (((h01.x >> sub) & 0x01010101u) << 4);
        unsigned int v1 = ((q01.y >> sh) & 0x0F0F0F0Fu) | (((h01.y >> sub) & 0x01010101u) << 4);
        int b = sb * 8 + sub;

        #pragma unroll
        for (int t = 0; t < M; t++)
        {
            uint2 xq = __ldg(xqSeq + t * xStride + b * 4 + (lane & 3));
            int sumi = __dp4a((int)v0, (int)xq.x, 0);
            sumi = __dp4a((int)v1, (int)xq.y, sumi);
            float2 xm = __ldg(xmeta + t * nB + b);
            acc[t] += ds * xm.x * (float)sumi - ((lane & 3) == 0 ? dm * xm.y : 0.0f);
        }
    }
    #pragma unroll
    for (int t = 0; t < M; t++)
    {
        float s = warp_sum(acc[t]);
        if (lane == 0) y[(long long)t * rows + row] = s;
    }
}

extern "C" __global__ void q4_gemv_dp4a_q5_k_m1(const uint8_t* __restrict__ W, const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta, float* __restrict__ y, int rows, int cols, long long rowBytes) { q4_gemv_dp4a_q5_k_impl<1>(W, xqSeq, xmeta, y, rows, cols, rowBytes); }
extern "C" __global__ void q4_gemv_dp4a_q5_k_m2(const uint8_t* __restrict__ W, const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta, float* __restrict__ y, int rows, int cols, long long rowBytes) { q4_gemv_dp4a_q5_k_impl<2>(W, xqSeq, xmeta, y, rows, cols, rowBytes); }
extern "C" __global__ void q4_gemv_dp4a_q5_k_m3(const uint8_t* __restrict__ W, const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta, float* __restrict__ y, int rows, int cols, long long rowBytes) { q4_gemv_dp4a_q5_k_impl<3>(W, xqSeq, xmeta, y, rows, cols, rowBytes); }
extern "C" __global__ void q4_gemv_dp4a_q5_k_m4(const uint8_t* __restrict__ W, const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta, float* __restrict__ y, int rows, int cols, long long rowBytes) { q4_gemv_dp4a_q5_k_impl<4>(W, xqSeq, xmeta, y, rows, cols, rowBytes); }
extern "C" __global__ void q4_gemv_dp4a_q5_k_m5(const uint8_t* __restrict__ W, const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta, float* __restrict__ y, int rows, int cols, long long rowBytes) { q4_gemv_dp4a_q5_k_impl<5>(W, xqSeq, xmeta, y, rows, cols, rowBytes); }
extern "C" __global__ void q4_gemv_dp4a_q5_k_m6(const uint8_t* __restrict__ W, const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta, float* __restrict__ y, int rows, int cols, long long rowBytes) { q4_gemv_dp4a_q5_k_impl<6>(W, xqSeq, xmeta, y, rows, cols, rowBytes); }

// ---- Q6_K 2-plane (mode 5) __dp4a GEMV for m=1..4 (unpack hoisted outside M loop!) ----
__device__ __forceinline__ void unpack_q6_8(unsigned int l, unsigned int h, unsigned int &w0s, unsigned int &w1s)
{
    unsigned int t0 = (l & 0x00FFu) | ((l & 0xFF00u) << 8);
    unsigned int lo03 = (t0 & 0x000F000Fu) | ((t0 & 0x00F000F0u) << 4);
    unsigned int hb0 = h & 0xFFu;
    unsigned int ht0 = (hb0 & 0x0Fu) | ((hb0 & 0xF0u) << 12);
    unsigned int hi03 = ((ht0 & 0x00030003u) << 4) | ((ht0 & 0x000C000Cu) << 10);
    unsigned int w0 = lo03 | hi03;
    w0s = (w0 & 0x1F1F1F1Fu) | ((~w0 & 0x20202020u) * 7u);

    unsigned int lh = l >> 16;
    unsigned int t1 = (lh & 0x00FFu) | ((lh & 0xFF00u) << 8);
    unsigned int lo47 = (t1 & 0x000F000Fu) | ((t1 & 0x00F000F0u) << 4);
    unsigned int hb1 = (h >> 8) & 0xFFu;
    unsigned int ht1 = (hb1 & 0x0Fu) | ((hb1 & 0xF0u) << 12);
    unsigned int hi47 = ((ht1 & 0x00030003u) << 4) | ((ht1 & 0x000C000Cu) << 10);
    unsigned int w1 = lo47 | hi47;
    w1s = (w1 & 0x1F1F1F1Fu) | ((~w1 & 0x20202020u) * 7u);
}

template<int M>
__device__ __forceinline__ void q4_gemv_dp4a_q6_k_2p_impl(
    const uint8_t* __restrict__ Q, const __half* __restrict__ SC,
    const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta,
    float* __restrict__ y, int rows, int cols, long long loRowBytes)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp) * 2;
    if (row0 >= rows) return;
    const int row1 = row0 + 1;
    const bool hasB = row1 < rows;

    const unsigned int* loA = (const unsigned int*)(Q + (long long)row0 * loRowBytes);
    const unsigned int* loB = loA + (loRowBytes >> 2);
    const unsigned short* hiA = (const unsigned short*)(Q + (long long)rows * loRowBytes + (long long)row0 * (loRowBytes >> 1));
    const unsigned short* hiB = (const unsigned short*)(Q + (long long)rows * loRowBytes + (long long)row1 * (loRowBytes >> 1));
    const __half* scA = SC + (long long)row0 * (cols >> 4);
    const __half* scB = scA + (cols >> 4);
    const int nJ = cols >> 3;
    const int nB = cols >> 5;
    const int xStride = nB * 4;

    float accA[M];
    float accB[M];
    #pragma unroll
    for (int t = 0; t < M; t++) { accA[t] = 0.f; accB[t] = 0.f; }
    for (int j = lane; j < nJ; j += 32)
    {
        unsigned int lA = __ldg(loA + j);
        unsigned int hA = (unsigned int)__ldg(hiA + j);
        float dsA = h2f(__ldg(scA + (j >> 1)));
        unsigned int wA0, wA1;
        unpack_q6_8(lA, hA, wA0, wA1);

        unsigned int wB0 = 0, wB1 = 0;
        float dsB = 0.f;
        if (hasB)
        {
            unsigned int lB = __ldg(loB + j);
            unsigned int hB = (unsigned int)__ldg(hiB + j);
            dsB = h2f(__ldg(scB + (j >> 1)));
            unpack_q6_8(lB, hB, wB0, wB1);
        }
        #pragma unroll
        for (int t = 0; t < M; t++)
        {
            uint2 xq = __ldg(xqSeq + t * xStride + j);
            float dx = __ldg(xmeta + t * nB + (j >> 2)).x;
            int sA = __dp4a((int)wA0, (int)xq.x, 0);
            sA = __dp4a((int)wA1, (int)xq.y, sA);
            accA[t] += dsA * dx * (float)sA;
            if (hasB)
            {
                int sB = __dp4a((int)wB0, (int)xq.x, 0);
                sB = __dp4a((int)wB1, (int)xq.y, sB);
                accB[t] += dsB * dx * (float)sB;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < M; t++)
    {
        float sA = warp_sum(accA[t]);
        if (lane == 0) y[(long long)t * rows + row0] = sA;
        if (hasB)
        {
            float sB = warp_sum(accB[t]);
            if (lane == 0) y[(long long)t * rows + row1] = sB;
        }
    }
}

extern "C" __global__ void q4_gemv_dp4a_q6_k_2p_m1(const uint8_t* __restrict__ Q, const __half* __restrict__ SC, const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta, float* __restrict__ y, int rows, int cols, long long loRowBytes) { q4_gemv_dp4a_q6_k_2p_impl<1>(Q, SC, xqSeq, xmeta, y, rows, cols, loRowBytes); }
extern "C" __global__ void q4_gemv_dp4a_q6_k_2p_m2(const uint8_t* __restrict__ Q, const __half* __restrict__ SC, const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta, float* __restrict__ y, int rows, int cols, long long loRowBytes) { q4_gemv_dp4a_q6_k_2p_impl<2>(Q, SC, xqSeq, xmeta, y, rows, cols, loRowBytes); }
extern "C" __global__ void q4_gemv_dp4a_q6_k_2p_m3(const uint8_t* __restrict__ Q, const __half* __restrict__ SC, const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta, float* __restrict__ y, int rows, int cols, long long loRowBytes) { q4_gemv_dp4a_q6_k_2p_impl<3>(Q, SC, xqSeq, xmeta, y, rows, cols, loRowBytes); }
extern "C" __global__ void q4_gemv_dp4a_q6_k_2p_m4(const uint8_t* __restrict__ Q, const __half* __restrict__ SC, const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta, float* __restrict__ y, int rows, int cols, long long loRowBytes) { q4_gemv_dp4a_q6_k_2p_impl<4>(Q, SC, xqSeq, xmeta, y, rows, cols, loRowBytes); }
extern "C" __global__ void q4_gemv_dp4a_q6_k_2p_m5(const uint8_t* __restrict__ Q, const __half* __restrict__ SC, const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta, float* __restrict__ y, int rows, int cols, long long loRowBytes) { q4_gemv_dp4a_q6_k_2p_impl<5>(Q, SC, xqSeq, xmeta, y, rows, cols, loRowBytes); }
extern "C" __global__ void q4_gemv_dp4a_q6_k_2p_m6(const uint8_t* __restrict__ Q, const __half* __restrict__ SC, const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta, float* __restrict__ y, int rows, int cols, long long loRowBytes) { q4_gemv_dp4a_q6_k_2p_impl<6>(Q, SC, xqSeq, xmeta, y, rows, cols, loRowBytes); }

// ---- Convert Q6_K 2-plane -> Q4_0 2-plane (1 thread per 32-element block) for fast MTP Draft LM Head ----
extern "C" __global__ void q4_q6k2p_to_q4_0_2p(
    const uint8_t* __restrict__ srcQ, const __half* __restrict__ srcSC,
    uint4* __restrict__ dstPQ, __half* __restrict__ dstPSC,
    int rows, int cols, long long loRowBytes)
{
    const int nB = cols >> 5;
    long long tb = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tb >= (long long)rows * nB) return;
    int row = (int)(tb / nB);
    int b = (int)(tb - (long long)row * nB);

    const unsigned int* loRow = (const unsigned int*)(srcQ + (long long)row * loRowBytes);
    const unsigned short* hiRow = (const unsigned short*)(srcQ + (long long)rows * loRowBytes + (long long)row * (loRowBytes >> 1));
    const __half* scRow = srcSC + (long long)row * (cols >> 4);

    float vals[32];
    float maxVal = 0.0f;
    float maxAbs = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; k++)
    {
        int j = b * 4 + k;
        unsigned int l = loRow[j];
        unsigned int h = (unsigned int)hiRow[j];
        float ds = h2f(scRow[j >> 1]);
        unsigned int w0s, w1s;
        unpack_q6_8(l, h, w0s, w1s);
        #pragma unroll
        for (int i = 0; i < 4; i++)
        {
            float v0 = ds * (float)(int8_t)((w0s >> (i * 8)) & 0xFFu);
            float v1 = ds * (float)(int8_t)((w1s >> (i * 8)) & 0xFFu);
            vals[k * 8 + i] = v0;
            vals[k * 8 + 4 + i] = v1;
            float a0 = fabsf(v0); if (a0 > maxAbs) { maxAbs = a0; maxVal = v0; }
            float a1 = fabsf(v1); if (a1 > maxAbs) { maxAbs = a1; maxVal = v1; }
        }
    }

    float d = maxVal / -8.0f;
    float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
    unsigned int packed[4];
    #pragma unroll
    for (int k = 0; k < 4; k++)
    {
        unsigned int u = 0;
        #pragma unroll
        for (int i = 0; i < 4; i++)
        {
            int q0 = (int)(vals[k * 8 + i] * id + 8.5f);
            if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
            int q1 = (int)(vals[k * 8 + 4 + i] * id + 8.5f);
            if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
            u |= ((unsigned int)(q0 | (q1 << 4))) << (i * 8);
        }
        packed[k] = u;
    }
    dstPQ[tb] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
    dstPSC[tb] = __float2half_rn(d);
}

// ---- Q4_0 2-plane __dp4a GEMV for m=1 (2 rows/warp, 16-byte coalesced uint4 loads, for fast MTP Draft LM Head) ----
extern "C" __global__ void q4_gemv_dp4a_q4_0_2p_m1(
    const uint4* __restrict__ PQ, const __half* __restrict__ PSC,
    const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta,
    float* __restrict__ y, int rows, int cols)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp) * 2;
    if (row0 >= rows) return;
    const int row1 = row0 + 1;
    const bool hasB = row1 < rows;

    const int nB = cols >> 5;
    const uint4* pqA = PQ + (long long)row0 * nB;
    const uint4* pqB = pqA + nB;
    const __half* scA = PSC + (long long)row0 * nB;
    const __half* scB = scA + nB;

    float accA = 0.0f, accB = 0.0f;
    for (int b = lane; b < nB; b += 32)
    {
        uint4 pA = __ldg(pqA + b);
        float dA = h2f(__ldg(scA + b));
        const uint2* xp = xqSeq + b * 4;
        uint2 x0 = __ldg(xp + 0);
        uint2 x1 = __ldg(xp + 1);
        uint2 x2 = __ldg(xp + 2);
        uint2 x3 = __ldg(xp + 3);
        float2 xm = __ldg(xmeta + b);

        int sA = __dp4a((int)(pA.x & 0x0F0F0F0Fu), (int)x0.x, 0);
        sA = __dp4a((int)((pA.x >> 4) & 0x0F0F0F0Fu), (int)x0.y, sA);
        sA = __dp4a((int)(pA.y & 0x0F0F0F0Fu), (int)x1.x, sA);
        sA = __dp4a((int)((pA.y >> 4) & 0x0F0F0F0Fu), (int)x1.y, sA);
        sA = __dp4a((int)(pA.z & 0x0F0F0F0Fu), (int)x2.x, sA);
        sA = __dp4a((int)((pA.z >> 4) & 0x0F0F0F0Fu), (int)x2.y, sA);
        sA = __dp4a((int)(pA.w & 0x0F0F0F0Fu), (int)x3.x, sA);
        sA = __dp4a((int)((pA.w >> 4) & 0x0F0F0F0Fu), (int)x3.y, sA);
        accA += dA * fmaf(xm.x, (float)sA, -8.0f * xm.y);

        if (hasB)
        {
            uint4 pB = __ldg(pqB + b);
            float dB = h2f(__ldg(scB + b));
            int sB = __dp4a((int)(pB.x & 0x0F0F0F0Fu), (int)x0.x, 0);
            sB = __dp4a((int)((pB.x >> 4) & 0x0F0F0F0Fu), (int)x0.y, sB);
            sB = __dp4a((int)(pB.y & 0x0F0F0F0Fu), (int)x1.x, sB);
            sB = __dp4a((int)((pB.y >> 4) & 0x0F0F0F0Fu), (int)x1.y, sB);
            sB = __dp4a((int)(pB.z & 0x0F0F0F0Fu), (int)x2.x, sB);
            sB = __dp4a((int)((pB.z >> 4) & 0x0F0F0F0Fu), (int)x2.y, sB);
            sB = __dp4a((int)(pB.w & 0x0F0F0F0Fu), (int)x3.x, sB);
            sB = __dp4a((int)((pB.w >> 4) & 0x0F0F0F0Fu), (int)x3.y, sB);
            accB += dB * fmaf(xm.x, (float)sB, -8.0f * xm.y);
        }
    }
    float sA = warp_sum(accA);
    if (lane == 0) y[row0] = sA;
    if (hasB)
    {
        float sB = warp_sum(accB);
        if (lane == 0) y[row1] = sB;
    }
}

// ---- Q4_0 2-plane __dp4a GEMV + Fused Block Top-2 Argmax for m=1 MTP Draft LM Head ----
// Eliminates writing 497 KB logits + 1-SM argmax scan; outputs 7760 L2-resident triples (91 KB)
// reduced by q4_argmax_triples_reduce in ~4 us (bit-exact with q4_gemv_dp4a_q4_0_2p_m1 + q4_argmax_batch).
extern "C" __global__ void q4_gemv_dp4a_q4_0_2p_argmax_m1(
    const uint4* __restrict__ PQ, const __half* __restrict__ PSC,
    const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta,
    int* __restrict__ outTriples, int rows, int cols)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp) * 2;
    const int row1 = row0 + 1;
    const bool hasA = row0 < rows;
    const bool hasB = row1 < rows;

    float sA = NINF_F, sB = NINF_F;
    if (hasA)
    {
        const int nB = cols >> 5;
        const uint4* pqA = PQ + (long long)row0 * nB;
        const uint4* pqB = pqA + nB;
        const __half* scA = PSC + (long long)row0 * nB;
        const __half* scB = scA + nB;

        float accA = 0.0f, accB = 0.0f;
        for (int b = lane; b < nB; b += 32)
        {
            uint4 pA = __ldg(pqA + b);
            float dA = h2f(__ldg(scA + b));
            const uint2* xp = xqSeq + b * 4;
            uint2 x0 = __ldg(xp + 0);
            uint2 x1 = __ldg(xp + 1);
            uint2 x2 = __ldg(xp + 2);
            uint2 x3 = __ldg(xp + 3);
            float2 xm = __ldg(xmeta + b);

            int dpA = __dp4a((int)(pA.x & 0x0F0F0F0Fu), (int)x0.x, 0);
            dpA = __dp4a((int)((pA.x >> 4) & 0x0F0F0F0Fu), (int)x0.y, dpA);
            dpA = __dp4a((int)(pA.y & 0x0F0F0F0Fu), (int)x1.x, dpA);
            dpA = __dp4a((int)((pA.y >> 4) & 0x0F0F0F0Fu), (int)x1.y, dpA);
            dpA = __dp4a((int)(pA.z & 0x0F0F0F0Fu), (int)x2.x, dpA);
            dpA = __dp4a((int)((pA.z >> 4) & 0x0F0F0F0Fu), (int)x2.y, dpA);
            dpA = __dp4a((int)(pA.w & 0x0F0F0F0Fu), (int)x3.x, dpA);
            dpA = __dp4a((int)((pA.w >> 4) & 0x0F0F0F0Fu), (int)x3.y, dpA);
            accA += dA * fmaf(xm.x, (float)dpA, -8.0f * xm.y);

            if (hasB)
            {
                uint4 pB = __ldg(pqB + b);
                float dB = h2f(__ldg(scB + b));
                int dpB = __dp4a((int)(pB.x & 0x0F0F0F0Fu), (int)x0.x, 0);
                dpB = __dp4a((int)((pB.x >> 4) & 0x0F0F0F0Fu), (int)x0.y, dpB);
                dpB = __dp4a((int)(pB.y & 0x0F0F0F0Fu), (int)x1.x, dpB);
                dpB = __dp4a((int)((pB.y >> 4) & 0x0F0F0F0Fu), (int)x1.y, dpB);
                dpB = __dp4a((int)(pB.z & 0x0F0F0F0Fu), (int)x2.x, dpB);
                dpB = __dp4a((int)((pB.z >> 4) & 0x0F0F0F0Fu), (int)x2.y, dpB);
                dpB = __dp4a((int)(pB.w & 0x0F0F0F0Fu), (int)x3.x, dpB);
                dpB = __dp4a((int)((pB.w >> 4) & 0x0F0F0F0Fu), (int)x3.y, dpB);
                accB += dB * fmaf(xm.x, (float)dpB, -8.0f * xm.y);
            }
        }
        sA = warp_sum(accA);
        if (hasB) sB = warp_sum(accB);
    }

    __shared__ float sv1[8], sv2[8];
    __shared__ int si1[8];
    if (lane == 0)
    {
        if (hasB && sB > sA) { sv1[warp] = sB; sv2[warp] = sA; si1[warp] = row1; }
        else                 { sv1[warp] = sA; sv2[warp] = sB; si1[warp] = hasA ? row0 : 0x7fffffff; }
    }
    __syncthreads();
    if (warp == 0)
    {
        float bv1 = (lane < 8) ? sv1[lane] : NINF_F;
        float bv2 = (lane < 8) ? sv2[lane] : NINF_F;
        int bi1 = (lane < 8) ? si1[lane] : 0x7fffffff;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1)
        {
            float ov1 = __shfl_down_sync(0xffffffffu, bv1, o);
            float ov2 = __shfl_down_sync(0xffffffffu, bv2, o);
            int oi1 = __shfl_down_sync(0xffffffffu, bi1, o);
            if (ov1 > bv1 || (ov1 == bv1 && oi1 < bi1)) { bv2 = fmaxf(bv1, ov2); bv1 = ov1; bi1 = oi1; }
            else { bv2 = fmaxf(bv2, ov1); }
        }
        if (lane == 0)
        {
            outTriples[blockIdx.x * 3 + 0] = bi1;
            outTriples[blockIdx.x * 3 + 1] = __float_as_int(bv1);
            outTriples[blockIdx.x * 3 + 2] = __float_as_int(bv2);
        }
    }
}

// ---- F16 multi-warp-per-row GEMV (1 row/block, 4 or 8 warps/block, m=1..4) for F16 MoE Router ----
template<int M>
__device__ __forceinline__ void q4_gemv_f16_mw_impl(
    const __half* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows, int cols)
{
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nWarps = blockDim.x >> 5;
    const uint4* w4 = reinterpret_cast<const uint4*>(W + (long long)row * cols);
    const int n8 = cols >> 3;
    __shared__ float red[M][8];

    float acc[M];
    #pragma unroll
    for (int t = 0; t < M; t++) acc[t] = 0.f;
    for (int j = threadIdx.x; j < n8; j += blockDim.x)
    {
        uint4 u = __ldg(w4 + j);
        const __half2* h2 = reinterpret_cast<const __half2*>(&u);
        float2 f0 = __half22float2(h2[0]);
        float2 f1 = __half22float2(h2[1]);
        float2 f2 = __half22float2(h2[2]);
        float2 f3 = __half22float2(h2[3]);
        #pragma unroll
        for (int t = 0; t < M; t++)
        {
            const float* xt = x + (long long)t * cols + j * 8;
            float4 x0 = __ldg(reinterpret_cast<const float4*>(xt));
            float4 x1 = __ldg(reinterpret_cast<const float4*>(xt + 4));
            acc[t] += f0.x * x0.x + f0.y * x0.y + f1.x * x0.z + f1.y * x0.w
                    + f2.x * x1.x + f2.y * x1.y + f3.x * x1.z + f3.y * x1.w;
        }
    }
    #pragma unroll
    for (int t = 0; t < M; t++)
    {
        float s = warp_sum(acc[t]);
        if (lane == 0) red[t][warp] = s;
    }
    __syncthreads();
    if (threadIdx.x < M)
    {
        float tot = 0.0f;
        for (int w = 0; w < nWarps; w++) tot += red[threadIdx.x][w];
        y[(long long)threadIdx.x * rows + row] = tot;
    }
}

extern "C" __global__ void q4_gemv_f16_mw_m1(const __half* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int rows, int cols) { q4_gemv_f16_mw_impl<1>(W, x, y, rows, cols); }
extern "C" __global__ void q4_gemv_f16_mw_m2(const __half* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int rows, int cols) { q4_gemv_f16_mw_impl<2>(W, x, y, rows, cols); }
extern "C" __global__ void q4_gemv_f16_mw_m3(const __half* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int rows, int cols) { q4_gemv_f16_mw_impl<3>(W, x, y, rows, cols); }
extern "C" __global__ void q4_gemv_f16_mw_m4(const __half* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int rows, int cols) { q4_gemv_f16_mw_impl<4>(W, x, y, rows, cols); }
extern "C" __global__ void q4_gemv_f16_mw_m5(const __half* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int rows, int cols) { q4_gemv_f16_mw_impl<5>(W, x, y, rows, cols); }
extern "C" __global__ void q4_gemv_f16_mw_m6(const __half* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int rows, int cols) { q4_gemv_f16_mw_impl<6>(W, x, y, rows, cols); }

// ---- BF16 GEMV (1 warp per row, 8 warps/block, m=1..4) ----
extern "C" __global__ void q4_gemv_bf16(
    const uint16_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows, int cols, long long rowBytes, int m)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= rows) return;
    const uint4* w4 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(W) + (long long)row * rowBytes);
    const int n8 = cols >> 3;

    float acc[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int j = lane; j < n8; j += 32)
    {
        uint4 u = __ldg(w4 + j);
        const uint16_t* p = reinterpret_cast<const uint16_t*>(&u);
        float w0 = bf16_to_f(p[0]), w1 = bf16_to_f(p[1]), w2 = bf16_to_f(p[2]), w3 = bf16_to_f(p[3]);
        float w4f = bf16_to_f(p[4]), w5 = bf16_to_f(p[5]), w6 = bf16_to_f(p[6]), w7 = bf16_to_f(p[7]);
        for (int t = 0; t < m; t++)
        {
            const float* xp = x + (long long)t * cols + j * 8;
            float4 xa = __ldg(reinterpret_cast<const float4*>(xp));
            float4 xb = __ldg(reinterpret_cast<const float4*>(xp + 4));
            acc[t] += w0 * xa.x + w1 * xa.y + w2 * xa.z + w3 * xa.w
                    + w4f * xb.x + w5 * xb.y + w6 * xb.z + w7 * xb.w;
        }
    }
    for (int t = 0; t < m; t++)
    {
        float s = warp_sum(acc[t]);
        if (lane == 0) y[(long long)t * rows + row] = s;
    }
}

// Multi-warp-per-row BF16 GEMV (1 row/block, 8 warps = 256 threads)
extern "C" __global__ void q4_gemv_bf16_mw(
    const uint16_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows, int cols, long long rowBytes, int m)
{
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint4* w4 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(W) + (long long)row * rowBytes);
    const int n8 = cols >> 3;
    __shared__ float red[6][8];

    float acc[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int j = threadIdx.x; j < n8; j += 256)
    {
        uint4 u = __ldg(w4 + j);
        const uint16_t* p = reinterpret_cast<const uint16_t*>(&u);
        float w0 = bf16_to_f(p[0]), w1 = bf16_to_f(p[1]), w2 = bf16_to_f(p[2]), w3 = bf16_to_f(p[3]);
        float w4f = bf16_to_f(p[4]), w5 = bf16_to_f(p[5]), w6 = bf16_to_f(p[6]), w7 = bf16_to_f(p[7]);
        for (int t = 0; t < m; t++)
        {
            const float* xt = x + (long long)t * cols + j * 8;
            float4 x0 = __ldg(reinterpret_cast<const float4*>(xt));
            float4 x1 = __ldg(reinterpret_cast<const float4*>(xt + 4));
            acc[t] += w0 * x0.x + w1 * x0.y + w2 * x0.z + w3 * x0.w
                    + w4f * x1.x + w5 * x1.y + w6 * x1.z + w7 * x1.w;
        }
    }
    for (int t = 0; t < m; t++)
    {
        float s = warp_sum(acc[t]);
        if (lane == 0) red[t][warp] = s;
    }
    __syncthreads();
    if (threadIdx.x < m)
    {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; w++) tot += red[threadIdx.x][w];
        y[(long long)threadIdx.x * rows + row] = tot;
    }
}

// ---- F32 GEMV (1 warp per row, 8 warps/block, m=1..4) ----
extern "C" __global__ void q4_gemv_f32(
    const float* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows, int cols, long long rowBytes, int m)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= rows) return;
    const float4* w4 = reinterpret_cast<const float4*>(reinterpret_cast<const uint8_t*>(W) + (long long)row * rowBytes);
    const int n4 = cols >> 2;

    float acc[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int j = lane; j < n4; j += 32)
    {
        float4 wv = __ldg(w4 + j);
        for (int t = 0; t < m; t++)
        {
            float4 xv = __ldg(reinterpret_cast<const float4*>(x + (long long)t * cols) + j);
            acc[t] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
    }
    for (int t = 0; t < m; t++)
    {
        float s = warp_sum(acc[t]);
        if (lane == 0) y[(long long)t * rows + row] = s;
    }
}

// Multi-warp-per-row F32 GEMV (1 row/block, 8 warps = 256 threads)
extern "C" __global__ void q4_gemv_f32_mw(
    const float* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows, int cols, long long rowBytes, int m)
{
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float4* w4 = reinterpret_cast<const float4*>(reinterpret_cast<const uint8_t*>(W) + (long long)row * rowBytes);
    const int n4 = cols >> 2;
    __shared__ float red[6][8];

    float acc[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int j = threadIdx.x; j < n4; j += 256)
    {
        float4 wv = __ldg(w4 + j);
        for (int t = 0; t < m; t++)
        {
            float4 xv = __ldg(reinterpret_cast<const float4*>(x + (long long)t * cols) + j);
            acc[t] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
    }
    for (int t = 0; t < m; t++)
    {
        float s = warp_sum(acc[t]);
        if (lane == 0) red[t][warp] = s;
    }
    __syncthreads();
    if (threadIdx.x < m)
    {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; w++) tot += red[threadIdx.x][w];
        y[(long long)threadIdx.x * rows + row] = tot;
    }
}

// =====================================================================
// 3. Embedding & Hyper-Connections (HC) + UVA TP=2 AllReduce
// =====================================================================

__device__ __forceinline__ float ld_cv_f32(const float* p)
{
    float r;
    asm volatile("ld.relaxed.sys.global.f32 %0, [%1];\n" : "=f"(r) : "l"(p));
    return r;
}

__device__ __forceinline__ void q4_tp2_barrier(volatile int* mySeq, const int* peerSeq, int target)
{
    __threadfence_system();
    asm volatile("st.release.sys.global.s32 [%0], %1;\n" :: "l"(mySeq), "r"(target));
    int v = 0;
    do {
        asm volatile("ld.acquire.sys.global.s32 %0, [%1];\n" : "=r"(v) : "l"(peerSeq));
    } while (v < target);
}

// Embed Q5_K token_embd for m tokens into res_hc[m, hc, hidden] (or zero if out of rank's vocab slice)
extern "C" __global__ void q4_embed_q5_k_hc(
    const int* __restrict__ tokenIds,
    const uint8_t* __restrict__ W,
    float* __restrict__ embOut,
    float* __restrict__ resHc,
    int hidden, int localVocab, int vocabOffset, long long rowBytes, int hc, int m)
{
    int t = blockIdx.x;
    if (t >= m) return;
    int id = tokenIds[t] - vocabOffset;
    bool mine = (id >= 0 && id < localVocab);
    const uint8_t* wr = mine ? (W + (long long)id * rowBytes) : nullptr;

    for (int idx = threadIdx.x; idx < hidden; idx += blockDim.x)
    {
        float val = 0.0f;
        if (mine)
        {
            int sb = idx >> 8;
            int r = idx & 255;
            const uint8_t* w = wr + (long long)sb * 176;
            float d = h2f(*reinterpret_cast<const __half*>(w));
            float dmin = h2f(*reinterpret_cast<const __half*>(w + 2));
            const uint8_t* scales = w + 4;
            const uint8_t* qh = w + 16;
            const uint8_t* qs = w + 48;
            int sub = r >> 5;
            int pos = r & 31;
            int pair = sub >> 1;
            int sc = get_scale_min_k4(scales, sub);
            int mn = get_min_k4(scales, sub);
            uint8_t packed = qs[pair * 32 + pos];
            int bit = (qh[pos] >> sub) & 1;
            int q = ((sub & 1) ? (packed >> 4) : (packed & 0x0F)) | (bit << 4);
            val = d * (float)sc * (float)q - dmin * (float)mn;
        }
        if (embOut) embOut[(long long)t * hidden + idx] = val;
        if (resHc)
        {
            for (int c = 0; c < hc; c++)
                resHc[((long long)t * hc + c) * hidden + idx] = val;
        }
    }
}

// TP=2 UVA AllReduce on emb[m, hidden] and replicate to res_hc[m, hc, hidden]
extern "C" __global__ void q4_tp2_ar_embed_hc(
    float* __restrict__ localEmb,
    float* __restrict__ resHc,
    float* __restrict__ hostBuf0, float* __restrict__ hostBuf1,
    volatile int* __restrict__ seq0, volatile int* __restrict__ seq1,
    const int* __restrict__ dEpoch, int rank, int slot, int m, int hidden, int hc)
{
    long long n = (long long)m * hidden;
    long long bufOff = (long long)slot * 6 * hidden;
    float* myBuf = ((rank == 0) ? hostBuf0 : hostBuf1) + bufOff;
    const float* peerBuf = ((rank == 0) ? hostBuf1 : hostBuf0) + bufOff;
    volatile int* mySeq = ((rank == 0) ? seq0 : seq1) + (long long)slot * 64;
    const int* peerSeq = (const int*)(((rank == 0) ? seq1 : seq0) + (long long)slot * 64);

    for (long long i = threadIdx.x; i < n; i += blockDim.x)
        myBuf[i] = localEmb[i];
    __syncthreads();

    if (threadIdx.x == 0)
        q4_tp2_barrier(mySeq, peerSeq, *dEpoch);
    __syncthreads();

    for (long long i = threadIdx.x; i < n; i += blockDim.x)
    {
        int t = (int)(i / hidden);
        int d = (int)(i - (long long)t * hidden);
        float sum = localEmb[i] + ld_cv_f32(peerBuf + i);
        localEmb[i] = sum;
        for (int c = 0; c < hc; c++)
            resHc[((long long)t * hc + c) * hidden + d] = sum;
    }
}

__device__ __forceinline__ void quantize_warp_q8_1(
    float xv, int tb, int lane, int wid, int* shFlat, uint2* xqSeq, float2* xmeta)
{
    float mx = fabsf(xv);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));

    float dx = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
    float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    int q = __float2int_rn(xv * inv);
    if (q > 127) q = 127;
    if (q < -127) q = -127;

    int qs = q;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) qs += __shfl_xor_sync(0xffffffffu, qs, o);
    if (lane == 0) xmeta[tb] = make_float2(dx, dx * (float)qs);

    int* shW = shFlat + wid * 32;
    shW[lane] = q;
    __syncwarp();
    if (lane < 4)
    {
        int o = lane * 8;
        unsigned int sq0 = (unsigned int)(shW[o + 0] & 0xFF)
                         | ((unsigned int)(shW[o + 1] & 0xFF) << 8)
                         | ((unsigned int)(shW[o + 2] & 0xFF) << 16)
                         | ((unsigned int)(shW[o + 3] & 0xFF) << 24);
        unsigned int sq1 = (unsigned int)(shW[o + 4] & 0xFF)
                         | ((unsigned int)(shW[o + 5] & 0xFF) << 8)
                         | ((unsigned int)(shW[o + 6] & 0xFF) << 16)
                         | ((unsigned int)(shW[o + 7] & 0xFF) << 24);
        xqSeq[tb * 4 + lane] = make_uint2(sq0, sq1);
    }
}

// Register-only 8-thread sub-warp Q8_1 quantization (4 floats/thread = 32 floats/block, 3 shuffles, ZERO shared memory!).
__device__ __forceinline__ void quantize_subwarp8_q8_1(
    float4 v, int tb, int subLane, uint2* xqSeq, float2* xmeta)
{
    float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));

    float dx = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
    float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    int q0 = __float2int_rn(v.x * inv); q0 = q0 > 127 ? 127 : (q0 < -127 ? -127 : q0);
    int q1 = __float2int_rn(v.y * inv); q1 = q1 > 127 ? 127 : (q1 < -127 ? -127 : q1);
    int q2 = __float2int_rn(v.z * inv); q2 = q2 > 127 ? 127 : (q2 < -127 ? -127 : q2);
    int q3 = __float2int_rn(v.w * inv); q3 = q3 > 127 ? 127 : (q3 < -127 ? -127 : q3);

    int qs = q0 + q1 + q2 + q3;
    qs += __shfl_xor_sync(0xffffffffu, qs, 4);
    qs += __shfl_xor_sync(0xffffffffu, qs, 2);
    qs += __shfl_xor_sync(0xffffffffu, qs, 1);
    if (subLane == 0) xmeta[tb] = make_float2(dx, dx * (float)qs);

    unsigned int packed = (unsigned int)(q0 & 0xFF)
                        | ((unsigned int)(q1 & 0xFF) << 8)
                        | ((unsigned int)(q2 & 0xFF) << 16)
                        | ((unsigned int)(q3 & 0xFF) << 24);
    unsigned int hi = __shfl_down_sync(0xffffffffu, packed, 1);
    if ((subLane & 1) == 0)
        xqSeq[tb * 4 + (subLane >> 1)] = make_uint2(packed, hi);
}

// Grouped RMSNorm over res_hc[m, hc, n] -> xn[m, hc * n], with vectorized float4 + register-only sub-warp Q8_1 quant
// Grid = m * hc blocks, Block = 256.
extern "C" __global__ void q4_hc_grouped_rmsnorm(
    const float* __restrict__ resHc,
    const float* __restrict__ normW,
    float* __restrict__ xn,
    int m, int hc, int n, float eps,
    uint2* __restrict__ xqSeq,
    float2* __restrict__ xmeta)
{
    int row = blockIdx.x;
    if (row >= m * hc) return;
    int c = row % hc;
    __shared__ float red[8];
    const int n4 = n >> 2;
    const int nB = n >> 5;
    const int subLane = threadIdx.x & 7;
    const float4* xr = reinterpret_cast<const float4*>(resHc + (long long)row * n);
    const float4* wr = reinterpret_cast<const float4*>(normW + (long long)c * n);
    float4* yr = reinterpret_cast<float4*>(xn + (long long)row * n);

    float4 rv[4];
    float ss = 0.0f;
    if (n4 <= 1024)
    {
        int k = 0;
        for (int i = threadIdx.x; i < n4; i += 256)
        {
            float4 v = xr[i];
            rv[k++] = v;
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        ss = blockReduceSum<8>(ss, red);
        float inv = 1.0f / sqrtf(ss / (float)n + eps);
        k = 0;
        for (int i = threadIdx.x; i < n4; i += 256)
        {
            float4 w = wr[i];
            float4 r = rv[k++];
            float4 xv = make_float4(r.x * inv * w.x, r.y * inv * w.y, r.z * inv * w.z, r.w * inv * w.w);
            yr[i] = xv;
            if (xqSeq)
                quantize_subwarp8_q8_1(xv, row * nB + (i >> 3), subLane, xqSeq, xmeta);
        }
    }
    else
    {
        for (int i = threadIdx.x; i < n4; i += 256)
        {
            float4 v = xr[i];
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        ss = blockReduceSum<8>(ss, red);
        float inv = 1.0f / sqrtf(ss / (float)n + eps);
        for (int i = threadIdx.x; i < n4; i += 256)
        {
            float4 w = wr[i];
            float4 r = xr[i];
            float4 xv = make_float4(r.x * inv * w.x, r.y * inv * w.y, r.z * inv * w.z, r.w * inv * w.w);
            yr[i] = xv;
            if (xqSeq)
                quantize_subwarp8_q8_1(xv, row * nB + (i >> 3), subLane, xqSeq, xmeta);
        }
    }
}

// Fused scale (1/hc) + silu(0..255) + Q8_1 quantize + inject(256..256+hc-1) for hcLr == 256
// Grid = m, Block = 256 (8 warps = 8 Q8_1 blocks of 32).
extern "C" __global__ void q4_hc_lo_silu_q8(
    const float* __restrict__ loInject,
    uint2* __restrict__ xqSeq,
    float2* __restrict__ xmeta,
    float* __restrict__ injectOut,
    int m, int hcLr, int hc, int stride)
{
    int t = blockIdx.x;
    if (t >= m) return;
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __shared__ int qsh[256];

    float invHc = 1.0f / (float)hc;
    float xv = siluF(loInject[(long long)t * stride + threadIdx.x] * invHc);
    quantize_warp_q8_1(xv, t * 8 + wid, lane, wid, qsh, xqSeq, xmeta);

    if (injectOut && threadIdx.x < hc)
        injectOut[(long long)t * hc + threadIdx.x] = loInject[(long long)t * stride + hcLr + threadIdx.x] * invHc;
}

// Fused 1-row/block Q8_0 2-plane hcDown (cols >= 4096, hcLr == 256) + ticket-tail scale/SiLU/Q8_1 + injectOut
// Grid = rows (260 or 256 blocks), Block = 128 (4 warps — matches optimal 15.2 us q4_gemv_dp4a_q8_0_2p_mw occupancy)
// and eliminates standalone q4_hc_lo_silu_q8 launches via last-block ticket tail!
template<int M>
__device__ __forceinline__ void q4_hc_down_silu_q8_impl(
    const int8_t* __restrict__ PQ,
    const __half* __restrict__ PSC,
    const uint2* __restrict__ xqSeq,
    const float2* __restrict__ xmeta,
    float* __restrict__ loInject,
    uint2* __restrict__ loXqOut,
    float2* __restrict__ loXmOut,
    float* __restrict__ injectOut,
    int* __restrict__ ticket,
    int rows, int cols, int hc)
{
    const int row = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nB = cols >> 5;
    const int xStride = nB * 4;
    const int n16 = cols >> 4;
    const uint4* pq = reinterpret_cast<const uint4*>(PQ + (long long)row * cols);
    const __half* sc = PSC + (long long)row * nB;

    __shared__ float red[M][4];
    __shared__ int sIsLast;
    __shared__ int qsh[128];

    float acc[M];
    #pragma unroll
    for (int t = 0; t < M; t++) acc[t] = 0.f;

    if (row < rows)
    {
        for (int j = threadIdx.x; j < n16; j += 128)
        {
            int b = j >> 1;
            int hb = j & 1;
            uint4 w = __ldg(pq + j);
            float d = h2f(__ldg(sc + b));
            #pragma unroll
            for (int t = 0; t < M; t++)
            {
                uint4 xq = __ldg(reinterpret_cast<const uint4*>(xqSeq + t * xStride + b * 4 + hb * 2));
                float dx = __ldg(xmeta + t * nB + b).x;
                int s = __dp4a((int)w.x, (int)xq.x, 0);
                s = __dp4a((int)w.y, (int)xq.y, s);
                s = __dp4a((int)w.z, (int)xq.z, s);
                s = __dp4a((int)w.w, (int)xq.w, s);
                acc[t] += d * dx * (float)s;
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < M; t++)
    {
        float s = warp_sum(acc[t]);
        if (lane == 0) red[t][warp] = s;
    }
    __syncthreads();

    if (threadIdx.x < M && row < rows)
    {
        float tot = red[threadIdx.x][0] + red[threadIdx.x][1] + red[threadIdx.x][2] + red[threadIdx.x][3];
        loInject[(long long)threadIdx.x * rows + row] = tot;
    }

    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0)
    {
        int v = atomicAdd(ticket, 1);
        sIsLast = (v == (int)gridDim.x - 1);
        if (sIsLast) *ticket = 0;
    }
    __syncthreads();
    if (!sIsLast) return;
    __threadfence();

    const float invHc = 1.0f / (float)hc;
    #pragma unroll
    for (int t = 0; t < M; t++)
    {
        float xv0 = siluF(__ldcg(loInject + (long long)t * rows + threadIdx.x) * invHc);
        quantize_warp_q8_1(xv0, t * 8 + warp, lane, warp, qsh, loXqOut, loXmOut);
        float xv1 = siluF(__ldcg(loInject + (long long)t * rows + 128 + threadIdx.x) * invHc);
        quantize_warp_q8_1(xv1, t * 8 + 4 + warp, lane, warp, qsh, loXqOut, loXmOut);
        if (injectOut && threadIdx.x < hc)
            injectOut[(long long)t * hc + threadIdx.x] = __ldcg(loInject + (long long)t * rows + 256 + threadIdx.x) * invHc;
    }
}

extern "C" __global__ void __launch_bounds__(128) q4_hc_down_silu_q8_m1(const int8_t* __restrict__ PQ, const __half* __restrict__ PSC, const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta, float* __restrict__ loInject, uint2* __restrict__ loXqOut, float2* __restrict__ loXmOut, float* __restrict__ injectOut, int* __restrict__ ticket, int rows, int cols, int hc) { q4_hc_down_silu_q8_impl<1>(PQ, PSC, xqSeq, xmeta, loInject, loXqOut, loXmOut, injectOut, ticket, rows, cols, hc); }
extern "C" __global__ void __launch_bounds__(128) q4_hc_down_silu_q8_m2(const int8_t* __restrict__ PQ, const __half* __restrict__ PSC, const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta, float* __restrict__ loInject, uint2* __restrict__ loXqOut, float2* __restrict__ loXmOut, float* __restrict__ injectOut, int* __restrict__ ticket, int rows, int cols, int hc) { q4_hc_down_silu_q8_impl<2>(PQ, PSC, xqSeq, xmeta, loInject, loXqOut, loXmOut, injectOut, ticket, rows, cols, hc); }
extern "C" __global__ void __launch_bounds__(128) q4_hc_down_silu_q8_m3(const int8_t* __restrict__ PQ, const __half* __restrict__ PSC, const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta, float* __restrict__ loInject, uint2* __restrict__ loXqOut, float2* __restrict__ loXmOut, float* __restrict__ injectOut, int* __restrict__ ticket, int rows, int cols, int hc) { q4_hc_down_silu_q8_impl<3>(PQ, PSC, xqSeq, xmeta, loInject, loXqOut, loXmOut, injectOut, ticket, rows, cols, hc); }
extern "C" __global__ void __launch_bounds__(128) q4_hc_down_silu_q8_m4(const int8_t* __restrict__ PQ, const __half* __restrict__ PSC, const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta, float* __restrict__ loInject, uint2* __restrict__ loXqOut, float2* __restrict__ loXmOut, float* __restrict__ injectOut, int* __restrict__ ticket, int rows, int cols, int hc) { q4_hc_down_silu_q8_impl<4>(PQ, PSC, xqSeq, xmeta, loInject, loXqOut, loXmOut, injectOut, ticket, rows, cols, hc); }
extern "C" __global__ void __launch_bounds__(128) q4_hc_down_silu_q8_m5(const int8_t* __restrict__ PQ, const __half* __restrict__ PSC, const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta, float* __restrict__ loInject, uint2* __restrict__ loXqOut, float2* __restrict__ loXmOut, float* __restrict__ injectOut, int* __restrict__ ticket, int rows, int cols, int hc) { q4_hc_down_silu_q8_impl<5>(PQ, PSC, xqSeq, xmeta, loInject, loXqOut, loXmOut, injectOut, ticket, rows, cols, hc); }
extern "C" __global__ void __launch_bounds__(128) q4_hc_down_silu_q8_m6(const int8_t* __restrict__ PQ, const __half* __restrict__ PSC, const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta, float* __restrict__ loInject, uint2* __restrict__ loXqOut, float2* __restrict__ loXmOut, float* __restrict__ injectOut, int* __restrict__ ticket, int rows, int cols, int hc) { q4_hc_down_silu_q8_impl<6>(PQ, PSC, xqSeq, xmeta, loInject, loXqOut, loXmOut, injectOut, ticket, rows, cols, hc); }

// Fused HcUp (Q6_K 2-plane, rows=hc*H, cols=256) + HcPreGated (unpack hoisted outside M loop!):
// mixed[t, d] = (1/hc) * sum_c xn[t, c, d] * sigmoid(dot(HcUp[c*H + d], lo_q8[t]))
// Grid = H / 8, Block = 256 (8 warps = 8 d-coords).
template<int M>
__device__ __forceinline__ void q4_hc_up_pregated_q6k_2p_impl(
    const uint8_t* __restrict__ Q,
    const __half* __restrict__ SC,
    const uint2* __restrict__ loXq,
    const float2* __restrict__ loXm,
    const float* __restrict__ xn,
    float* __restrict__ mixed,
    int H, int hc, int cols)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int d = blockIdx.x * 8 + warp;

    __shared__ uint2 sXq[M][32];
    __shared__ float sDx[M][8];
    for (int i = threadIdx.x; i < M * 32; i += blockDim.x)
        sXq[i >> 5][i & 31] = loXq[i];
    if (threadIdx.x < M * 8)
        sDx[threadIdx.x >> 3][threadIdx.x & 7] = loXm[threadIdx.x].x;
    __syncthreads();

    if (d >= H) return;

    const int rows = hc * H;
    const long long loRb = cols >> 1; // 128
    const long long hiRb = cols >> 2; // 64
    const long long scRb = cols >> 4; // 16
    const uint8_t* hiBase = Q + (long long)rows * loRb;

    float sum[M];
    #pragma unroll
    for (int t = 0; t < M; t++) sum[t] = 0.f;

    if (hc == 4)
    {
        // Issue all 4 c-stream weight loads + xn loads in parallel to hide GDDR6 latency (4x MLP)!
        unsigned int l[4], h[4];
        float ds[4];
        #pragma unroll
        for (int c = 0; c < 4; c++)
        {
            int row = c * H + d;
            l[c] = __ldg(reinterpret_cast<const unsigned int*>(Q + (long long)row * loRb) + lane);
            h[c] = (unsigned int)__ldg(reinterpret_cast<const unsigned short*>(hiBase + (long long)row * hiRb) + lane);
            ds[c] = h2f(__ldg(SC + (long long)row * scRb + (lane >> 1)));
        }
        // Preload xn[t, c, d] in parallel across lanes 0..(4*M-1) while weights arrive!
        float myXn = 0.f;
        if (lane < 4 * M)
        {
            int xt = lane >> 2;
            int xc = lane & 3;
            myXn = __ldg(xn + ((long long)xt * 4 + xc) * H + d);
        }

        uint2 xqArr[M];
        float dxArr[M];
        #pragma unroll
        for (int t = 0; t < M; t++)
        {
            xqArr[t] = sXq[t][lane];
            dxArr[t] = sDx[t][lane >> 2];
        }

        #pragma unroll
        for (int c = 0; c < 4; c++)
        {
            unsigned int w0s, w1s;
            unpack_q6_8(l[c], h[c], w0s, w1s);
            #pragma unroll
            for (int t = 0; t < M; t++)
            {
                int s = __dp4a((int)w0s, (int)xqArr[t].x, 0);
                s = __dp4a((int)w1s, (int)xqArr[t].y, s);
                float acc = warp_sum(ds[c] * dxArr[t] * (float)s);
                float xv = __shfl_sync(0xffffffffu, myXn, t * 4 + c);
                if (lane == 0)
                    sum[t] += xv * sigmoidF(acc);
            }
        }
    }
    else
    {
        for (int c = 0; c < hc; c++)
        {
            int row = c * H + d;
            unsigned int l = __ldg(reinterpret_cast<const unsigned int*>(Q + (long long)row * loRb) + lane);
            unsigned int h = (unsigned int)__ldg(reinterpret_cast<const unsigned short*>(hiBase + (long long)row * hiRb) + lane);
            float ds = h2f(__ldg(SC + (long long)row * scRb + (lane >> 1)));
            unsigned int w0s, w1s;
            unpack_q6_8(l, h, w0s, w1s);

            #pragma unroll
            for (int t = 0; t < M; t++)
            {
                uint2 xq = sXq[t][lane];
                int s = __dp4a((int)w0s, (int)xq.x, 0);
                s = __dp4a((int)w1s, (int)xq.y, s);
                float acc = ds * sDx[t][lane >> 2] * (float)s;
                acc = warp_sum(acc);
                if (lane == 0)
                    sum[t] += xn[((long long)t * hc + c) * H + d] * sigmoidF(acc);
            }
        }
    }
    if (lane == 0)
    {
        float invHc = 1.0f / (float)hc;
        #pragma unroll
        for (int t = 0; t < M; t++)
            mixed[(long long)t * H + d] = sum[t] * invHc;
    }
}

extern "C" __global__ void q4_hc_up_pregated_q6k_2p_m1(const uint8_t* __restrict__ Q, const __half* __restrict__ SC, const uint2* __restrict__ loXq, const float2* __restrict__ loXm, const float* __restrict__ xn, float* __restrict__ mixed, int H, int hc, int cols) { q4_hc_up_pregated_q6k_2p_impl<1>(Q, SC, loXq, loXm, xn, mixed, H, hc, cols); }
extern "C" __global__ void q4_hc_up_pregated_q6k_2p_m2(const uint8_t* __restrict__ Q, const __half* __restrict__ SC, const uint2* __restrict__ loXq, const float2* __restrict__ loXm, const float* __restrict__ xn, float* __restrict__ mixed, int H, int hc, int cols) { q4_hc_up_pregated_q6k_2p_impl<2>(Q, SC, loXq, loXm, xn, mixed, H, hc, cols); }
extern "C" __global__ void q4_hc_up_pregated_q6k_2p_m3(const uint8_t* __restrict__ Q, const __half* __restrict__ SC, const uint2* __restrict__ loXq, const float2* __restrict__ loXm, const float* __restrict__ xn, float* __restrict__ mixed, int H, int hc, int cols) { q4_hc_up_pregated_q6k_2p_impl<3>(Q, SC, loXq, loXm, xn, mixed, H, hc, cols); }
extern "C" __global__ void q4_hc_up_pregated_q6k_2p_m4(const uint8_t* __restrict__ Q, const __half* __restrict__ SC, const uint2* __restrict__ loXq, const float2* __restrict__ loXm, const float* __restrict__ xn, float* __restrict__ mixed, int H, int hc, int cols) { q4_hc_up_pregated_q6k_2p_impl<4>(Q, SC, loXq, loXm, xn, mixed, H, hc, cols); }
extern "C" __global__ void q4_hc_up_pregated_q6k_2p_m5(const uint8_t* __restrict__ Q, const __half* __restrict__ SC, const uint2* __restrict__ loXq, const float2* __restrict__ loXm, const float* __restrict__ xn, float* __restrict__ mixed, int H, int hc, int cols) { q4_hc_up_pregated_q6k_2p_impl<5>(Q, SC, loXq, loXm, xn, mixed, H, hc, cols); }
extern "C" __global__ void q4_hc_up_pregated_q6k_2p_m6(const uint8_t* __restrict__ Q, const __half* __restrict__ SC, const uint2* __restrict__ loXq, const float2* __restrict__ loXm, const float* __restrict__ xn, float* __restrict__ mixed, int H, int hc, int cols) { q4_hc_up_pregated_q6k_2p_impl<6>(Q, SC, loXq, loXm, xn, mixed, H, hc, cols); }

// Repack Q6_K 2-plane hcUp [4*H, 256] -> lossless interleaved INT8 layout for 100% coalesced 8-thread sub-warp loads:
//   dstQ4:  uint4[H, 2, 32] where lane = c*8 + b (c=0..3, b=0..7): half=0 is elems 32*b+0..15, half=1 is elems 32*b+16..31
//   dstSC2: __half2[H, 32]  where lane = c*8 + b: (sc[2*b], sc[2*b+1])
// Grid = H, Block = 32.
extern "C" __global__ void q4_repack_hcup_q6k_to_i8(
    const uint8_t* __restrict__ srcQ,
    const __half* __restrict__ srcSC,
    uint4* __restrict__ dstQ4,
    __half2* __restrict__ dstSC2,
    int H)
{
    int d = blockIdx.x;
    if (d >= H) return;
    int lane = threadIdx.x;
    int c = lane >> 3;
    int b = lane & 7;
    int row = c * H + d;
    const int rows = 4 * H;
    const long long loRb = 128; // cols / 2 (cols == 256)
    const long long hiRb = 64;  // cols / 4
    const long long scRb = 16;  // cols / 16
    const unsigned int* loRow = reinterpret_cast<const unsigned int*>(srcQ + (long long)row * loRb);
    const unsigned short* hiRow = reinterpret_cast<const unsigned short*>(srcQ + (long long)rows * loRb + (long long)row * hiRb);
    const __half* scRow = srcSC + (long long)row * scRb;

    unsigned int w0a, w0b, w1a, w1b, w2a, w2b, w3a, w3b;
    unpack_q6_8(loRow[4 * b + 0], (unsigned int)hiRow[4 * b + 0], w0a, w0b);
    unpack_q6_8(loRow[4 * b + 1], (unsigned int)hiRow[4 * b + 1], w1a, w1b);
    unpack_q6_8(loRow[4 * b + 2], (unsigned int)hiRow[4 * b + 2], w2a, w2b);
    unpack_q6_8(loRow[4 * b + 3], (unsigned int)hiRow[4 * b + 3], w3a, w3b);

    dstQ4[((long long)d * 2 + 0) * 32 + lane] = make_uint4(w0a, w0b, w1a, w1b);
    dstQ4[((long long)d * 2 + 1) * 32 + lane] = make_uint4(w2a, w2b, w3a, w3b);
    dstSC2[(long long)d * 32 + lane] = __halves2half2(scRow[2 * b], scRow[2 * b + 1]);
}

// Variant 1A: Ultra-fast 100%-occupancy Lossless INT8 Interleaved hcUp + PreGated (no fused quant, for FFN layers!)
// Grid = H / 8 (256 blocks on 40 SMs -> 6.4 blocks/SM, 32 warps/SM = 100% occupancy!), Block = 256 (8 warps = 1 d/warp).
// Reads sXq4 directly from SMEM (zero register bloat, ~28 regs/thread!).
template<int M>
__device__ __forceinline__ void q4_hc_up_pregated_i8_fast_impl(
    const uint4* __restrict__ Q4,
    const __half2* __restrict__ SC2,
    const uint2* __restrict__ loXq,
    const float2* __restrict__ loXm,
    const float* __restrict__ xn,
    float* __restrict__ mixed,
    int H)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int c = lane >> 3, b = lane & 7;
    const int d = blockIdx.x * 8 + warp;

    __shared__ uint4 sXq4[M][16];
    __shared__ float sDx[M][8];
    const uint4* loXq4 = reinterpret_cast<const uint4*>(loXq);
    if (threadIdx.x < M * 16)
        sXq4[threadIdx.x >> 4][threadIdx.x & 15] = loXq4[threadIdx.x];
    if (threadIdx.x < M * 8)
        sDx[threadIdx.x >> 3][threadIdx.x & 7] = loXm[threadIdx.x].x;
    __syncthreads();

    if (d >= H) return;

    uint4 w0 = __ldg(Q4 + ((long long)d * 2 + 0) * 32 + lane);
    uint4 w1 = __ldg(Q4 + ((long long)d * 2 + 1) * 32 + lane);
    float2 ds = __half22float2(__ldg(SC2 + (long long)d * 32 + lane));

    float myXn = 0.0f;
    if (lane < 4 * M)
        myXn = __ldg(xn + (long long)lane * H + d);

    #pragma unroll
    for (int t = 0; t < M; t++)
    {
        uint4 x0 = sXq4[t][2 * b];
        uint4 x1 = sXq4[t][2 * b + 1];
        int s0 = __dp4a((int)w0.x, (int)x0.x, 0);
        s0 = __dp4a((int)w0.y, (int)x0.y, s0);
        s0 = __dp4a((int)w0.z, (int)x0.z, s0);
        s0 = __dp4a((int)w0.w, (int)x0.w, s0);
        int s1 = __dp4a((int)w1.x, (int)x1.x, 0);
        s1 = __dp4a((int)w1.y, (int)x1.y, s1);
        s1 = __dp4a((int)w1.z, (int)x1.z, s1);
        s1 = __dp4a((int)w1.w, (int)x1.w, s1);
        float acc = sDx[t][b] * (ds.x * (float)s0 + ds.y * (float)s1);
        acc += __shfl_xor_sync(0xffffffffu, acc, 4);
        acc += __shfl_xor_sync(0xffffffffu, acc, 2);
        acc += __shfl_xor_sync(0xffffffffu, acc, 1);

        float xv = __shfl_sync(0xffffffffu, myXn, t * 4 + c);
        float term = xv * sigmoidF(acc);
        term += __shfl_down_sync(0xffffffffu, term, 16);
        term += __shfl_down_sync(0xffffffffu, term, 8);
        if (lane == 0)
            mixed[(long long)t * H + d] = term * 0.25f;
    }
}

extern "C" __global__ void __launch_bounds__(256) q4_hc_up_pregated_i8_fast_m1(const uint4* __restrict__ Q4, const __half2* __restrict__ SC2, const uint2* __restrict__ loXq, const float2* __restrict__ loXm, const float* __restrict__ xn, float* __restrict__ mixed, int H) { q4_hc_up_pregated_i8_fast_impl<1>(Q4, SC2, loXq, loXm, xn, mixed, H); }
extern "C" __global__ void __launch_bounds__(256) q4_hc_up_pregated_i8_fast_m2(const uint4* __restrict__ Q4, const __half2* __restrict__ SC2, const uint2* __restrict__ loXq, const float2* __restrict__ loXm, const float* __restrict__ xn, float* __restrict__ mixed, int H) { q4_hc_up_pregated_i8_fast_impl<2>(Q4, SC2, loXq, loXm, xn, mixed, H); }
extern "C" __global__ void __launch_bounds__(256) q4_hc_up_pregated_i8_fast_m3(const uint4* __restrict__ Q4, const __half2* __restrict__ SC2, const uint2* __restrict__ loXq, const float2* __restrict__ loXm, const float* __restrict__ xn, float* __restrict__ mixed, int H) { q4_hc_up_pregated_i8_fast_impl<3>(Q4, SC2, loXq, loXm, xn, mixed, H); }
extern "C" __global__ void __launch_bounds__(256) q4_hc_up_pregated_i8_fast_m4(const uint4* __restrict__ Q4, const __half2* __restrict__ SC2, const uint2* __restrict__ loXq, const float2* __restrict__ loXm, const float* __restrict__ xn, float* __restrict__ mixed, int H) { q4_hc_up_pregated_i8_fast_impl<4>(Q4, SC2, loXq, loXm, xn, mixed, H); }
extern "C" __global__ void __launch_bounds__(256) q4_hc_up_pregated_i8_fast_m5(const uint4* __restrict__ Q4, const __half2* __restrict__ SC2, const uint2* __restrict__ loXq, const float2* __restrict__ loXm, const float* __restrict__ xn, float* __restrict__ mixed, int H) { q4_hc_up_pregated_i8_fast_impl<5>(Q4, SC2, loXq, loXm, xn, mixed, H); }
extern "C" __global__ void __launch_bounds__(256) q4_hc_up_pregated_i8_fast_m6(const uint4* __restrict__ Q4, const __half2* __restrict__ SC2, const uint2* __restrict__ loXq, const float2* __restrict__ loXm, const float* __restrict__ xn, float* __restrict__ mixed, int H) { q4_hc_up_pregated_i8_fast_impl<6>(Q4, SC2, loXq, loXm, xn, mixed, H); }

// Variant 1B: Lossless INT8 Interleaved hcUp + PreGated + Fused _mixed Q8_1 Quantization (for Attn & Head layers!)
// Grid = H / 32 (64 blocks), Block = 512 (16 warps, 2 d-coords/warp -> 2x warps/SM & zero register bloat from sXq4!).
template<int M>
__device__ __forceinline__ void q4_hc_up_pregated_i8_impl(
    const uint4* __restrict__ Q4,
    const __half2* __restrict__ SC2,
    const uint2* __restrict__ loXq,
    const float2* __restrict__ loXm,
    const float* __restrict__ xn,
    float* __restrict__ mixed,
    uint2* __restrict__ mixedXq,
    float2* __restrict__ mixedXm,
    int H)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int c = lane >> 3, b = lane & 7;
    const int dBase = blockIdx.x * 32;

    __shared__ uint4 sXq4[M][16];
    __shared__ float sDx[M][8];
    __shared__ float sXn[M][4][32];
    __shared__ float sMixed[M][32];
    __shared__ int sQsh[M * 32];

    const uint4* loXq4 = reinterpret_cast<const uint4*>(loXq);
    if (threadIdx.x < M * 16)
        sXq4[threadIdx.x >> 4][threadIdx.x & 15] = loXq4[threadIdx.x];
    if (threadIdx.x < M * 8)
        sDx[threadIdx.x >> 3][threadIdx.x & 7] = loXm[threadIdx.x].x;
    for (int idx = threadIdx.x; idx < M * 128; idx += 512)
    {
        int dLoc = idx & 31;
        int row = idx >> 5;
        int dG = dBase + dLoc;
        sXn[row >> 2][row & 3][dLoc] = (dG < H) ? __ldg(xn + (long long)row * H + dG) : 0.0f;
    }
    __syncthreads();

    int d0 = dBase + warp * 2;
    if (d0 < H)
    {
        // Prefetch both d0 and d0+1 weights in parallel to maximize GDDR6 MLP!
        uint4 w0a = __ldg(Q4 + ((long long)d0 * 2 + 0) * 32 + lane);
        uint4 w1a = __ldg(Q4 + ((long long)d0 * 2 + 1) * 32 + lane);
        __half2 sca = __ldg(SC2 + (long long)d0 * 32 + lane);
        bool has1 = (d0 + 1 < H);
        uint4 w0b = has1 ? __ldg(Q4 + ((long long)(d0 + 1) * 2 + 0) * 32 + lane) : make_uint4(0, 0, 0, 0);
        uint4 w1b = has1 ? __ldg(Q4 + ((long long)(d0 + 1) * 2 + 1) * 32 + lane) : make_uint4(0, 0, 0, 0);
        __half2 scb = has1 ? __ldg(SC2 + (long long)(d0 + 1) * 32 + lane) : __floats2half2_rn(0.f, 0.f);

        float2 dsa = __half22float2(sca);
        float2 dsb = __half22float2(scb);
        int dLoc0 = warp * 2;
        int dLoc1 = dLoc0 + 1;

        #pragma unroll
        for (int t = 0; t < M; t++)
        {
            uint4 x0 = sXq4[t][2 * b];
            uint4 x1 = sXq4[t][2 * b + 1];
            float dx = sDx[t][b];

            int s0a = __dp4a((int)w0a.x, (int)x0.x, 0);
            s0a = __dp4a((int)w0a.y, (int)x0.y, s0a);
            s0a = __dp4a((int)w0a.z, (int)x0.z, s0a);
            s0a = __dp4a((int)w0a.w, (int)x0.w, s0a);
            int s1a = __dp4a((int)w1a.x, (int)x1.x, 0);
            s1a = __dp4a((int)w1a.y, (int)x1.y, s1a);
            s1a = __dp4a((int)w1a.z, (int)x1.z, s1a);
            s1a = __dp4a((int)w1a.w, (int)x1.w, s1a);
            float accA = dx * (dsa.x * (float)s0a + dsa.y * (float)s1a);
            accA += __shfl_xor_sync(0xffffffffu, accA, 4);
            accA += __shfl_xor_sync(0xffffffffu, accA, 2);
            accA += __shfl_xor_sync(0xffffffffu, accA, 1);
            float termA = sXn[t][c][dLoc0] * sigmoidF(accA);
            termA += __shfl_down_sync(0xffffffffu, termA, 16);
            termA += __shfl_down_sync(0xffffffffu, termA, 8);
            if (lane == 0)
            {
                float mv = termA * 0.25f;
                mixed[(long long)t * H + d0] = mv;
                sMixed[t][dLoc0] = mv;
            }

            if (has1)
            {
                int s0b = __dp4a((int)w0b.x, (int)x0.x, 0);
                s0b = __dp4a((int)w0b.y, (int)x0.y, s0b);
                s0b = __dp4a((int)w0b.z, (int)x0.z, s0b);
                s0b = __dp4a((int)w0b.w, (int)x0.w, s0b);
                int s1b = __dp4a((int)w1b.x, (int)x1.x, 0);
                s1b = __dp4a((int)w1b.y, (int)x1.y, s1b);
                s1b = __dp4a((int)w1b.z, (int)x1.z, s1b);
                s1b = __dp4a((int)w1b.w, (int)x1.w, s1b);
                float accB = dx * (dsb.x * (float)s0b + dsb.y * (float)s1b);
                accB += __shfl_xor_sync(0xffffffffu, accB, 4);
                accB += __shfl_xor_sync(0xffffffffu, accB, 2);
                accB += __shfl_xor_sync(0xffffffffu, accB, 1);
                float termB = sXn[t][c][dLoc1] * sigmoidF(accB);
                termB += __shfl_down_sync(0xffffffffu, termB, 16);
                termB += __shfl_down_sync(0xffffffffu, termB, 8);
                if (lane == 0)
                {
                    float mv = termB * 0.25f;
                    mixed[(long long)t * H + d0 + 1] = mv;
                    sMixed[t][dLoc1] = mv;
                }
            }
        }
    }

    if (mixedXq)
    {
        __syncthreads();
        if (warp < M)
            quantize_warp_q8_1(sMixed[warp][lane], warp * (H >> 5) + blockIdx.x, lane, warp, sQsh, mixedXq, mixedXm);
    }
}

extern "C" __global__ void __launch_bounds__(512) q4_hc_up_pregated_i8_m1(const uint4* __restrict__ Q4, const __half2* __restrict__ SC2, const uint2* __restrict__ loXq, const float2* __restrict__ loXm, const float* __restrict__ xn, float* __restrict__ mixed, uint2* __restrict__ mixedXq, float2* __restrict__ mixedXm, int H) { q4_hc_up_pregated_i8_impl<1>(Q4, SC2, loXq, loXm, xn, mixed, mixedXq, mixedXm, H); }
extern "C" __global__ void __launch_bounds__(512) q4_hc_up_pregated_i8_m2(const uint4* __restrict__ Q4, const __half2* __restrict__ SC2, const uint2* __restrict__ loXq, const float2* __restrict__ loXm, const float* __restrict__ xn, float* __restrict__ mixed, uint2* __restrict__ mixedXq, float2* __restrict__ mixedXm, int H) { q4_hc_up_pregated_i8_impl<2>(Q4, SC2, loXq, loXm, xn, mixed, mixedXq, mixedXm, H); }
extern "C" __global__ void __launch_bounds__(512) q4_hc_up_pregated_i8_m3(const uint4* __restrict__ Q4, const __half2* __restrict__ SC2, const uint2* __restrict__ loXq, const float2* __restrict__ loXm, const float* __restrict__ xn, float* __restrict__ mixed, uint2* __restrict__ mixedXq, float2* __restrict__ mixedXm, int H) { q4_hc_up_pregated_i8_impl<3>(Q4, SC2, loXq, loXm, xn, mixed, mixedXq, mixedXm, H); }
extern "C" __global__ void __launch_bounds__(512) q4_hc_up_pregated_i8_m4(const uint4* __restrict__ Q4, const __half2* __restrict__ SC2, const uint2* __restrict__ loXq, const float2* __restrict__ loXm, const float* __restrict__ xn, float* __restrict__ mixed, uint2* __restrict__ mixedXq, float2* __restrict__ mixedXm, int H) { q4_hc_up_pregated_i8_impl<4>(Q4, SC2, loXq, loXm, xn, mixed, mixedXq, mixedXm, H); }
extern "C" __global__ void __launch_bounds__(512) q4_hc_up_pregated_i8_m5(const uint4* __restrict__ Q4, const __half2* __restrict__ SC2, const uint2* __restrict__ loXq, const float2* __restrict__ loXm, const float* __restrict__ xn, float* __restrict__ mixed, uint2* __restrict__ mixedXq, float2* __restrict__ mixedXm, int H) { q4_hc_up_pregated_i8_impl<5>(Q4, SC2, loXq, loXm, xn, mixed, mixedXq, mixedXm, H); }
extern "C" __global__ void __launch_bounds__(512) q4_hc_up_pregated_i8_m6(const uint4* __restrict__ Q4, const __half2* __restrict__ SC2, const uint2* __restrict__ loXq, const float2* __restrict__ loXm, const float* __restrict__ xn, float* __restrict__ mixed, uint2* __restrict__ mixedXq, float2* __restrict__ mixedXm, int H) { q4_hc_up_pregated_i8_impl<6>(Q4, SC2, loXq, loXm, xn, mixed, mixedXq, mixedXm, H); }

// Scale lo_inject[m, stride] by 1/hc, apply silu to lo[0..hcLr-1], copy inject[hcLr..stride-1]
extern "C" __global__ void q4_hc_lo_silu(
    const float* __restrict__ loInject,
    float* __restrict__ loOut,
    float* __restrict__ injectOut,
    int m, int hcLr, int hc, int stride)
{
    int t = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= m || i >= stride) return;
    float v = loInject[(long long)t * stride + i] * (1.0f / (float)hc);
    if (i < hcLr)
        loOut[(long long)t * hcLr + i] = siluF(v);
    else if (injectOut)
        injectOut[(long long)t * hc + (i - hcLr)] = v;
}

// TP=2 prefill embed add + broadcast to resHc[m, hc, hidden] (also updates localEmb in-place for MTP catchup)
extern "C" __global__ void q4_pf_embed_add_hc(
    float* __restrict__ localEmb,
    const __half* __restrict__ peer16,
    float* __restrict__ resHc,
    int m, int hc, int hidden)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)m * hidden;
    if (idx >= total) return;
    int t = (int)(idx / hidden);
    int d = (int)(idx - (long long)t * hidden);
    float sum = localEmb[idx] + h2f(peer16[idx]);
    localEmb[idx] = sum;
    for (int c = 0; c < hc; c++)
        resHc[((long long)t * hc + c) * hidden + d] = sum;
}

// Pack F32[n] -> Q8_0 (34 bytes per 32-element block, n % 32 == 0). 1 warp per block (8 warps/CTA).
extern "C" __global__ void q4_f32_to_q8_0(
    const float* __restrict__ src,
    uint8_t* __restrict__ dst,
    long long n)
{
    long long b = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    long long nb = n >> 5;
    if (b >= nb) return;
    int lane = threadIdx.x & 31;
    float v = src[(b << 5) + lane];
    float mx = fabsf(v);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    float d = (mx > 0.0f) ? (mx / 127.0f) : 0.0f;
    float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    int q = __float2int_rn(v * inv);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    uint8_t* blk = dst + b * 34;
    if (lane == 0) *reinterpret_cast<__half*>(blk) = __float2half_rn(d);
    blk[2 + lane] = (uint8_t)(int8_t)q;
}

__device__ __forceinline__ float read_q8_0_elem(const uint8_t* __restrict__ base, long long idx)
{
    const uint8_t* blk = base + (idx >> 5) * 34;
    float d = h2f(__ldg(reinterpret_cast<const __half*>(blk)));
    int8_t q = (int8_t)__ldg(blk + 2 + (idx & 31));
    return d * (float)q;
}

extern "C" __global__ void q4_pf_embed_add_hc_q8(
    float* __restrict__ localEmb,
    const uint8_t* __restrict__ peerQ8,
    float* __restrict__ resHc,
    int m, int hc, int hidden)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)m * hidden;
    if (idx >= total) return;
    int t = (int)(idx / hidden);
    int d = (int)(idx - (long long)t * hidden);
    float sum = localEmb[idx] + read_q8_0_elem(peerQ8, idx);
    localEmb[idx] = sum;
    for (int c = 0; c < hc; c++)
        resHc[((long long)t * hc + c) * hidden + d] = sum;
}

extern "C" __global__ void q4_tp2_pf_ar_hc_combine_q8(
    float* __restrict__ resHc,
    const float* __restrict__ localOut,
    const uint8_t* __restrict__ peerQ8,
    const float* __restrict__ inject,
    int m, int hc, int n)
{
    long long odx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)m * n;
    if (odx >= total) return;
    int t = (int)(odx / n);
    int d = (int)(odx - (long long)t * n);
    float val = localOut[odx] + read_q8_0_elem(peerQ8, odx);
    for (int c = 0; c < hc; c++)
    {
        float p = 2.0f * sigmoidF(inject[(long long)t * hc + c]);
        resHc[((long long)t * hc + c) * n + d] += val * p;
    }
}

extern "C" __global__ void q4_tp2_pf_ar_hc_combine_norm_q8(
    float* __restrict__ resHc,
    const float* __restrict__ localOut,
    const uint8_t* __restrict__ peerQ8,
    const float* __restrict__ inject,
    const float* __restrict__ nextNormW,
    float* __restrict__ nextXn,
    int m, int hc, int n, float eps)
{
    int t = blockIdx.x;
    if (t >= m) return;
    extern __shared__ float sm[]; // n + 8 floats
    float* red = sm + n;

    for (int d = threadIdx.x; d < n; d += blockDim.x)
    {
        long long odx = (long long)t * n + d;
        sm[d] = localOut[odx] + read_q8_0_elem(peerQ8, odx);
    }
    __syncthreads();

    for (int c = 0; c < hc; c++)
    {
        float p = 2.0f * sigmoidF(inject[(long long)t * hc + c]);
        long long base = ((long long)t * hc + c) * n;
        float rv[16];
        float ss = 0.0f;
        int k = 0;
        for (int d = threadIdx.x; d < n; d += blockDim.x)
        {
            float v = resHc[base + d] + sm[d] * p;
            resHc[base + d] = v;
            rv[k++] = v;
            ss += v * v;
        }
        if (nextXn && nextNormW)
        {
            ss = blockReduceSum<8>(ss, red);
            float inv = 1.0f / sqrtf(ss / (float)n + eps);
            const float* wr = nextNormW + (long long)c * n;
            k = 0;
            for (int d = threadIdx.x; d < n; d += blockDim.x)
                nextXn[base + d] = rv[k++] * inv * wr[d];
        }
    }
}

// TP=2 prefill HC combine using peer16[m, n] from UVA pinned buffer + optional fused grouped RMSNorm into nextXn!
// Grid = m, Block = 256, smem = (n + 8) * 4.
extern "C" __global__ void q4_tp2_pf_ar_hc_combine_norm(
    float* __restrict__ resHc,
    const float* __restrict__ localOut,
    const __half* __restrict__ peer16,
    const float* __restrict__ inject,
    const float* __restrict__ nextNormW,
    float* __restrict__ nextXn,
    int m, int hc, int n, float eps)
{
    int t = blockIdx.x;
    if (t >= m) return;
    extern __shared__ float sm[]; // n + 8 floats
    float* red = sm + n;

    for (int d = threadIdx.x; d < n; d += blockDim.x)
    {
        long long odx = (long long)t * n + d;
        sm[d] = localOut[odx] + h2f(peer16[odx]);
    }
    __syncthreads();

    for (int c = 0; c < hc; c++)
    {
        float p = 2.0f * sigmoidF(inject[(long long)t * hc + c]);
        long long base = ((long long)t * hc + c) * n;
        float rv[16]; // handles up to n = 4096 with 256 threads
        float ss = 0.0f;
        int k = 0;
        for (int d = threadIdx.x; d < n; d += blockDim.x)
        {
            float v = resHc[base + d] + sm[d] * p;
            resHc[base + d] = v;
            rv[k++] = v;
            ss += v * v;
        }
        if (nextXn && nextNormW)
        {
            ss = blockReduceSum<8>(ss, red);
            float inv = 1.0f / sqrtf(ss / (float)n + eps);
            const float* wr = nextNormW + (long long)c * n;
            k = 0;
            for (int d = threadIdx.x; d < n; d += blockDim.x)
                nextXn[base + d] = rv[k++] * inv * wr[d];
        }
    }
}

// TP=2 prefill HC combine using peer16[m, n] from UVA pinned buffer (reads peer16 once per element!)
extern "C" __global__ void q4_tp2_pf_ar_hc_combine(
    float* __restrict__ resHc,
    const float* __restrict__ localOut,
    const __half* __restrict__ peer16,
    const float* __restrict__ inject,
    int m, int hc, int n)
{
    long long odx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)m * n;
    if (odx >= total) return;
    int t = (int)(odx / n);
    int d = (int)(odx - (long long)t * n);
    float val = localOut[odx] + h2f(peer16[odx]);
    for (int c = 0; c < hc; c++)
    {
        float p = 2.0f * sigmoidF(inject[(long long)t * hc + c]);
        resHc[((long long)t * hc + c) * n + d] += val * p;
    }
}

// TP=2 UVA AllReduce F32 in-place -> outBuf[m, n] (for small m <= 4, e.g. MTP tokEmbd)
extern "C" __global__ void q4_tp2_ar_f32(
    const float* __restrict__ localIn,
    float* __restrict__ outBuf,
    float* __restrict__ hostBuf0, float* __restrict__ hostBuf1,
    volatile int* __restrict__ seq0, volatile int* __restrict__ seq1,
    const int* __restrict__ dEpoch, int rank, int slot, long long n)
{
    long long bufOff = (long long)slot * n;
    float* myBuf = ((rank == 0) ? hostBuf0 : hostBuf1) + bufOff;
    const float* peerBuf = ((rank == 0) ? hostBuf1 : hostBuf0) + bufOff;
    volatile int* mySeq = ((rank == 0) ? seq0 : seq1) + (long long)slot * 64;
    const int* peerSeq = (const int*)(((rank == 0) ? seq1 : seq0) + (long long)slot * 64);

    for (long long i = threadIdx.x; i < n; i += blockDim.x)
        myBuf[i] = localIn[i];
    __syncthreads();

    if (threadIdx.x == 0)
        q4_tp2_barrier(mySeq, peerSeq, *dEpoch);
    __syncthreads();

    for (long long i = threadIdx.x; i < n; i += blockDim.x)
        outBuf[i] = localIn[i] + ld_cv_f32(peerBuf + i);
}

// HC pre-gated mix: mixed[t, d] = (1/hc) * sum_c xn[t, c, d] * sigmoid(gate[t, c, d])
extern "C" __global__ void q4_hc_pre_gated(
    const float* __restrict__ xn,
    const float* __restrict__ gate,
    float* __restrict__ mixed,
    int m, int hc, int n)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)m * n;
    if (idx >= total) return;
    int t = (int)(idx / n);
    int d = (int)(idx - (long long)t * n);
    float sum = 0.0f;
    for (int c = 0; c < hc; c++)
    {
        long long o = ((long long)t * hc + c) * n + d;
        sum += xn[o] * sigmoidF(gate[o]);
    }
    mixed[idx] = sum * (1.0f / (float)hc);
}

// Local HC combine: res_hc[t, c, d] += blockOut[t, d] * (2 * sigmoid(inject[t, c]))
extern "C" __global__ void q4_hc_combine(
    float* __restrict__ resHc,
    const float* __restrict__ blockOut,
    const float* __restrict__ inject,
    int m, int hc, int n)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)m * hc * n;
    if (idx >= total) return;
    int t = (int)(idx / ((long long)hc * n));
    int rem = (int)(idx - (long long)t * hc * n);
    int c = rem / n;
    int d = rem - c * n;
    float p = 2.0f * sigmoidF(inject[(long long)t * hc + c]);
    resHc[idx] += blockOut[(long long)t * n + d] * p;
}

// TP=2 UVA AllReduce on blockOut[m, n] + HC combine into resHc[m, hc, n] + optional grouped RMSNorm into xn[m, hc, n]
// 1 block of 256 threads (m <= 4, n=2048 -> 8192 elements total!).
extern "C" __global__ void q4_tp2_ar_hc_combine_norm(
    const float* __restrict__ localOut,
    float* __restrict__ resHc,
    const float* __restrict__ inject,
    const float* __restrict__ nextNormW,
    float* __restrict__ nextXn,
    float* __restrict__ hostBuf0, float* __restrict__ hostBuf1,
    volatile int* __restrict__ seq0, volatile int* __restrict__ seq1,
    const int* __restrict__ dEpoch, int rank, int slot,
    int m, int hc, int n, float eps)
{
    extern __shared__ float sm[]; // n floats + 8 red floats
    float* red = sm + n;
    long long total = (long long)m * n;

    long long bufOff = (long long)slot * 6 * n;
    float* myBuf = ((rank == 0) ? hostBuf0 : hostBuf1) + bufOff;
    const float* peerBuf = ((rank == 0) ? hostBuf1 : hostBuf0) + bufOff;
    volatile int* mySeq = ((rank == 0) ? seq0 : seq1) + (long long)slot * 64;
    const int* peerSeq = (const int*)(((rank == 0) ? seq1 : seq0) + (long long)slot * 64);

    for (long long i = threadIdx.x; i < total; i += blockDim.x)
        myBuf[i] = localOut[i];
    __syncthreads();

    if (threadIdx.x == 0)
        q4_tp2_barrier(mySeq, peerSeq, *dEpoch);
    __syncthreads();

    for (int t = 0; t < m; t++)
    {
        for (int d = threadIdx.x; d < n; d += blockDim.x)
            sm[d] = localOut[(long long)t * n + d] + ld_cv_f32(peerBuf + (long long)t * n + d);
        __syncthreads();

        for (int c = 0; c < hc; c++)
        {
            float p = 2.0f * sigmoidF(inject[(long long)t * hc + c]);
            long long base = ((long long)t * hc + c) * n;
            float ss = 0.0f;
            for (int d = threadIdx.x; d < n; d += blockDim.x)
            {
                float rv = resHc[base + d] + sm[d] * p;
                resHc[base + d] = rv;
                ss += rv * rv;
            }
            if (nextXn && nextNormW)
            {
                ss = blockReduceSum<8>(ss, red);
                float inv = 1.0f / sqrtf(ss / (float)n + eps);
                const float* wr = nextNormW + (long long)c * n;
                for (int d = threadIdx.x; d < n; d += blockDim.x)
                    nextXn[base + d] = resHc[base + d] * inv * wr[d];
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ uint4 ld_cv_u4(const uint4* p)
{
    uint4 r;
    asm volatile("ld.relaxed.sys.global.v4.u32 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

// Fast F16-packed TP=2 UVA AllReduce + HC combine + optional grouped RMSNorm for m == 1 (1 block of 256 threads).
extern "C" __global__ void q4_tp2_ar_hc_combine_norm_f16_m1(
    const float* __restrict__ localOut,
    float* __restrict__ resHc,
    const float* __restrict__ inject,
    const float* __restrict__ nextNormW,
    float* __restrict__ nextXn,
    float* __restrict__ hostBuf0, float* __restrict__ hostBuf1,
    volatile int* __restrict__ seq0, volatile int* __restrict__ seq1,
    const int* __restrict__ dEpoch, int rank, int slot,
    int hc, int n, float eps)
{
    extern __shared__ float sm[]; // n floats + 8 red floats
    float* red = sm + n;
    const int n8 = n >> 3;
    const int n4 = n >> 2;

    long long bufOff = (long long)slot * 6 * n; // floats offset (16-byte aligned)
    uint4* myBuf = reinterpret_cast<uint4*>(((rank == 0) ? hostBuf0 : hostBuf1) + bufOff);
    const uint4* peerBuf = reinterpret_cast<const uint4*>(((rank == 0) ? hostBuf1 : hostBuf0) + bufOff);
    volatile int* mySeq = ((rank == 0) ? seq0 : seq1) + (long long)slot * 64;
    const int* peerSeq = (const int*)(((rank == 0) ? seq1 : seq0) + (long long)slot * 64);

    for (int d8 = threadIdx.x; d8 < n8; d8 += blockDim.x)
    {
        float4 a = *reinterpret_cast<const float4*>(localOut + d8 * 8);
        float4 b = *reinterpret_cast<const float4*>(localOut + d8 * 8 + 4);
        __half2 h0 = __floats2half2_rn(a.x, a.y);
        __half2 h1 = __floats2half2_rn(a.z, a.w);
        __half2 h2 = __floats2half2_rn(b.x, b.y);
        __half2 h3 = __floats2half2_rn(b.z, b.w);
        myBuf[d8] = make_uint4(*reinterpret_cast<unsigned int*>(&h0), *reinterpret_cast<unsigned int*>(&h1),
                               *reinterpret_cast<unsigned int*>(&h2), *reinterpret_cast<unsigned int*>(&h3));
    }
    __syncthreads();

    if (threadIdx.x == 0)
        q4_tp2_barrier(mySeq, peerSeq, *dEpoch);
    __syncthreads();

    float4* sm4 = reinterpret_cast<float4*>(sm);
    for (int d8 = threadIdx.x; d8 < n8; d8 += blockDim.x)
    {
        float4 a = *reinterpret_cast<const float4*>(localOut + d8 * 8);
        float4 b = *reinterpret_cast<const float4*>(localOut + d8 * 8 + 4);
        uint4 p = ld_cv_u4(peerBuf + d8);
        const __half2* ph = reinterpret_cast<const __half2*>(&p);
        float2 f0 = __half22float2(ph[0]);
        float2 f1 = __half22float2(ph[1]);
        float2 f2 = __half22float2(ph[2]);
        float2 f3 = __half22float2(ph[3]);
        sm4[d8 * 2 + 0] = make_float4(a.x + f0.x, a.y + f0.y, a.z + f1.x, a.w + f1.y);
        sm4[d8 * 2 + 1] = make_float4(b.x + f2.x, b.y + f2.y, b.z + f3.x, b.w + f3.y);
    }
    __syncthreads();

    for (int c = 0; c < hc; c++)
    {
        float p = 2.0f * sigmoidF(inject[c]);
        long long base = (long long)c * n;
        float4 rv[4];
        float ss = 0.0f;
        int k = 0;
        for (int d4 = threadIdx.x; d4 < n4; d4 += blockDim.x)
        {
            float4 r = *reinterpret_cast<const float4*>(resHc + base + d4 * 4);
            float4 s = sm4[d4];
            r.x += s.x * p; r.y += s.y * p; r.z += s.z * p; r.w += s.w * p;
            *reinterpret_cast<float4*>(resHc + base + d4 * 4) = r;
            rv[k++] = r;
            ss += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
        }
        if (nextXn && nextNormW)
        {
            ss = blockReduceSum<8>(ss, red);
            float inv = 1.0f / sqrtf(ss / (float)n + eps);
            const float* wr = nextNormW + (long long)c * n;
            k = 0;
            for (int d4 = threadIdx.x; d4 < n4; d4 += blockDim.x)
            {
                float4 w = *reinterpret_cast<const float4*>(wr + d4 * 4);
                float4 r = rv[k++];
                *reinterpret_cast<float4*>(nextXn + base + d4 * 4) =
                    make_float4(r.x * inv * w.x, r.y * inv * w.y, r.z * inv * w.z, r.w * inv * w.w);
            }
        }
    }
}

// Fast F16-packed TP=2 UVA AllReduce sum in-place on localOut[m, n] (for m = 2..4, 1 block of 256 threads).
extern "C" __global__ void q4_tp2_ar_f16_sum(
    float* __restrict__ localOut,
    float* __restrict__ hostBuf0, float* __restrict__ hostBuf1,
    volatile int* __restrict__ seq0, volatile int* __restrict__ seq1,
    const int* __restrict__ dEpoch, int rank, int slot,
    int m, int n)
{
    const int total8 = (m * n) >> 3;
    long long bufOff = (long long)slot * 6 * n;
    uint4* myBuf = reinterpret_cast<uint4*>(((rank == 0) ? hostBuf0 : hostBuf1) + bufOff);
    const uint4* peerBuf = reinterpret_cast<const uint4*>(((rank == 0) ? hostBuf1 : hostBuf0) + bufOff);
    volatile int* mySeq = ((rank == 0) ? seq0 : seq1) + (long long)slot * 64;
    const int* peerSeq = (const int*)(((rank == 0) ? seq1 : seq0) + (long long)slot * 64);

    for (int d8 = threadIdx.x; d8 < total8; d8 += blockDim.x)
    {
        float4 a = *reinterpret_cast<const float4*>(localOut + d8 * 8);
        float4 b = *reinterpret_cast<const float4*>(localOut + d8 * 8 + 4);
        __half2 h0 = __floats2half2_rn(a.x, a.y);
        __half2 h1 = __floats2half2_rn(a.z, a.w);
        __half2 h2 = __floats2half2_rn(b.x, b.y);
        __half2 h3 = __floats2half2_rn(b.z, b.w);
        myBuf[d8] = make_uint4(*reinterpret_cast<unsigned int*>(&h0), *reinterpret_cast<unsigned int*>(&h1),
                               *reinterpret_cast<unsigned int*>(&h2), *reinterpret_cast<unsigned int*>(&h3));
    }
    __syncthreads();

    if (threadIdx.x == 0)
        q4_tp2_barrier(mySeq, peerSeq, *dEpoch);
    __syncthreads();

    for (int d8 = threadIdx.x; d8 < total8; d8 += blockDim.x)
    {
        float4 a = *reinterpret_cast<const float4*>(localOut + d8 * 8);
        float4 b = *reinterpret_cast<const float4*>(localOut + d8 * 8 + 4);
        uint4 p = ld_cv_u4(peerBuf + d8);
        const __half2* ph = reinterpret_cast<const __half2*>(&p);
        float2 f0 = __half22float2(ph[0]);
        float2 f1 = __half22float2(ph[1]);
        float2 f2 = __half22float2(ph[2]);
        float2 f3 = __half22float2(ph[3]);
        *reinterpret_cast<float4*>(localOut + d8 * 8) =
            make_float4(a.x + f0.x, a.y + f0.y, a.z + f1.x, a.w + f1.y);
        *reinterpret_cast<float4*>(localOut + d8 * 8 + 4) =
            make_float4(b.x + f2.x, b.y + f2.y, b.z + f3.x, b.w + f3.y);
    }
}

// Fast Q8_0-packed TP=2 UVA AllReduce sum in-place on localOut[m, n] (for non-P2P hosts, m = 2..6, 1 block of 256 threads).
// Packs [m*n] floats -> [m*n] int8_t + [m*n/32] __half scales (8.7 KB vs 16 KB for F16 -> -47% PCIe traffic!).
// All PCIe writes & reads are 16-byte coalesced uint4 transactions.
extern "C" __global__ void q4_tp2_ar_q8_sum(
    float* __restrict__ localOut,
    float* __restrict__ hostBuf0, float* __restrict__ hostBuf1,
    volatile int* __restrict__ seq0, volatile int* __restrict__ seq1,
    const int* __restrict__ dEpoch, int rank, int slot,
    int m, int n)
{
    const int total = m * n;
    const int nBlocks = total >> 5;
    const int total16 = total >> 4;
    const int sg = threadIdx.x >> 3;
    const int subLane = threadIdx.x & 7;

    long long bufOff = (long long)slot * 6 * n;
    uint8_t* myRaw = reinterpret_cast<uint8_t*>(((rank == 0) ? hostBuf0 : hostBuf1) + bufOff);
    const uint8_t* peerRaw = reinterpret_cast<const uint8_t*>(((rank == 0) ? hostBuf1 : hostBuf0) + bufOff);
    uint4* myQ = reinterpret_cast<uint4*>(myRaw);
    const uint4* peerQ = reinterpret_cast<const uint4*>(peerRaw);
    uint4* mySC4 = reinterpret_cast<uint4*>(myRaw + total);
    const uint4* peerSC4 = reinterpret_cast<const uint4*>(peerRaw + total);

    volatile int* mySeq = ((rank == 0) ? seq0 : seq1) + (long long)slot * 64;
    const int* peerSeq = (const int*)(((rank == 0) ? seq1 : seq0) + (long long)slot * 64);

    __shared__ __half sSc[512]; // supports up to m=6, n=2560 (nBlocks <= 480)

    for (int b = sg; b < nBlocks; b += 32)
    {
        float4 v = *reinterpret_cast<const float4*>(localOut + b * 32 + subLane * 4);
        float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        float d = (mx > 0.0f) ? (mx / 127.0f) : 0.0f;
        float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
        int q0 = __float2int_rn(v.x * inv); q0 = q0 > 127 ? 127 : (q0 < -127 ? -127 : q0);
        int q1 = __float2int_rn(v.y * inv); q1 = q1 > 127 ? 127 : (q1 < -127 ? -127 : q1);
        int q2 = __float2int_rn(v.z * inv); q2 = q2 > 127 ? 127 : (q2 < -127 ? -127 : q2);
        int q3 = __float2int_rn(v.w * inv); q3 = q3 > 127 ? 127 : (q3 < -127 ? -127 : q3);
        unsigned int p0 = (unsigned int)(q0 & 0xFF)
                        | ((unsigned int)(q1 & 0xFF) << 8)
                        | ((unsigned int)(q2 & 0xFF) << 16)
                        | ((unsigned int)(q3 & 0xFF) << 24);
        unsigned int p1 = __shfl_down_sync(0xffffffffu, p0, 1);
        unsigned int p2 = __shfl_down_sync(0xffffffffu, p0, 2);
        unsigned int p3 = __shfl_down_sync(0xffffffffu, p0, 3);
        if ((subLane & 3) == 0)
            myQ[b * 2 + (subLane >> 2)] = make_uint4(p0, p1, p2, p3);
        if (subLane == 0)
            sSc[b] = __float2half_rn(d);
    }
    __syncthreads();

    uint4* sSc4 = reinterpret_cast<uint4*>(sSc);
    for (int i = threadIdx.x; i < (nBlocks >> 3); i += 256)
        mySC4[i] = sSc4[i];
    __syncthreads();

    if (threadIdx.x == 0)
        q4_tp2_barrier(mySeq, peerSeq, *dEpoch);
    __syncthreads();

    for (int i = threadIdx.x; i < (nBlocks >> 3); i += 256)
        sSc4[i] = ld_cv_u4(peerSC4 + i);
    __syncthreads();

    for (int j = threadIdx.x; j < total16; j += 256)
    {
        float d = h2f(sSc[j >> 1]);
        uint4 q = ld_cv_u4(peerQ + j);
        const int8_t* qb = reinterpret_cast<const int8_t*>(&q);
        float4* loc4 = reinterpret_cast<float4*>(localOut + (long long)j * 16);
        float4 a0 = loc4[0], a1 = loc4[1], a2 = loc4[2], a3 = loc4[3];
        loc4[0] = make_float4(a0.x + d * (float)qb[0],  a0.y + d * (float)qb[1],  a0.z + d * (float)qb[2],  a0.w + d * (float)qb[3]);
        loc4[1] = make_float4(a1.x + d * (float)qb[4],  a1.y + d * (float)qb[5],  a1.z + d * (float)qb[6],  a1.w + d * (float)qb[7]);
        loc4[2] = make_float4(a2.x + d * (float)qb[8],  a2.y + d * (float)qb[9],  a2.z + d * (float)qb[10], a2.w + d * (float)qb[11]);
        loc4[3] = make_float4(a3.x + d * (float)qb[12], a3.y + d * (float)qb[13], a3.z + d * (float)qb[14], a3.w + d * (float)qb[15]);
    }
}

// Parallel HC combine + optional grouped RMSNorm + vectorized float4 register-only sub-warp Q8_1 quant: Grid = m * hc, Block = 256.
extern "C" __global__ void q4_hc_combine_norm_batch(
    float* __restrict__ resHc,
    const float* __restrict__ blockOut,
    const float* __restrict__ inject,
    const float* __restrict__ nextNormW,
    float* __restrict__ nextXn,
    int m, int hc, int n, float eps,
    uint2* __restrict__ nextXqSeq,
    float2* __restrict__ nextXmeta)
{
    int row = blockIdx.x;
    if (row >= m * hc) return;
    int t = row / hc;
    int c = row - t * hc;
    const int n4 = n >> 2;
    const int nB = n >> 5;
    const int subLane = threadIdx.x & 7;
    __shared__ float red[8];

    float p = 2.0f * sigmoidF(inject[(long long)t * hc + c]);
    const float4* bo4 = reinterpret_cast<const float4*>(blockOut + (long long)t * n);
    float4* res4 = reinterpret_cast<float4*>(resHc + (long long)row * n);

    float4 rv[4];
    float ss = 0.0f;
    if (n4 <= 1024)
    {
        int k = 0;
        for (int d4 = threadIdx.x; d4 < n4; d4 += 256)
        {
            float4 r = res4[d4];
            float4 s = bo4[d4];
            r.x += s.x * p; r.y += s.y * p; r.z += s.z * p; r.w += s.w * p;
            res4[d4] = r;
            rv[k++] = r;
            ss += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
        }
        if (nextXn && nextNormW)
        {
            ss = blockReduceSum<8>(ss, red);
            float inv = 1.0f / sqrtf(ss / (float)n + eps);
            const float4* wr4 = reinterpret_cast<const float4*>(nextNormW + (long long)c * n);
            float4* xn4 = reinterpret_cast<float4*>(nextXn + (long long)row * n);
            k = 0;
            for (int d4 = threadIdx.x; d4 < n4; d4 += 256)
            {
                float4 w = wr4[d4];
                float4 r = rv[k++];
                float4 xv = make_float4(r.x * inv * w.x, r.y * inv * w.y, r.z * inv * w.z, r.w * inv * w.w);
                xn4[d4] = xv;
                if (nextXqSeq)
                    quantize_subwarp8_q8_1(xv, row * nB + (d4 >> 3), subLane, nextXqSeq, nextXmeta);
            }
        }
    }
    else
    {
        for (int d4 = threadIdx.x; d4 < n4; d4 += 256)
        {
            float4 r = res4[d4];
            float4 s = bo4[d4];
            r.x += s.x * p; r.y += s.y * p; r.z += s.z * p; r.w += s.w * p;
            res4[d4] = r;
            ss += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
        }
        if (nextXn && nextNormW)
        {
            ss = blockReduceSum<8>(ss, red);
            float inv = 1.0f / sqrtf(ss / (float)n + eps);
            const float4* wr4 = reinterpret_cast<const float4*>(nextNormW + (long long)c * n);
            float4* xn4 = reinterpret_cast<float4*>(nextXn + (long long)row * n);
            for (int d4 = threadIdx.x; d4 < n4; d4 += 256)
            {
                float4 w = wr4[d4];
                float4 r = res4[d4];
                float4 xv = make_float4(r.x * inv * w.x, r.y * inv * w.y, r.z * inv * w.z, r.w * inv * w.w);
                xn4[d4] = xv;
                if (nextXqSeq)
                    quantize_subwarp8_q8_1(xv, row * nB + (d4 >> 3), subLane, nextXqSeq, nextXmeta);
            }
        }
    }
}

// Batched async state rollback for MTP verify rejection (replaces 60+ synchronous DtoD calls with 1 async kernel).
// Grid = (count, 16), Block = 256. All buffers are 16-byte aligned and byte sizes are multiples of 16.
extern "C" __global__ void q4_rollback_states(
    const unsigned long long* __restrict__ dstPtrs,
    const unsigned long long* __restrict__ srcBasePtrs,
    const int* __restrict__ sizesBytes,
    int snapIdx, int count)
{
    int idx = blockIdx.x;
    if (idx >= count) return;
    int bytes = sizesBytes[idx];
    int n16 = bytes >> 4;
    uint4* dst = reinterpret_cast<uint4*>(dstPtrs[idx]);
    const uint4* src = reinterpret_cast<const uint4*>(srcBasePtrs[idx] + (unsigned long long)snapIdx * (unsigned long long)bytes);
    int stride = gridDim.y * blockDim.x;
    int tid = blockIdx.y * blockDim.x + threadIdx.x;
    for (int i = tid; i < n16; i += stride)
        dst[i] = src[i];
}

// MTP input preparation:
//   e_norm = rmsnorm(tokEmbd, enormW) -> repeated hc times
//   h_norm = rmsnorm(hFlat, hnormW) over hc * n
//   ehOut[t * hc + c, 0..2n-1] = [e_norm[t], h_norm[t, c]]
extern "C" __global__ void q4_mtp_eh_prep(
    const float* __restrict__ tokEmbd,
    const float* __restrict__ hFlat,
    const float* __restrict__ enormW,
    const float* __restrict__ hnormW,
    float* __restrict__ ehOut,
    int m, int hc, int n, float eps)
{
    int t = blockIdx.x;
    if (t >= m) return;
    __shared__ float red[8];
    extern __shared__ float sm[]; // n floats for e_norm

    const float* er = tokEmbd + (long long)t * n;
    float ssE = 0.0f;
    for (int d = threadIdx.x; d < n; d += blockDim.x)
    {
        float v = er[d];
        ssE += v * v;
    }
    ssE = blockReduceSum<8>(ssE, red);
    float invE = 1.0f / sqrtf(ssE / (float)n + eps);
    for (int d = threadIdx.x; d < n; d += blockDim.x)
        sm[d] = er[d] * invE * enormW[d];
    __syncthreads();

    int hcDim = hc * n;
    const float* hr = hFlat + (long long)t * hcDim;
    float ssH = 0.0f;
    for (int i = threadIdx.x; i < hcDim; i += blockDim.x)
    {
        float v = hr[i];
        ssH += v * v;
    }
    ssH = blockReduceSum<8>(ssH, red);
    float invH = 1.0f / sqrtf(ssH / (float)hcDim + eps);

    for (int c = 0; c < hc; c++)
    {
        float* dst = ehOut + ((long long)t * hc + c) * (2 * n);
        for (int d = threadIdx.x; d < n; d += blockDim.x)
        {
            dst[d] = sm[d];
            dst[n + d] = hr[c * n + d] * invH * hnormW[c * n + d];
        }
    }
}

// =====================================================================
// 4. PLE (blk.1) Kernels
// =====================================================================

// Grid = m * hc blocks, Block = 256.
// Computes gated[t, c, d] = value[t, d] * gate[t, c] and normalized[t, c, d] = rmsnorm(gated[t, c, :], normConvW[c, :])
extern "C" __global__ void q4_ple_gate_norm(
    const float* __restrict__ keyRaw,
    const float* __restrict__ resHc,
    const float* __restrict__ value,
    const float* __restrict__ normKeyW,
    const float* __restrict__ normQueryW,
    const float* __restrict__ normConvW,
    float* __restrict__ gatedOut,
    float* __restrict__ normConvOut,
    int m, int hc, int n, float eps)
{
    int row = blockIdx.x;
    if (row >= m * hc) return;
    int t = row / hc;
    int c = row % hc;
    __shared__ float red[8];

    const float* kr = keyRaw + (long long)row * n;
    const float* qr = resHc + (long long)row * n;
    const float* wk = normKeyW + (long long)c * n;
    const float* wq = normQueryW + (long long)c * n;
    const float* wc = normConvW + (long long)c * n;
    const float* vr = value + (long long)t * n;

    float ssK = 0.0f, ssQ = 0.0f;
    for (int d = threadIdx.x; d < n; d += blockDim.x)
    {
        float kv = kr[d], qv = qr[d];
        ssK += kv * kv;
        ssQ += qv * qv;
    }
    ssK = blockReduceSum<8>(ssK, red);
    ssQ = blockReduceSum<8>(ssQ, red);
    float invK = 1.0f / sqrtf(ssK / (float)n + eps);
    float invQ = 1.0f / sqrtf(ssQ / (float)n + eps);

    float dot = 0.0f;
    for (int d = threadIdx.x; d < n; d += blockDim.x)
    {
        float kn = kr[d] * invK * wk[d];
        float qn = qr[d] * invQ * wq[d];
        dot += kn * qn;
    }
    dot = blockReduceSum<8>(dot, red);
    float s = dot * rsqrtf((float)n);
    float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
    float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
    float gate = sigmoidF(sgn * mag);

    float ssG = 0.0f;
    float* gd = gatedOut + (long long)row * n;
    for (int d = threadIdx.x; d < n; d += blockDim.x)
    {
        float gv = vr[d] * gate;
        gd[d] = gv;
        ssG += gv * gv;
    }
    ssG = blockReduceSum<8>(ssG, red);
    float invG = 1.0f / sqrtf(ssG / (float)n + eps);
    float* nc = normConvOut + (long long)row * n;
    for (int d = threadIdx.x; d < n; d += blockDim.x)
        nc[d] = gd[d] * invG * wc[d];
}

// Dilated causal depthwise conv (kern=4, dil=3, hist=9 slots) + silu + add gated + add resHc
// convW: [hcDim, 4] F16 (ne[0]=4, ne[1]=hcDim -> channel c tap k is convW[c*4 + k])
// ring: [9, hcDim] F32 circular buffer, writeIdx0 in [0..8]
// If snapRings != nullptr and m > 1: saves ring state after token t=0..m-2 into snapRings[t * 9 * hcDim]
extern "C" __global__ void q4_ple_conv_silu_add(
    const float* __restrict__ normConv,
    const float* __restrict__ gated,
    const __half* __restrict__ convW,
    float* __restrict__ ring,
    float* __restrict__ resHc,
    float* __restrict__ snapRings,
    int m, int writeIdx0, int hcDim, const int* __restrict__ dPos)
{
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= hcDim) return;
    const int hist = 9;
    float w0 = h2f(convW[ch * 4 + 0]);
    float w1 = h2f(convW[ch * 4 + 1]);
    float w2 = h2f(convW[ch * 4 + 2]);
    float w3 = h2f(convW[ch * 4 + 3]);

    float r[9];
    #pragma unroll
    for (int s = 0; s < 9; s++) r[s] = ring[(long long)s * hcDim + ch];

    int widx = dPos ? (*dPos % hist) : writeIdx0;
    for (int t = 0; t < m; t++)
    {
        float cur = normConv[(long long)t * hcDim + ch];
        // t - 9 is at widx, t - 6 is at (widx + 3) % 9, t - 3 is at (widx + 6) % 9
        int i0 = widx;
        int i1 = (widx + 3); if (i1 >= hist) i1 -= hist;
        int i2 = (widx + 6); if (i2 >= hist) i2 -= hist;
        float cv = w0 * r[i0] + w1 * r[i1] + w2 * r[i2] + w3 * cur;
        float out = siluF(cv) + gated[(long long)t * hcDim + ch];
        resHc[(long long)t * hcDim + ch] += out;

        r[widx] = cur;
        widx++; if (widx == hist) widx = 0;

        if (snapRings && t + 1 < m)
        {
            float* sp = snapRings + (long long)t * hist * hcDim;
            #pragma unroll
            for (int s = 0; s < 9; s++) sp[(long long)s * hcDim + ch] = r[s];
        }
    }
    #pragma unroll
    for (int s = 0; s < 9; s++) ring[(long long)s * hcDim + ch] = r[s];
}

// =====================================================================
// 5. GDN Kernels (conv + decode/verify recurrence with sigmoid(z))
// =====================================================================

// Conv step with snapshot for MTP verify (m <= 4), kernel=4 (ring=3 slots), supports strided input (reads qkvz directly!)
// wT: [4, qkvDim] F32 (tap-major)
extern "C" __global__ void q4_conv_step_snap(
    const float* __restrict__ qkv,
    const float* __restrict__ wT,
    float* __restrict__ ring,
    float* __restrict__ convOut,
    float* __restrict__ snapRings,
    int m, int writeIdx0, int qkvDim, int qkvStride, const int* __restrict__ dPos)
{
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= qkvDim) return;
    float w0 = wT[0 * qkvDim + ch];
    float w1 = wT[1 * qkvDim + ch];
    float w2 = wT[2 * qkvDim + ch];
    float w3 = wT[3 * qkvDim + ch];

    float r0 = ring[0 * qkvDim + ch];
    float r1 = ring[1 * qkvDim + ch];
    float r2 = ring[2 * qkvDim + ch];

    int widx = dPos ? (*dPos % 3) : writeIdx0;
    for (int t = 0; t < m; t++)
    {
        float cur = qkv[(long long)t * qkvStride + ch];
        float a = (widx == 0) ? r0 : ((widx == 1) ? r1 : r2);
        float b = (widx == 0) ? r1 : ((widx == 1) ? r2 : r0);
        float c = (widx == 0) ? r2 : ((widx == 1) ? r0 : r1);
        float sum = w0 * a + w1 * b + w2 * c + w3 * cur;
        convOut[(long long)t * qkvDim + ch] = siluF(sum);

        if (widx == 0) r0 = cur;
        else if (widx == 1) r1 = cur;
        else r2 = cur;
        widx = (widx == 2) ? 0 : (widx + 1);

        if (snapRings && t + 1 < m)
        {
            float* sp = snapRings + (long long)t * 3 * qkvDim;
            sp[0 * qkvDim + ch] = r0;
            sp[1 * qkvDim + ch] = r1;
            sp[2 * qkvDim + ch] = r2;
        }
    }
    ring[0 * qkvDim + ch] = r0;
    ring[1 * qkvDim + ch] = r1;
    ring[2 * qkvDim + ch] = r2;
}

// Split QKVZ [m, 2*qkDim + vDim + vDim] -> qkv [m, 2*qkDim + vDim], z [m, vDim]
extern "C" __global__ void q4_gdn_split_qkvz(
    const float* __restrict__ qkvz,
    float* __restrict__ qkv,
    float* __restrict__ z,
    int m, int qkvDim, int vDim)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int stride = qkvDim + vDim;
    long long total = (long long)m * stride;
    if (idx >= total) return;
    int t = (int)(idx / stride);
    int c = (int)(idx - (long long)t * stride);
    float val = qkvz[idx];
    if (c < qkvDim) qkv[(long long)t * qkvDim + c] = val;
    else z[(long long)t * vDim + (c - qkvDim)] = val;
}

// GDN decode / MTP-verify step v2: Grid = (numHeads, 4) = 64 blocks (fills all 40 SMs!), Block = 128 (4 warps).
// Each block handles 32 contiguous r-coords (coalesced 128B lines); each warp handles 32 c-rows -> stReg[32] (ZERO register spill!).
// Writes un-normed coreVal [m, numHeads, 128] -> coreOut; followed by fused q4_gdn_rmsnorm_sig_q8!
extern "C" __global__ void q4_gdn_step_sig(
    const float* __restrict__ convOut,
    const float* __restrict__ ba,
    const float* __restrict__ ssmA,
    const float* __restrict__ dtBias,
    float* __restrict__ state,
    float* __restrict__ coreOut,
    float* __restrict__ snapStates,
    int m, int qkDim, int vDim, int numHeads, int numKHeads, float eps)
{
    const int h = blockIdx.x;
    const int by = blockIdx.y; // 0..3 -> r in [by*32 .. by*32 + 31]
    const int tid = threadIdx.x;
    const int warp = tid >> 5; // 0..3 -> c in [warp*32 .. warp*32 + 31]
    const int lane = tid & 31;
    const int r = by * 32 + lane;
    const int c0 = warp * 32;
    const int srcHead = h % numKHeads;
    const int convRow = 2 * qkDim + vDim;
    const long long stateSize = 128 * 128;

    __shared__ float qh[128], kh[128], red[8], sPart[4][32];
    float* st = state + (long long)h * stateSize;
    float stReg[32];
    #pragma unroll
    for (int i = 0; i < 32; i++) stReg[i] = st[(c0 + i) * 128 + r];

    const float ssmAH = ssmA[h];
    const float dtBiasH = dtBias[h];

    for (int t = 0; t < m; t++)
    {
        const float* crow = convOut + (long long)t * convRow;
        float qv = crow[srcHead * 128 + tid];
        float kv = crow[qkDim + srcHead * 128 + tid];

        float qss = blockReduceSum<4>(qv * qv, red);
        float qInv = rsqrtf(qss + eps) * rsqrtf(128.0f);
        qh[tid] = qv * qInv;

        float kss = blockReduceSum<4>(kv * kv, red);
        float kInv = rsqrtf(kss + eps);
        kh[tid] = kv * kInv;
        __syncthreads();

        const float* bar = ba + (long long)t * (2 * numHeads);
        float betaH = sigmoidF(bar[h]);
        float decay = expf(softplusF(bar[numHeads + h] + dtBiasH) * ssmAH);

        float kvMem = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; i++)
        {
            float s = stReg[i] * decay;
            stReg[i] = s;
            kvMem += s * kh[c0 + i];
        }
        sPart[warp][lane] = kvMem;
        __syncthreads();

        float kvTot = sPart[0][lane] + sPart[1][lane] + sPart[2][lane] + sPart[3][lane];
        float vv = crow[2 * qkDim + h * 128 + r];
        float delta = (vv - kvTot) * betaH;

        float coreW = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; i++)
        {
            float s = stReg[i] + kh[c0 + i] * delta;
            stReg[i] = s;
            coreW += s * qh[c0 + i];
        }
        sPart[warp][lane] = coreW;
        __syncthreads();

        if (warp == 0)
        {
            float coreVal = sPart[0][lane] + sPart[1][lane] + sPart[2][lane] + sPart[3][lane];
            coreOut[(long long)t * vDim + h * 128 + r] = coreVal;
        }

        if (snapStates && t + 1 < m)
        {
            float* sp = snapStates + ((long long)t * numHeads + h) * stateSize;
            #pragma unroll
            for (int i = 0; i < 32; i++) sp[(c0 + i) * 128 + r] = stReg[i];
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 32; i++) st[(c0 + i) * 128 + r] = stReg[i];
}

// Fused GDN head RMSNorm + ssmNorm * sigmoid(z from strided qkvz) + Q8_1 quantization directly into xqSeq/xmeta!
// Grid = (numHeads, m), Block = 128 (4 warps = 4 Q8_1 blocks of 32).
extern "C" __global__ void q4_gdn_rmsnorm_sig_q8(
    const float* __restrict__ coreIn,
    const float* __restrict__ qkvz,
    const float* __restrict__ ssmNorm,
    uint2* __restrict__ xqSeq,
    float2* __restrict__ xmeta,
    float* __restrict__ gatedOut,
    int qkvDim, int vDim, int numHeads, float eps)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    int r = threadIdx.x; // 0..127
    int wid = r >> 5, lane = r & 31;
    __shared__ float red[8];
    __shared__ int qsh[128];

    long long idx = (long long)t * vDim + h * 128 + r;
    float cv = coreIn[idx];
    float css = blockReduceSum<4>(cv * cv, red);
    float rmsInv = rsqrtf(css / 128.0f + eps);
    float zv = qkvz[(long long)t * (qkvDim + vDim) + qkvDim + h * 128 + r];
    float val = cv * rmsInv * ssmNorm[r] * sigmoidF(zv);
    if (gatedOut) gatedOut[idx] = val;

    int tb = t * (vDim >> 5) + h * 4 + wid;
    quantize_warp_q8_1(val, tb, lane, wid, qsh, xqSeq, xmeta);
}

// =====================================================================
// 6. MoE Kernels (Router + Decode/Verify __dp4a + Prefill Grouped)
// =====================================================================

// Router: logits[m, 256] -> softmax -> top-8 normalized indices & weights
// Grid = m blocks, Block = 256 threads.
extern "C" __global__ void q4_moe_router_topk8(
    const float* __restrict__ logits,
    int* __restrict__ topIdx,
    float* __restrict__ topW,
    int m, int nExp)
{
    int t = blockIdx.x;
    if (t >= m) return;
    int e = threadIdx.x;
    __shared__ float sVal[256];
    __shared__ int sIdx[256];

    float x = (e < nExp) ? logits[(long long)t * nExp + e] : NINF_F;
    sVal[e] = x;
    __syncthreads();

    // Max over 256
    for (int s = 128; s > 0; s >>= 1)
    {
        if (e < s) sVal[e] = fmaxf(sVal[e], sVal[e + s]);
        __syncthreads();
    }
    float mx = sVal[0];
    __syncthreads();

    float ex = (e < nExp) ? expf(x - mx) : 0.0f;
    sVal[e] = ex;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1)
    {
        if (e < s) sVal[e] += sVal[e + s];
        __syncthreads();
    }
    float prob = ex / sVal[0];
    float cur = prob;

    int chosenIdx[8];
    float chosenW[8];
    float wSum = 0.0f;

    #pragma unroll
    for (int k = 0; k < 8; k++)
    {
        sVal[e] = cur;
        sIdx[e] = e;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1)
        {
            if (e < s)
            {
                if (sVal[e + s] > sVal[e] || (sVal[e + s] == sVal[e] && sIdx[e + s] < sIdx[e]))
                {
                    sVal[e] = sVal[e + s];
                    sIdx[e] = sIdx[e + s];
                }
            }
            __syncthreads();
        }
        int bestE = sIdx[0];
        float bestW = sVal[0];
        if (e == 0) { chosenIdx[k] = bestE; chosenW[k] = bestW; wSum += bestW; }
        if (e == bestE) cur = NINF_F;
        __syncthreads();
    }

    if (e == 0)
    {
        float inv = 1.0f / fmaxf(wSum, 6.103515625e-5f);
        for (int k = 0; k < 8; k++)
        {
            topIdx[t * 8 + k] = chosenIdx[k];
            topW[t * 8 + k] = chosenW[k] * inv;
        }
    }
}

// Unpack 1 IQ4_XS super-block (256 cols) for 1 lane (lane 0..31) with single 8-byte header load + zero-bank-conflict __shfl_sync LUT
__device__ __forceinline__ void unpack_iq4_xs_lane(
    const uint8_t* w, int iq4_lut, int lane, unsigned int& w0, unsigned int& w1, float& dlOut)
{
    int ib = lane >> 2;
    int part = lane & 3;
    uint2 hdr = __ldg(reinterpret_cast<const uint2*>(w));
    float d = h2f(__ushort_as_half((uint16_t)(hdr.x & 0xFFFFu)));
    uint16_t scales_h = (uint16_t)(hdr.x >> 16);
    int ls = ((hdr.y >> (4 * ib)) & 0x0F) | (((scales_h >> (2 * ib)) & 3) << 4);
    dlOut = d * (float)(ls - 32);

    uint2 q01 = __ldg(reinterpret_cast<const uint2*>(w + 8 + ib * 16 + ((part & 1) << 3)));
    int sh = (part >> 1) * 4;
    unsigned int n0 = (q01.x >> sh) & 0x0F0F0F0Fu;
    unsigned int n1 = (q01.y >> sh) & 0x0F0F0F0Fu;

    w0 = ((unsigned int)(uint8_t)__shfl_sync(0xffffffffu, iq4_lut, (int)(n0 & 0xFu), 16))
       | ((unsigned int)(uint8_t)__shfl_sync(0xffffffffu, iq4_lut, (int)((n0 >> 8) & 0xFu), 16) << 8)
       | ((unsigned int)(uint8_t)__shfl_sync(0xffffffffu, iq4_lut, (int)((n0 >> 16) & 0xFu), 16) << 16)
       | ((unsigned int)(uint8_t)__shfl_sync(0xffffffffu, iq4_lut, (int)((n0 >> 24) & 0xFu), 16) << 24);
    w1 = ((unsigned int)(uint8_t)__shfl_sync(0xffffffffu, iq4_lut, (int)(n1 & 0xFu), 16))
       | ((unsigned int)(uint8_t)__shfl_sync(0xffffffffu, iq4_lut, (int)((n1 >> 8) & 0xFu), 16) << 8)
       | ((unsigned int)(uint8_t)__shfl_sync(0xffffffffu, iq4_lut, (int)((n1 >> 16) & 0xFu), 16) << 16)
       | ((unsigned int)(uint8_t)__shfl_sync(0xffffffffu, iq4_lut, (int)((n1 >> 24) & 0xFu), 16) << 24);
}

__device__ __forceinline__ void unpack_q5_k_lane(
    const uint8_t* w, int lane, unsigned int& v0, unsigned int& v1, float& dsOut, float& dmOut)
{
    int sub = lane >> 2;
    int posB = (lane & 3) * 8;
    int sh = (sub & 1) * 4;
    uint4 hdr = __ldg(reinterpret_cast<const uint4*>(w));
    unpack_k4_hdr(hdr, sub, dsOut, dmOut);

    uint2 q01 = __ldg(reinterpret_cast<const uint2*>(w + 48 + (sub >> 1) * 32 + posB));
    uint2 h01 = __ldg(reinterpret_cast<const uint2*>(w + 16 + posB));
    v0 = ((q01.x >> sh) & 0x0F0F0F0Fu) | (((h01.x >> sub) & 0x01010101u) << 4);
    v1 = ((q01.y >> sh) & 0x0F0F0F0Fu) | (((h01.y >> sub) & 0x01010101u) << 4);
}

__device__ __forceinline__ void unpack_q4_k_lane(
    const uint8_t* w, int lane, unsigned int& v0, unsigned int& v1, float& dsOut, float& dmOut)
{
    int sub = lane >> 2;
    int posB = (lane & 3) * 8;
    int sh = (sub & 1) * 4;
    uint4 hdr = __ldg(reinterpret_cast<const uint4*>(w));
    unpack_k4_hdr(hdr, sub, dsOut, dmOut);

    uint2 q01 = __ldg(reinterpret_cast<const uint2*>(w + 16 + (sub >> 1) * 32 + posB));
    v0 = (q01.x >> sh) & 0x0F0F0F0Fu;
    v1 = (q01.y >> sh) & 0x0F0F0F0Fu;
}

// Compute __dp4a dot product of 1 Q5_K super-block (256 cols) for 1 lane (lane 0..31)
__device__ __forceinline__ int dp4a_q5_k_lane(
    const uint8_t* w, const uint2* xqSeq, int lane, float& dsOut, float& dmOut)
{
    unsigned int v0, v1;
    unpack_q5_k_lane(w, lane, v0, v1, dsOut, dmOut);
    int sub = lane >> 2;
    uint2 xq = __ldg(xqSeq + sub * 4 + (lane & 3));
    int sumi = __dp4a((int)v0, (int)xq.x, 0);
    sumi = __dp4a((int)v1, (int)xq.y, sumi);
    sumi += __shfl_xor_sync(0xffffffffu, sumi, 1);
    sumi += __shfl_xor_sync(0xffffffffu, sumi, 2);
    return sumi;
}

// Compute __dp4a dot product of 1 Q4_K super-block (256 cols) for 1 lane (lane 0..31)
__device__ __forceinline__ int dp4a_q4_k_lane(
    const uint8_t* w, const uint2* xqSeq, int lane, float& dsOut, float& dmOut)
{
    unsigned int v0, v1;
    unpack_q4_k_lane(w, lane, v0, v1, dsOut, dmOut);
    int sub = lane >> 2;
    uint2 xq = __ldg(xqSeq + sub * 4 + (lane & 3));
    int sumi = __dp4a((int)v0, (int)xq.x, 0);
    sumi = __dp4a((int)v1, (int)xq.y, sumi);
    sumi += __shfl_xor_sync(0xffffffffu, sumi, 1);
    sumi += __shfl_xor_sync(0xffffffffu, sumi, 2);
    return sumi;
}

// Fused decode MoE front-end (m=1..4, nExp=256, cols%256==0), one launch replacing
// router F16 GEMV + shared-expert gate F32 GEMV + Q8_1 quantize of x + top-8 (+ dedup when m>=2).
// Blocks [0, nExp/2): 2 router rows each (128 threads/row, same summation order as q4_gemv_f16_mw).
// Block nExp/2: shared-expert gate logit (same order as q4_gemv_f32_mw).
// Blocks after that: Q8_1 quantization of x (8 warps x 32 values each).
// The last block to finish (atomic ticket, self-resetting) runs softmax/top-8 per token (warp per token).
template<int M>
__device__ __forceinline__ void q4_moe_pre_impl(
    const __half* __restrict__ routerW, const float* __restrict__ shGateInpW, long long shRowBytes,
    const float* __restrict__ x, float* __restrict__ logits, float* __restrict__ shGateLogit,
    uint2* __restrict__ xqSeq, float2* __restrict__ xmeta,
    int* __restrict__ topIdx, float* __restrict__ topW,
    int* __restrict__ uniqExp, int* __restrict__ uniqCnt, int* __restrict__ uniqSlots, int* __restrict__ dNumUniq,
    int* __restrict__ ticket, int cols)
{
    const int nExp = 256;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nRouterBlocks = nExp >> 1;
    __shared__ float red[M][8];
    __shared__ int qsh[8 * 32];
    __shared__ int sIsLast;
    __shared__ int sTop[48];
    __shared__ int sIsFirst[48];
    __shared__ int sUniqOrd[48];

    if ((int)blockIdx.x < nRouterBlocks)
    {
        const int half = tid >> 7;
        const int tr = tid & 127;
        const int row = blockIdx.x * 2 + half;
        const uint4* w4 = reinterpret_cast<const uint4*>(routerW + (long long)row * cols);
        const int n8 = cols >> 3;
        float acc[M];
        #pragma unroll
        for (int t = 0; t < M; t++) acc[t] = 0.f;
        for (int j = tr; j < n8; j += 128)
        {
            uint4 u = __ldg(w4 + j);
            const __half2* h2 = reinterpret_cast<const __half2*>(&u);
            float2 f0 = __half22float2(h2[0]);
            float2 f1 = __half22float2(h2[1]);
            float2 f2 = __half22float2(h2[2]);
            float2 f3 = __half22float2(h2[3]);
            #pragma unroll
            for (int t = 0; t < M; t++)
            {
                const float* xt = x + (long long)t * cols + j * 8;
                float4 x0 = __ldg(reinterpret_cast<const float4*>(xt));
                float4 x1 = __ldg(reinterpret_cast<const float4*>(xt + 4));
                acc[t] += f0.x * x0.x + f0.y * x0.y + f1.x * x0.z + f1.y * x0.w
                        + f2.x * x1.x + f2.y * x1.y + f3.x * x1.z + f3.y * x1.w;
            }
        }
        #pragma unroll
        for (int t = 0; t < M; t++)
        {
            float s = warp_sum(acc[t]);
            if (lane == 0) red[t][warp] = s;
        }
        __syncthreads();
        if (tr < M)
        {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 4; w++) tot += red[tr][half * 4 + w];
            logits[(long long)tr * nExp + row] = tot;
        }
    }
    else if ((int)blockIdx.x == nRouterBlocks)
    {
        const float4* w4 = reinterpret_cast<const float4*>(shGateInpW);
        const int n4 = cols >> 2;
        float acc[M];
        #pragma unroll
        for (int t = 0; t < M; t++) acc[t] = 0.f;
        for (int j = tid; j < n4; j += 256)
        {
            float4 wv = __ldg(w4 + j);
            #pragma unroll
            for (int t = 0; t < M; t++)
            {
                float4 xv = __ldg(reinterpret_cast<const float4*>(x + (long long)t * cols) + j);
                acc[t] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
            }
        }
        #pragma unroll
        for (int t = 0; t < M; t++)
        {
            float s = warp_sum(acc[t]);
            if (lane == 0) red[t][warp] = s;
        }
        __syncthreads();
        if (tid < M)
        {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; w++) tot += red[tid][w];
            shGateLogit[tid] = tot;
        }
    }
    else
    {
        const int tb = (blockIdx.x - nRouterBlocks - 1) * 8 + warp;
        if (tb < M * (cols >> 5))
        {
            float xv = __ldg(x + (long long)tb * 32 + lane);
            quantize_warp_q8_1(xv, tb, lane, warp, qsh, xqSeq, xmeta);
        }
    }

    __threadfence();
    __syncthreads();
    if (tid == 0)
    {
        int v = atomicAdd(ticket, 1);
        sIsLast = (v == (int)gridDim.x - 1);
        if (sIsLast) *ticket = 0;
    }
    __syncthreads();
    if (!sIsLast) return;
    __threadfence();

    if (warp < M)
    {
        const int t = warp;
        float v[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) v[i] = __ldcg(logits + (long long)t * nExp + lane + 32 * i);
        float mx = v[0];
        #pragma unroll
        for (int i = 1; i < 8; i++) mx = fmaxf(mx, v[i]);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        float ex[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) ex[i] = expf(v[i] - mx);
        // Same summation tree as the 256-thread shared-memory reduction in q4_moe_router_topk8
        float s4[4];
        #pragma unroll
        for (int i = 0; i < 4; i++) s4[i] = ex[i] + ex[i + 4];
        float s2a = s4[0] + s4[2], s2b = s4[1] + s4[3];
        float sum = s2a + s2b;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
        sum = __shfl_sync(0xffffffffu, sum, 0);
        float cur[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) cur[i] = ex[i] / sum;

        float wSum = 0.0f;
        int myIdx = 0;
        float myW = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; k++)
        {
            float bv = cur[0];
            int bi = lane;
            #pragma unroll
            for (int i = 1; i < 8; i++)
                if (cur[i] > bv) { bv = cur[i]; bi = lane + 32 * i; }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1)
            {
                float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            wSum += bv;
            if (lane == k) { myIdx = bi; myW = bv; }
            if ((bi & 31) == lane)
            {
                #pragma unroll
                for (int i = 0; i < 8; i++) if (i == (bi >> 5)) cur[i] = NINF_F;
            }
        }
        if (lane < 8)
        {
            float inv = 1.0f / fmaxf(wSum, 6.103515625e-5f);
            topIdx[t * 8 + lane] = myIdx;
            topW[t * 8 + lane] = myW * inv;
            sTop[t * 8 + lane] = myIdx;
        }
    }
    if (M < 2 || uniqExp == nullptr) return;
    __syncthreads();
    const int nSlots = M * 8;
    if (tid < nSlots)
    {
        int e = sTop[tid];
        int first = 1;
        for (int j = 0; j < tid; j++)
            if (sTop[j] == e) { first = 0; break; }
        sIsFirst[tid] = first;
    }
    __syncthreads();
    if (tid == 0)
    {
        int u = 0;
        for (int i = 0; i < nSlots; i++)
        {
            sUniqOrd[i] = u;
            u += sIsFirst[i];
        }
        *dNumUniq = u;
    }
    __syncthreads();
    if (tid < nSlots)
    {
        int nUniq = *dNumUniq;
        if (sIsFirst[tid])
        {
            int u = sUniqOrd[tid];
            int e = sTop[tid];
            uniqExp[u] = e;
            int cnt = 0;
            for (int j = tid; j < nSlots; j++)
                if (sTop[j] == e) uniqSlots[u * 6 + cnt++] = j;
            uniqCnt[u] = cnt;
        }
        if (tid >= nUniq)
        {
            uniqExp[tid] = -1;
            uniqCnt[tid] = 0;
        }
    }
}

#define Q4_MOE_PRE_ARGS const __half* __restrict__ routerW, const float* __restrict__ shGateInpW, long long shRowBytes, \
    const float* __restrict__ x, float* __restrict__ logits, float* __restrict__ shGateLogit, \
    uint2* __restrict__ xqSeq, float2* __restrict__ xmeta, int* __restrict__ topIdx, float* __restrict__ topW, \
    int* __restrict__ uniqExp, int* __restrict__ uniqCnt, int* __restrict__ uniqSlots, int* __restrict__ dNumUniq, \
    int* __restrict__ ticket, int cols
#define Q4_MOE_PRE_PASS routerW, shGateInpW, shRowBytes, x, logits, shGateLogit, xqSeq, xmeta, topIdx, topW, uniqExp, uniqCnt, uniqSlots, dNumUniq, ticket, cols
extern "C" __global__ void __launch_bounds__(256) q4_moe_pre_m1(Q4_MOE_PRE_ARGS) { q4_moe_pre_impl<1>(Q4_MOE_PRE_PASS); }
extern "C" __global__ void __launch_bounds__(256) q4_moe_pre_m2(Q4_MOE_PRE_ARGS) { q4_moe_pre_impl<2>(Q4_MOE_PRE_PASS); }
extern "C" __global__ void __launch_bounds__(256) q4_moe_pre_m3(Q4_MOE_PRE_ARGS) { q4_moe_pre_impl<3>(Q4_MOE_PRE_PASS); }
extern "C" __global__ void __launch_bounds__(256) q4_moe_pre_m4(Q4_MOE_PRE_ARGS) { q4_moe_pre_impl<4>(Q4_MOE_PRE_PASS); }
extern "C" __global__ void __launch_bounds__(256) q4_moe_pre_m5(Q4_MOE_PRE_ARGS) { q4_moe_pre_impl<5>(Q4_MOE_PRE_PASS); }
extern "C" __global__ void __launch_bounds__(256) q4_moe_pre_m6(Q4_MOE_PRE_ARGS) { q4_moe_pre_impl<6>(Q4_MOE_PRE_PASS); }

// Deduplicate topIdx[0 .. m*8-1] (m <= 6, nSlots <= 48) into unique experts for weight reuse!
// Grid = 1, Block = 64.
extern "C" __global__ void q4_moe_dedup_slots(
    const int* __restrict__ topIdx,
    int* __restrict__ uniqExp,
    int* __restrict__ uniqCnt,
    int* __restrict__ uniqSlots,
    int* __restrict__ dNumUniq,
    int nSlots)
{
    __shared__ int sE[48];
    __shared__ int sFirst[48];
    __shared__ int sOrd[48];
    int tid = threadIdx.x;
    if (tid < nSlots) sE[tid] = topIdx[tid];
    __syncthreads();
    if (tid < nSlots)
    {
        int e = sE[tid];
        int first = 1;
        for (int j = 0; j < tid; j++)
            if (sE[j] == e) { first = 0; break; }
        sFirst[tid] = first;
    }
    __syncthreads();
    if (tid == 0)
    {
        int u = 0;
        for (int i = 0; i < nSlots; i++)
        {
            sOrd[i] = u;
            u += sFirst[i];
        }
        *dNumUniq = u;
    }
    __syncthreads();
    if (tid < nSlots)
    {
        int nUniq = *dNumUniq;
        if (sFirst[tid])
        {
            int u = sOrd[tid];
            int e = sE[tid];
            uniqExp[u] = e;
            int cnt = 0;
            for (int j = tid; j < nSlots; j++)
                if (sE[j] == e) uniqSlots[u * 6 + cnt++] = j;
            uniqCnt[u] = cnt;
        }
        if (tid >= nUniq)
        {
            uniqExp[tid] = -1;
            uniqCnt[tid] = 0;
        }
    }
}

// Decode MoE Gate + Up + SwiGLU (m=1 fast path: zero inner shuffles, single xq load shared by Gate & Up):
// Grid = ((rows + 7) / 8, m * 8), Block = 256 (8 warps = 8 rows).
// type: 23 = IQ4_XS, 13 = Q5_K
extern "C" __global__ void q4_moe_gate_up_dp4a(
    const uint8_t* __restrict__ gateW,
    const uint8_t* __restrict__ upW,
    const uint2* __restrict__ xqSeq,
    const float2* __restrict__ xmeta,
    const int* __restrict__ topIdx,
    float* __restrict__ moeHidden,
    int rows, int cols, long long rowBytes, long long expBytes, int qtype)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= rows) return;
    const int iq4_lut = (int)c_iq4nl[lane & 15];

    const int slot = blockIdx.y; // t * 8 + k
    const int t = slot >> 3;
    const int e = topIdx[slot];

    const uint8_t* gr = gateW + (long long)e * expBytes + (long long)row * rowBytes;
    const uint8_t* ur = upW + (long long)e * expBytes + (long long)row * rowBytes;
    const int nsb = cols >> 8;
    const int nB = cols >> 5;
    const int xStride = nB * 4;
    const int b = (lane >> 2);
    const uint2* xqBase = xqSeq + t * xStride;
    const float2* xmBase = xmeta + t * nB;

    float accG = 0.0f, accU = 0.0f;
    if (qtype == 23)
    {
        for (int sb = 0; sb < nsb; sb++)
        {
            unsigned int wG0, wG1, wU0, wU1;
            float dlG, dlU;
            unpack_iq4_xs_lane(gr + (long long)sb * 136, iq4_lut, lane, wG0, wG1, dlG);
            unpack_iq4_xs_lane(ur + (long long)sb * 136, iq4_lut, lane, wU0, wU1, dlU);
            uint2 xq = __ldg(xqBase + sb * 32 + lane);
            float dx = __ldg(xmBase + sb * 8 + b).x;
            int sG = __dp4a((int)wG0, (int)xq.x, 0);
            sG = __dp4a((int)wG1, (int)xq.y, sG);
            int sU = __dp4a((int)wU0, (int)xq.x, 0);
            sU = __dp4a((int)wU1, (int)xq.y, sU);
            accG += dlG * dx * (float)sG;
            accU += dlU * dx * (float)sU;
        }
    }
    else
    {
        for (int sb = 0; sb < nsb; sb++)
        {
            unsigned int vG0, vG1, vU0, vU1;
            float dsG, dmG, dsU, dmU;
            unpack_q5_k_lane(gr + (long long)sb * 176, lane, vG0, vG1, dsG, dmG);
            unpack_q5_k_lane(ur + (long long)sb * 176, lane, vU0, vU1, dsU, dmU);
            uint2 xq = __ldg(xqBase + sb * 32 + lane);
            float2 xm = __ldg(xmBase + sb * 8 + b);
            int sG = __dp4a((int)vG0, (int)xq.x, 0);
            sG = __dp4a((int)vG1, (int)xq.y, sG);
            int sU = __dp4a((int)vU0, (int)xq.x, 0);
            sU = __dp4a((int)vU1, (int)xq.y, sU);
            accG += dsG * xm.x * (float)sG - ((lane & 3) == 0 ? dmG * xm.y : 0.0f);
            accU += dsU * xm.x * (float)sU - ((lane & 3) == 0 ? dmU * xm.y : 0.0f);
        }
    }
    accG = warp_sum(accG);
    accU = warp_sum(accU);
    if (lane == 0)
        moeHidden[(long long)slot * rows + row] = siluF(accG) * accU;
}

// IQ4_XS gate/up with compile-time super-block count: all weight loads of a row issued up front (max MLP).
// Grid = ((rows + 7) / 8, m * 8), Block = 256. Same arithmetic order as q4_moe_gate_up_dp4a.
template<int NSB>
__device__ __forceinline__ void q4_moe_gate_up_iq4_impl(
    const uint8_t* __restrict__ gateW, const uint8_t* __restrict__ upW,
    const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta,
    const int* __restrict__ topIdx, float* __restrict__ moeHidden,
    int rows, long long rowBytes, long long expBytes)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= rows) return;
    const int iq4_lut = (int)c_iq4nl[lane & 15];
    const int slot = blockIdx.y;
    const int t = slot >> 3;
    const int e = __ldg(topIdx + slot);
    const uint8_t* gr = gateW + (long long)e * expBytes + (long long)row * rowBytes;
    const uint8_t* ur = upW + (long long)e * expBytes + (long long)row * rowBytes;
    const int ib = lane >> 2, part = lane & 3;
    const int qoff = 8 + ib * 16 + ((part & 1) << 3);
    const int sh = (part >> 1) * 4;

    uint2 hG[NSB], hU[NSB], qG[NSB], qU[NSB];
    #pragma unroll
    for (int sb = 0; sb < NSB; sb++)
    {
        hG[sb] = __ldg(reinterpret_cast<const uint2*>(gr + sb * 136));
        qG[sb] = __ldg(reinterpret_cast<const uint2*>(gr + sb * 136 + qoff));
        hU[sb] = __ldg(reinterpret_cast<const uint2*>(ur + sb * 136));
        qU[sb] = __ldg(reinterpret_cast<const uint2*>(ur + sb * 136 + qoff));
    }
    const uint2* xqBase = xqSeq + t * (NSB * 32);
    const float2* xmBase = xmeta + t * (NSB * 8);

    float accG = 0.0f, accU = 0.0f;
    #pragma unroll
    for (int sb = 0; sb < NSB; sb++)
    {
        uint2 xq = __ldg(xqBase + sb * 32 + lane);
        float dx = __ldg(xmBase + sb * 8 + ib).x;
        float dlG, dlU;
        {
            float d = h2f(__ushort_as_half((uint16_t)(hG[sb].x & 0xFFFFu)));
            uint16_t sc = (uint16_t)(hG[sb].x >> 16);
            int ls = ((hG[sb].y >> (4 * ib)) & 0x0F) | (((sc >> (2 * ib)) & 3) << 4);
            dlG = d * (float)(ls - 32);
        }
        {
            float d = h2f(__ushort_as_half((uint16_t)(hU[sb].x & 0xFFFFu)));
            uint16_t sc = (uint16_t)(hU[sb].x >> 16);
            int ls = ((hU[sb].y >> (4 * ib)) & 0x0F) | (((sc >> (2 * ib)) & 3) << 4);
            dlU = d * (float)(ls - 32);
        }
        unsigned int n0 = (qG[sb].x >> sh) & 0x0F0F0F0Fu, n1 = (qG[sb].y >> sh) & 0x0F0F0F0Fu;
        unsigned int m0 = (qU[sb].x >> sh) & 0x0F0F0F0Fu, m1 = (qU[sb].y >> sh) & 0x0F0F0F0Fu;
#define Q4_LUT4(n) (((unsigned int)(uint8_t)__shfl_sync(0xffffffffu, iq4_lut, (int)((n) & 0xFu), 16)) \
                  | ((unsigned int)(uint8_t)__shfl_sync(0xffffffffu, iq4_lut, (int)(((n) >> 8) & 0xFu), 16) << 8) \
                  | ((unsigned int)(uint8_t)__shfl_sync(0xffffffffu, iq4_lut, (int)(((n) >> 16) & 0xFu), 16) << 16) \
                  | ((unsigned int)(uint8_t)__shfl_sync(0xffffffffu, iq4_lut, (int)(((n) >> 24) & 0xFu), 16) << 24))
        unsigned int wG0 = Q4_LUT4(n0), wG1 = Q4_LUT4(n1), wU0 = Q4_LUT4(m0), wU1 = Q4_LUT4(m1);
#undef Q4_LUT4
        int sG = __dp4a((int)wG0, (int)xq.x, 0);
        sG = __dp4a((int)wG1, (int)xq.y, sG);
        int sU = __dp4a((int)wU0, (int)xq.x, 0);
        sU = __dp4a((int)wU1, (int)xq.y, sU);
        accG += dlG * dx * (float)sG;
        accU += dlU * dx * (float)sU;
    }
    accG = warp_sum(accG);
    accU = warp_sum(accU);
    if (lane == 0)
        moeHidden[(long long)slot * rows + row] = siluF(accG) * accU;
}

extern "C" __global__ void __launch_bounds__(256) q4_moe_gate_up_iq4_c2048(
    const uint8_t* __restrict__ gateW, const uint8_t* __restrict__ upW,
    const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta,
    const int* __restrict__ topIdx, float* __restrict__ moeHidden,
    int rows, long long rowBytes, long long expBytes)
{
    q4_moe_gate_up_iq4_impl<8>(gateW, upW, xqSeq, xmeta, topIdx, moeHidden, rows, rowBytes, expBytes);
}

// Decode (m=1) MoE Down for Q4_K with cols == 256 (1 super-block per expert row): all 8 experts' loads issued up front.
// Grid = ((rows + 7) / 8, m), Block = 256. Same arithmetic order as q4_moe_down_dp4a_add_sh.
extern "C" __global__ void __launch_bounds__(256) q4_moe_down_q4k_c256_add_sh(
    const uint8_t* __restrict__ downW,
    const uint2* __restrict__ hqSeq,
    const float2* __restrict__ hmeta,
    const int* __restrict__ topIdx,
    const float* __restrict__ topW,
    const float* __restrict__ shOut,
    const float* __restrict__ shGateLogit,
    float* __restrict__ projOut,
    int rows, long long rowBytes, long long expBytes)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= rows) return;
    const int t = blockIdx.y;
    const int sub = lane >> 2;
    const int posB = (lane & 3) * 8;
    const int sh = (sub & 1) * 4;

    int e[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) e[k] = __ldg(topIdx + t * 8 + k);
    uint4 hdr[8];
    uint2 q[8];
    #pragma unroll
    for (int k = 0; k < 8; k++)
    {
        const uint8_t* wr = downW + (long long)e[k] * expBytes + (long long)row * rowBytes;
        hdr[k] = __ldg(reinterpret_cast<const uint4*>(wr));
        q[k] = __ldg(reinterpret_cast<const uint2*>(wr + 16 + (sub >> 1) * 32 + posB));
    }

    float total = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; k++)
    {
        int slot = t * 8 + k;
        float wt = __ldg(topW + slot);
        float ds, dm;
        unpack_k4_hdr(hdr[k], sub, ds, dm);
        unsigned int v0 = (q[k].x >> sh) & 0x0F0F0F0Fu;
        unsigned int v1 = (q[k].y >> sh) & 0x0F0F0F0Fu;
        uint2 hq = __ldg(hqSeq + slot * 32 + lane);
        float2 hm = __ldg(hmeta + slot * 8 + sub);
        int si = __dp4a((int)v0, (int)hq.x, 0);
        si = __dp4a((int)v1, (int)hq.y, si);
        float acc = 0.0f;
        acc += ds * hm.x * (float)si - ((lane & 3) == 0 ? dm * hm.y : 0.0f);
        total += wt * acc;
    }
    total = warp_sum(total);
    if (lane == 0)
    {
        float shG = sigmoidF(shGateLogit[t]);
        projOut[(long long)t * rows + row] = total + shG * shOut[(long long)t * rows + row];
    }
}

template<int CNT>
__device__ __forceinline__ void q4_moe_gate_up_dedup_cnt(
    const uint8_t* __restrict__ gr,
    const uint8_t* __restrict__ ur,
    int iq4_lut,
    const uint2* __restrict__ xqSeq,
    const float2* __restrict__ xmeta,
    const int* __restrict__ uniqSlots,
    float* __restrict__ moeHidden,
    int u, int row, int rows, int cols, int qtype, int lane)
{
    int slots[CNT], toks[CNT];
    #pragma unroll
    for (int j = 0; j < CNT; j++)
    {
        int sl = uniqSlots[u * 6 + j];
        slots[j] = sl;
        toks[j] = sl >> 3;
    }

    const int nsb = cols >> 8;
    const int nB = cols >> 5;
    const int xStride = nB * 4;
    const int b = (lane >> 2);

    float accG[CNT];
    float accU[CNT];
    #pragma unroll
    for (int j = 0; j < CNT; j++) { accG[j] = 0.f; accU[j] = 0.f; }

    if (qtype == 23)
    {
        for (int sb = 0; sb < nsb; sb++)
        {
            unsigned int wG0, wG1, wU0, wU1;
            float dlG, dlU;
            unpack_iq4_xs_lane(gr + (long long)sb * 136, iq4_lut, lane, wG0, wG1, dlG);
            unpack_iq4_xs_lane(ur + (long long)sb * 136, iq4_lut, lane, wU0, wU1, dlU);
            #pragma unroll
            for (int j = 0; j < CNT; j++)
            {
                int t = toks[j];
                uint2 xq = __ldg(xqSeq + t * xStride + sb * 32 + lane);
                float dx = __ldg(xmeta + t * nB + sb * 8 + b).x;
                int sG = __dp4a((int)wG0, (int)xq.x, 0);
                sG = __dp4a((int)wG1, (int)xq.y, sG);
                int sU = __dp4a((int)wU0, (int)xq.x, 0);
                sU = __dp4a((int)wU1, (int)xq.y, sU);
                accG[j] += dlG * dx * (float)sG;
                accU[j] += dlU * dx * (float)sU;
            }
        }
    }
    else
    {
        for (int sb = 0; sb < nsb; sb++)
        {
            unsigned int vG0, vG1, vU0, vU1;
            float dsG, dmG, dsU, dmU;
            unpack_q5_k_lane(gr + (long long)sb * 176, lane, vG0, vG1, dsG, dmG);
            unpack_q5_k_lane(ur + (long long)sb * 176, lane, vU0, vU1, dsU, dmU);
            #pragma unroll
            for (int j = 0; j < CNT; j++)
            {
                int t = toks[j];
                uint2 xq = __ldg(xqSeq + t * xStride + sb * 32 + lane);
                float2 xm = __ldg(xmeta + t * nB + sb * 8 + b);
                int sG = __dp4a((int)vG0, (int)xq.x, 0);
                sG = __dp4a((int)vG1, (int)xq.y, sG);
                int sU = __dp4a((int)vU0, (int)xq.x, 0);
                sU = __dp4a((int)vU1, (int)xq.y, sU);
                accG[j] += dsG * xm.x * (float)sG - ((lane & 3) == 0 ? dmG * xm.y : 0.0f);
                accU[j] += dsU * xm.x * (float)sU - ((lane & 3) == 0 ? dmU * xm.y : 0.0f);
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < CNT; j++)
    {
        float g = warp_sum(accG[j]);
        float uVal = warp_sum(accU[j]);
        if (lane == 0)
            moeHidden[(long long)slots[j] * rows + row] = siluF(g) * uVal;
    }
}

// Verify (m=2..4) Expert-Deduplicated MoE Gate + Up + SwiGLU (template<CNT> + __shfl_sync LUT -> ZERO spills, ZERO bank conflicts!):
// Grid = ((rows + 7) / 8, m * 8), Block = 256. Loads & unpacks each unique expert ONCE across 1..4 matching tokens!
extern "C" __global__ void q4_moe_gate_up_dedup(
    const uint8_t* __restrict__ gateW,
    const uint8_t* __restrict__ upW,
    const uint2* __restrict__ xqSeq,
    const float2* __restrict__ xmeta,
    const int* __restrict__ uniqExp,
    const int* __restrict__ uniqCnt,
    const int* __restrict__ uniqSlots,
    float* __restrict__ moeHidden,
    int rows, int cols, long long rowBytes, long long expBytes, int qtype)
{
    const int u = blockIdx.y;
    const int e = uniqExp[u];
    if (e < 0) return;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= rows) return;
    const int iq4_lut = (int)c_iq4nl[lane & 15];

    const uint8_t* gr = gateW + (long long)e * expBytes + (long long)row * rowBytes;
    const uint8_t* ur = upW + (long long)e * expBytes + (long long)row * rowBytes;
    const int cnt = uniqCnt[u];
    if (cnt == 1) q4_moe_gate_up_dedup_cnt<1>(gr, ur, iq4_lut, xqSeq, xmeta, uniqSlots, moeHidden, u, row, rows, cols, qtype, lane);
    else if (cnt == 2) q4_moe_gate_up_dedup_cnt<2>(gr, ur, iq4_lut, xqSeq, xmeta, uniqSlots, moeHidden, u, row, rows, cols, qtype, lane);
    else if (cnt == 3) q4_moe_gate_up_dedup_cnt<3>(gr, ur, iq4_lut, xqSeq, xmeta, uniqSlots, moeHidden, u, row, rows, cols, qtype, lane);
    else if (cnt == 4) q4_moe_gate_up_dedup_cnt<4>(gr, ur, iq4_lut, xqSeq, xmeta, uniqSlots, moeHidden, u, row, rows, cols, qtype, lane);
    else if (cnt == 5) q4_moe_gate_up_dedup_cnt<5>(gr, ur, iq4_lut, xqSeq, xmeta, uniqSlots, moeHidden, u, row, rows, cols, qtype, lane);
    else q4_moe_gate_up_dedup_cnt<6>(gr, ur, iq4_lut, xqSeq, xmeta, uniqSlots, moeHidden, u, row, rows, cols, qtype, lane);
}

// IQ4_XS dedup gate/up with compile-time NSB: all weight loads of a row issued up front, then reused by CNT tokens.
template<int NSB, int CNT>
__device__ __forceinline__ void q4_moe_gate_up_dedup_iq4_cnt(
    const uint8_t* __restrict__ gr, const uint8_t* __restrict__ ur, int iq4_lut,
    const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta,
    const int* __restrict__ uniqSlots, float* __restrict__ moeHidden,
    int u, int row, int rows, int lane)
{
    const int ib = lane >> 2, part = lane & 3;
    const int qoff = 8 + ib * 16 + ((part & 1) << 3);
    const int sh = (part >> 1) * 4;
    uint2 hG[NSB], hU[NSB], qG[NSB], qU[NSB];
    #pragma unroll
    for (int sb = 0; sb < NSB; sb++)
    {
        hG[sb] = __ldg(reinterpret_cast<const uint2*>(gr + sb * 136));
        qG[sb] = __ldg(reinterpret_cast<const uint2*>(gr + sb * 136 + qoff));
        hU[sb] = __ldg(reinterpret_cast<const uint2*>(ur + sb * 136));
        qU[sb] = __ldg(reinterpret_cast<const uint2*>(ur + sb * 136 + qoff));
    }
    int slots[CNT], toks[CNT];
    #pragma unroll
    for (int j = 0; j < CNT; j++)
    {
        int sl = uniqSlots[u * 6 + j];
        slots[j] = sl;
        toks[j] = sl >> 3;
    }
    float accG[CNT], accU[CNT];
    #pragma unroll
    for (int j = 0; j < CNT; j++) { accG[j] = 0.f; accU[j] = 0.f; }

    #pragma unroll
    for (int sb = 0; sb < NSB; sb++)
    {
        float dlG, dlU;
        {
            float d = h2f(__ushort_as_half((uint16_t)(hG[sb].x & 0xFFFFu)));
            uint16_t sc = (uint16_t)(hG[sb].x >> 16);
            int ls = ((hG[sb].y >> (4 * ib)) & 0x0F) | (((sc >> (2 * ib)) & 3) << 4);
            dlG = d * (float)(ls - 32);
        }
        {
            float d = h2f(__ushort_as_half((uint16_t)(hU[sb].x & 0xFFFFu)));
            uint16_t sc = (uint16_t)(hU[sb].x >> 16);
            int ls = ((hU[sb].y >> (4 * ib)) & 0x0F) | (((sc >> (2 * ib)) & 3) << 4);
            dlU = d * (float)(ls - 32);
        }
        unsigned int n0 = (qG[sb].x >> sh) & 0x0F0F0F0Fu, n1 = (qG[sb].y >> sh) & 0x0F0F0F0Fu;
        unsigned int m0 = (qU[sb].x >> sh) & 0x0F0F0F0Fu, m1 = (qU[sb].y >> sh) & 0x0F0F0F0Fu;
#define Q4_LUT4(n) (((unsigned int)(uint8_t)__shfl_sync(0xffffffffu, iq4_lut, (int)((n) & 0xFu), 16)) \
                  | ((unsigned int)(uint8_t)__shfl_sync(0xffffffffu, iq4_lut, (int)(((n) >> 8) & 0xFu), 16) << 8) \
                  | ((unsigned int)(uint8_t)__shfl_sync(0xffffffffu, iq4_lut, (int)(((n) >> 16) & 0xFu), 16) << 16) \
                  | ((unsigned int)(uint8_t)__shfl_sync(0xffffffffu, iq4_lut, (int)(((n) >> 24) & 0xFu), 16) << 24))
        unsigned int wG0 = Q4_LUT4(n0), wG1 = Q4_LUT4(n1), wU0 = Q4_LUT4(m0), wU1 = Q4_LUT4(m1);
#undef Q4_LUT4
        #pragma unroll
        for (int j = 0; j < CNT; j++)
        {
            int t = toks[j];
            uint2 xq = __ldg(xqSeq + t * (NSB * 32) + sb * 32 + lane);
            float dx = __ldg(xmeta + t * (NSB * 8) + sb * 8 + ib).x;
            int sG = __dp4a((int)wG0, (int)xq.x, 0);
            sG = __dp4a((int)wG1, (int)xq.y, sG);
            int sU = __dp4a((int)wU0, (int)xq.x, 0);
            sU = __dp4a((int)wU1, (int)xq.y, sU);
            accG[j] += dlG * dx * (float)sG;
            accU[j] += dlU * dx * (float)sU;
        }
    }
    #pragma unroll
    for (int j = 0; j < CNT; j++)
    {
        float g = warp_sum(accG[j]);
        float uVal = warp_sum(accU[j]);
        if (lane == 0)
            moeHidden[(long long)slots[j] * rows + row] = siluF(g) * uVal;
    }
}

extern "C" __global__ void __launch_bounds__(256) q4_moe_gate_up_dedup_iq4_c2048(
    const uint8_t* __restrict__ gateW, const uint8_t* __restrict__ upW,
    const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta,
    const int* __restrict__ uniqExp, const int* __restrict__ uniqCnt, const int* __restrict__ uniqSlots,
    float* __restrict__ moeHidden, int rows, long long rowBytes, long long expBytes)
{
    const int u = blockIdx.y;
    const int e = uniqExp[u];
    if (e < 0) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= rows) return;
    const int iq4_lut = (int)c_iq4nl[lane & 15];
    const uint8_t* gr = gateW + (long long)e * expBytes + (long long)row * rowBytes;
    const uint8_t* ur = upW + (long long)e * expBytes + (long long)row * rowBytes;
    const int cnt = uniqCnt[u];
    if (cnt == 1) q4_moe_gate_up_dedup_iq4_cnt<8, 1>(gr, ur, iq4_lut, xqSeq, xmeta, uniqSlots, moeHidden, u, row, rows, lane);
    else if (cnt == 2) q4_moe_gate_up_dedup_iq4_cnt<8, 2>(gr, ur, iq4_lut, xqSeq, xmeta, uniqSlots, moeHidden, u, row, rows, lane);
    else if (cnt == 3) q4_moe_gate_up_dedup_iq4_cnt<8, 3>(gr, ur, iq4_lut, xqSeq, xmeta, uniqSlots, moeHidden, u, row, rows, lane);
    else if (cnt == 4) q4_moe_gate_up_dedup_iq4_cnt<8, 4>(gr, ur, iq4_lut, xqSeq, xmeta, uniqSlots, moeHidden, u, row, rows, lane);
    else if (cnt == 5) q4_moe_gate_up_dedup_iq4_cnt<8, 5>(gr, ur, iq4_lut, xqSeq, xmeta, uniqSlots, moeHidden, u, row, rows, lane);
    else q4_moe_gate_up_dedup_iq4_cnt<8, 6>(gr, ur, iq4_lut, xqSeq, xmeta, uniqSlots, moeHidden, u, row, rows, lane);
}

// Decode (m=1) MoE Down + weighted sum across k=0..7 + add shared expert gated output (zero inner shuffles):
// Grid = ((rows + 7) / 8, m), Block = 256.
// type: 12 = Q4_K, 13 = Q5_K
extern "C" __global__ void q4_moe_down_dp4a_add_sh(
    const uint8_t* __restrict__ downW,
    const uint2* __restrict__ hqSeq,
    const float2* __restrict__ hmeta,
    const int* __restrict__ topIdx,
    const float* __restrict__ topW,
    const float* __restrict__ shOut,
    const float* __restrict__ shGateLogit,
    float* __restrict__ projOut,
    int rows, int cols, long long rowBytes, long long expBytes, int qtype)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= rows) return;
    const int t = blockIdx.y;
    const int nsb = cols >> 8;
    const int nB = cols >> 5;
    const int xStride = nB * 4;
    const int b = (lane >> 2);

    float total = 0.0f;
    for (int k = 0; k < 8; k++)
    {
        int slot = t * 8 + k;
        int e = topIdx[slot];
        float wt = topW[slot];
        const uint8_t* wr = downW + (long long)e * expBytes + (long long)row * rowBytes;
        const uint2* hqBase = hqSeq + slot * xStride;
        const float2* hmBase = hmeta + slot * nB;

        float acc = 0.0f;
        for (int sb = 0; sb < nsb; sb++)
        {
            unsigned int v0, v1;
            float ds, dm;
            if (qtype == 12) unpack_q4_k_lane(wr + (long long)sb * 144, lane, v0, v1, ds, dm);
            else unpack_q5_k_lane(wr + (long long)sb * 176, lane, v0, v1, ds, dm);
            uint2 hq = __ldg(hqBase + sb * 32 + lane);
            float2 hm = __ldg(hmBase + sb * 8 + b);
            int si = __dp4a((int)v0, (int)hq.x, 0);
            si = __dp4a((int)v1, (int)hq.y, si);
            acc += ds * hm.x * (float)si - ((lane & 3) == 0 ? dm * hm.y : 0.0f);
        }
        total += wt * acc;
    }
    total = warp_sum(total);
    if (lane == 0)
    {
        float shG = sigmoidF(shGateLogit[t]);
        projOut[(long long)t * rows + row] = total + shG * shOut[(long long)t * rows + row];
    }
}

// Verify (m=2..4) Expert-Deduplicated MoE Down + add shared expert gated output!
// Grid = ((rows + 7) / 8, 1), Block = 256 (8 warps = 8 rows, each warp handles all M tokens with ZERO atomics!).
template<int M>
__device__ __forceinline__ void q4_moe_down_dedup_add_sh_impl(
    const uint8_t* __restrict__ downW,
    const uint2* __restrict__ hqSeq,
    const float2* __restrict__ hmeta,
    const int* __restrict__ uniqExp,
    const int* __restrict__ uniqCnt,
    const int* __restrict__ uniqSlots,
    const int* __restrict__ dNumUniq,
    const float* __restrict__ topW,
    const float* __restrict__ shOut,
    const float* __restrict__ shGateLogit,
    float* __restrict__ projOut,
    int rows, int cols, long long rowBytes, long long expBytes, int qtype)
{
    __shared__ int sUniqExp[48], sUniqCnt[48], sUniqSlots[288], sNUniq;
    __shared__ float sTopW[48], sShG[6];
    int tid = threadIdx.x;
    if (tid == 0) sNUniq = *dNumUniq;
    if (tid < M * 8)
    {
        sUniqExp[tid] = uniqExp[tid];
        sUniqCnt[tid] = uniqCnt[tid];
        sTopW[tid] = topW[tid];
    }
    for (int i = tid; i < M * 48; i += 256) sUniqSlots[i] = uniqSlots[i];
    if (tid < M) sShG[tid] = sigmoidF(shGateLogit[tid]);
    __syncthreads();

    const int warp = tid >> 5, lane = tid & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= rows) return;

    const int nUniq = sNUniq;
    const int nsb = cols >> 8;
    const int nB = cols >> 5;
    const int xStride = nB * 4;
    const int b = (lane >> 2);

    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f, tot4 = 0.0f, tot5 = 0.0f;
    for (int u = 0; u < nUniq; u++)
    {
        int e = sUniqExp[u];
        int cnt = sUniqCnt[u];
        const uint8_t* wr = downW + (long long)e * expBytes + (long long)row * rowBytes;

        for (int sb = 0; sb < nsb; sb++)
        {
            unsigned int v0, v1;
            float ds, dm;
            if (qtype == 12) unpack_q4_k_lane(wr + (long long)sb * 144, lane, v0, v1, ds, dm);
            else unpack_q5_k_lane(wr + (long long)sb * 176, lane, v0, v1, ds, dm);

            for (int j = 0; j < cnt; j++)
            {
                int slot = sUniqSlots[u * 6 + j];
                int t = slot >> 3;
                float wt = sTopW[slot];
                uint2 hq = __ldg(hqSeq + slot * xStride + sb * 32 + lane);
                float2 hm = __ldg(hmeta + slot * nB + sb * 8 + b);
                int si = __dp4a((int)v0, (int)hq.x, 0);
                si = __dp4a((int)v1, (int)hq.y, si);
                float acc = wt * (ds * hm.x * (float)si - ((lane & 3) == 0 ? dm * hm.y : 0.0f));
                if (t == 0) tot0 += acc;
                else if (t == 1) tot1 += acc;
                else if (M > 2 && t == 2) tot2 += acc;
                else if (M > 3 && t == 3) tot3 += acc;
                else if (M > 4 && t == 4) tot4 += acc;
                else if (M > 5) tot5 += acc;
            }
        }
    }

    float r0 = warp_sum(tot0);
    if (lane == 0) projOut[row] = r0 + sShG[0] * shOut[row];
    float r1 = warp_sum(tot1);
    if (lane == 0) projOut[(long long)rows + row] = r1 + sShG[1] * shOut[(long long)rows + row];
    if (M > 2)
    {
        float r2 = warp_sum(tot2);
        if (lane == 0) projOut[2LL * rows + row] = r2 + sShG[2] * shOut[2LL * rows + row];
    }
    if (M > 3)
    {
        float r3 = warp_sum(tot3);
        if (lane == 0) projOut[3LL * rows + row] = r3 + sShG[3] * shOut[3LL * rows + row];
    }
    if (M > 4)
    {
        float r4 = warp_sum(tot4);
        if (lane == 0) projOut[4LL * rows + row] = r4 + sShG[4] * shOut[4LL * rows + row];
    }
    if (M > 5)
    {
        float r5 = warp_sum(tot5);
        if (lane == 0) projOut[5LL * rows + row] = r5 + sShG[5] * shOut[5LL * rows + row];
    }
}

// Q4_K, cols == 256 variant of the dedup down: expert loads issued in groups for memory-level parallelism.
#define Q4_DD_CHUNK 4
template<int M>
__device__ __forceinline__ void q4_moe_down_dedup_q4k_c256_impl(
    const uint8_t* __restrict__ downW,
    const uint2* __restrict__ hqSeq,
    const float2* __restrict__ hmeta,
    const int* __restrict__ uniqExp,
    const int* __restrict__ uniqCnt,
    const int* __restrict__ uniqSlots,
    const int* __restrict__ dNumUniq,
    const float* __restrict__ topW,
    const float* __restrict__ shOut,
    const float* __restrict__ shGateLogit,
    float* __restrict__ projOut,
    int rows, long long rowBytes, long long expBytes)
{
    __shared__ int sUniqExp[48], sUniqCnt[48], sUniqSlots[288], sNUniq;
    __shared__ float sTopW[48], sShG[6];
    int tid = threadIdx.x;
    if (tid == 0) sNUniq = *dNumUniq;
    if (tid < M * 8)
    {
        sUniqExp[tid] = uniqExp[tid];
        sUniqCnt[tid] = uniqCnt[tid];
        sTopW[tid] = topW[tid];
    }
    for (int i = tid; i < M * 48; i += 256) sUniqSlots[i] = uniqSlots[i];
    if (tid < M) sShG[tid] = sigmoidF(shGateLogit[tid]);
    __syncthreads();

    const int warp = tid >> 5, lane = tid & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= rows) return;

    const int nUniq = sNUniq;
    const int sub = lane >> 2;
    const int posB = (lane & 3) * 8;
    const int sh = (sub & 1) * 4;
    const int qoff = 16 + (sub >> 1) * 32 + posB;
    const uint8_t* wRow = downW + (long long)row * rowBytes;

    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f, tot4 = 0.0f, tot5 = 0.0f;
    for (int u0 = 0; u0 < nUniq; u0 += Q4_DD_CHUNK)
    {
        uint4 hdr[Q4_DD_CHUNK];
        uint2 q[Q4_DD_CHUNK];
        #pragma unroll
        for (int j = 0; j < Q4_DD_CHUNK; j++)
        {
            const uint8_t* wr = wRow + (long long)sUniqExp[min(u0 + j, nUniq - 1)] * expBytes;
            hdr[j] = __ldg(reinterpret_cast<const uint4*>(wr));
            q[j] = __ldg(reinterpret_cast<const uint2*>(wr + qoff));
        }
        #pragma unroll
        for (int j = 0; j < Q4_DD_CHUNK; j++)
        {
            const int u = u0 + j;
            if (u >= nUniq) break;
            float ds, dm;
            unpack_k4_hdr(hdr[j], sub, ds, dm);
            unsigned int v0 = (q[j].x >> sh) & 0x0F0F0F0Fu;
            unsigned int v1 = (q[j].y >> sh) & 0x0F0F0F0Fu;
            const int cnt = sUniqCnt[u];
            for (int c = 0; c < cnt; c++)
            {
                int slot = sUniqSlots[u * 6 + c];
                int t = slot >> 3;
                float wt = sTopW[slot];
                uint2 hq = __ldg(hqSeq + slot * 32 + lane);
                float2 hm = __ldg(hmeta + slot * 8 + sub);
                int si = __dp4a((int)v0, (int)hq.x, 0);
                si = __dp4a((int)v1, (int)hq.y, si);
                float acc = wt * (ds * hm.x * (float)si - ((lane & 3) == 0 ? dm * hm.y : 0.0f));
                if (t == 0) tot0 += acc;
                else if (t == 1) tot1 += acc;
                else if (M > 2 && t == 2) tot2 += acc;
                else if (M > 3 && t == 3) tot3 += acc;
                else if (M > 4 && t == 4) tot4 += acc;
                else if (M > 5) tot5 += acc;
            }
        }
    }

    float r0 = warp_sum(tot0);
    if (lane == 0) projOut[row] = r0 + sShG[0] * shOut[row];
    float r1 = warp_sum(tot1);
    if (lane == 0) projOut[(long long)rows + row] = r1 + sShG[1] * shOut[(long long)rows + row];
    if (M > 2)
    {
        float r2 = warp_sum(tot2);
        if (lane == 0) projOut[2LL * rows + row] = r2 + sShG[2] * shOut[2LL * rows + row];
    }
    if (M > 3)
    {
        float r3 = warp_sum(tot3);
        if (lane == 0) projOut[3LL * rows + row] = r3 + sShG[3] * shOut[3LL * rows + row];
    }
    if (M > 4)
    {
        float r4 = warp_sum(tot4);
        if (lane == 0) projOut[4LL * rows + row] = r4 + sShG[4] * shOut[4LL * rows + row];
    }
    if (M > 5)
    {
        float r5 = warp_sum(tot5);
        if (lane == 0) projOut[5LL * rows + row] = r5 + sShG[5] * shOut[5LL * rows + row];
    }
}

#define Q4_MOE_DDQ4K_ARGS const uint8_t* __restrict__ downW, const uint2* __restrict__ hqSeq, const float2* __restrict__ hmeta, \
    const int* __restrict__ uniqExp, const int* __restrict__ uniqCnt, const int* __restrict__ uniqSlots, const int* __restrict__ dNumUniq, \
    const float* __restrict__ topW, const float* __restrict__ shOut, const float* __restrict__ shGateLogit, float* __restrict__ projOut, \
    int rows, long long rowBytes, long long expBytes
#define Q4_MOE_DDQ4K_PASS downW, hqSeq, hmeta, uniqExp, uniqCnt, uniqSlots, dNumUniq, topW, shOut, shGateLogit, projOut, rows, rowBytes, expBytes
extern "C" __global__ void __launch_bounds__(256) q4_moe_down_dedup_q4k_c256_m2(Q4_MOE_DDQ4K_ARGS) { q4_moe_down_dedup_q4k_c256_impl<2>(Q4_MOE_DDQ4K_PASS); }
extern "C" __global__ void __launch_bounds__(256) q4_moe_down_dedup_q4k_c256_m3(Q4_MOE_DDQ4K_ARGS) { q4_moe_down_dedup_q4k_c256_impl<3>(Q4_MOE_DDQ4K_PASS); }
extern "C" __global__ void __launch_bounds__(256) q4_moe_down_dedup_q4k_c256_m4(Q4_MOE_DDQ4K_ARGS) { q4_moe_down_dedup_q4k_c256_impl<4>(Q4_MOE_DDQ4K_PASS); }
extern "C" __global__ void __launch_bounds__(256) q4_moe_down_dedup_q4k_c256_m5(Q4_MOE_DDQ4K_ARGS) { q4_moe_down_dedup_q4k_c256_impl<5>(Q4_MOE_DDQ4K_PASS); }
extern "C" __global__ void __launch_bounds__(256) q4_moe_down_dedup_q4k_c256_m6(Q4_MOE_DDQ4K_ARGS) { q4_moe_down_dedup_q4k_c256_impl<6>(Q4_MOE_DDQ4K_PASS); }

extern "C" __global__ void q4_moe_down_dedup_add_sh_m2(const uint8_t* __restrict__ downW, const uint2* __restrict__ hqSeq, const float2* __restrict__ hmeta, const int* __restrict__ uniqExp, const int* __restrict__ uniqCnt, const int* __restrict__ uniqSlots, const int* __restrict__ dNumUniq, const float* __restrict__ topW, const float* __restrict__ shOut, const float* __restrict__ shGateLogit, float* __restrict__ projOut, int rows, int cols, long long rowBytes, long long expBytes, int qtype) { q4_moe_down_dedup_add_sh_impl<2>(downW, hqSeq, hmeta, uniqExp, uniqCnt, uniqSlots, dNumUniq, topW, shOut, shGateLogit, projOut, rows, cols, rowBytes, expBytes, qtype); }
extern "C" __global__ void q4_moe_down_dedup_add_sh_m3(const uint8_t* __restrict__ downW, const uint2* __restrict__ hqSeq, const float2* __restrict__ hmeta, const int* __restrict__ uniqExp, const int* __restrict__ uniqCnt, const int* __restrict__ uniqSlots, const int* __restrict__ dNumUniq, const float* __restrict__ topW, const float* __restrict__ shOut, const float* __restrict__ shGateLogit, float* __restrict__ projOut, int rows, int cols, long long rowBytes, long long expBytes, int qtype) { q4_moe_down_dedup_add_sh_impl<3>(downW, hqSeq, hmeta, uniqExp, uniqCnt, uniqSlots, dNumUniq, topW, shOut, shGateLogit, projOut, rows, cols, rowBytes, expBytes, qtype); }
extern "C" __global__ void q4_moe_down_dedup_add_sh_m4(const uint8_t* __restrict__ downW, const uint2* __restrict__ hqSeq, const float2* __restrict__ hmeta, const int* __restrict__ uniqExp, const int* __restrict__ uniqCnt, const int* __restrict__ uniqSlots, const int* __restrict__ dNumUniq, const float* __restrict__ topW, const float* __restrict__ shOut, const float* __restrict__ shGateLogit, float* __restrict__ projOut, int rows, int cols, long long rowBytes, long long expBytes, int qtype) { q4_moe_down_dedup_add_sh_impl<4>(downW, hqSeq, hmeta, uniqExp, uniqCnt, uniqSlots, dNumUniq, topW, shOut, shGateLogit, projOut, rows, cols, rowBytes, expBytes, qtype); }
extern "C" __global__ void q4_moe_down_dedup_add_sh_m5(const uint8_t* __restrict__ downW, const uint2* __restrict__ hqSeq, const float2* __restrict__ hmeta, const int* __restrict__ uniqExp, const int* __restrict__ uniqCnt, const int* __restrict__ uniqSlots, const int* __restrict__ dNumUniq, const float* __restrict__ topW, const float* __restrict__ shOut, const float* __restrict__ shGateLogit, float* __restrict__ projOut, int rows, int cols, long long rowBytes, long long expBytes, int qtype) { q4_moe_down_dedup_add_sh_impl<5>(downW, hqSeq, hmeta, uniqExp, uniqCnt, uniqSlots, dNumUniq, topW, shOut, shGateLogit, projOut, rows, cols, rowBytes, expBytes, qtype); }
extern "C" __global__ void q4_moe_down_dedup_add_sh_m6(const uint8_t* __restrict__ downW, const uint2* __restrict__ hqSeq, const float2* __restrict__ hmeta, const int* __restrict__ uniqExp, const int* __restrict__ uniqCnt, const int* __restrict__ uniqSlots, const int* __restrict__ dNumUniq, const float* __restrict__ topW, const float* __restrict__ shOut, const float* __restrict__ shGateLogit, float* __restrict__ projOut, int rows, int cols, long long rowBytes, long long expBytes, int qtype) { q4_moe_down_dedup_add_sh_impl<6>(downW, hqSeq, hmeta, uniqExp, uniqCnt, uniqSlots, dNumUniq, topW, shOut, shGateLogit, projOut, rows, cols, rowBytes, expBytes, qtype); }

// ---- Shared expert helper: silu(gate[i]) * up[i] ----
extern "C" __global__ void q4_silu_mul(const float* __restrict__ gate, const float* __restrict__ up,
                                       float* __restrict__ out, long long n)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = siluF(gate[i]) * up[i];
}

// ---- Prefill Grouped MoE: sort/index token-expert assignments ----
// Single block of 256 threads!
extern "C" __global__ void q4_moe_group_sort(
    const int* __restrict__ topIdx,
    const float* __restrict__ topW,
    int* __restrict__ expOffsets,
    int* __restrict__ sortedTok,
    int* __restrict__ sortedSlot,
    float* __restrict__ sortedW,
    int* __restrict__ slotToP,
    int m, int nExp)
{
    __shared__ int cnt[256];
    __shared__ int off[257];
    __shared__ int cur[256];

    int tid = threadIdx.x;
    if (tid < 256) { cnt[tid] = 0; cur[tid] = 0; }
    __syncthreads();

    int total = m * 8;
    for (int i = tid; i < total; i += blockDim.x)
        atomicAdd(&cnt[topIdx[i]], 1);
    __syncthreads();

    if (tid == 0)
    {
        int sum = 0;
        for (int e = 0; e < nExp; e++) { off[e] = sum; sum += cnt[e]; }
        off[nExp] = sum;
    }
    __syncthreads();

    if (tid < nExp) expOffsets[tid] = off[tid];
    if (tid == 0) expOffsets[nExp] = off[nExp];

    for (int i = tid; i < total; i += blockDim.x)
    {
        int e = topIdx[i];
        int pos = off[e] + atomicAdd(&cur[e], 1);
        sortedTok[pos] = i >> 3;
        sortedSlot[pos] = i;
        sortedW[pos] = topW[i];
        if (slotToP) slotToP[i] = pos;
    }
}

// Grouped Prefill MoE Gate+Up+SwiGLU:
// Grid = (nExp, (rows + 7) / 8), Block = 256 (8 warps = 8 rows).
// Each warp loads 1 super-block of gate & up weights ONCE per 8-token tile? Even better:
// For rows=256, cols=2048 (8 sbs): thread loads 1 super-block at a time, loops over ALL tokens assigned to expert e!
// Writes directly to moeHidden[slot * rows + row].
extern "C" __global__ void q4_moe_grouped_gate_up(
    const uint8_t* __restrict__ gateW,
    const uint8_t* __restrict__ upW,
    const uint2* __restrict__ xqSeq,
    const float2* __restrict__ xmeta,
    const int* __restrict__ expOffsets,
    const int* __restrict__ sortedTok,
    const int* __restrict__ sortedSlot,
    float* __restrict__ moeHidden,
    int rows, int cols, long long rowBytes, long long expBytes, int qtype)
{
    __shared__ int8_t s_iq4[16];
    if (threadIdx.x < 16) s_iq4[threadIdx.x] = c_iq4nl[threadIdx.x];
    __syncthreads();

    const int e = blockIdx.x;
    const int p0 = expOffsets[e];
    const int p1 = expOffsets[e + 1];
    if (p0 >= p1) return;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.y * 8 + warp;
    if (row >= rows) return;

    const uint8_t* gr = gateW + (long long)e * expBytes + (long long)row * rowBytes;
    const uint8_t* ur = upW + (long long)e * expBytes + (long long)row * rowBytes;
    const int nsb = cols >> 8;
    const int nB = cols >> 5;
    const int xStride = nB * 4;
    const int b = lane >> 2;

    // Tile assigned tokens in batches of 16 so weights are loaded once per 16 tokens (or once total if <= 16!)
    for (int pb = p0; pb < p1; pb += 16)
    {
        int plen = min(16, p1 - pb);
        float accG[16], accU[16];
        #pragma unroll
        for (int i = 0; i < 16; i++) { accG[i] = 0.0f; accU[i] = 0.0f; }

        for (int sb = 0; sb < nsb; sb++)
        {
            if (qtype == 23)
            {
                const uint8_t* wg = gr + (long long)sb * 136;
                const uint8_t* wu = ur + (long long)sb * 136;
                int ib = lane >> 2, part = lane & 3;
                float dG = h2f(__ldg(reinterpret_cast<const __half*>(wg)));
                uint16_t shG = __ldg(reinterpret_cast<const uint16_t*>(wg + 2));
                int lsG = ((__ldg(wg + 4 + (ib >> 1)) >> (4 * (ib & 1))) & 0x0F) | (((shG >> (2 * ib)) & 3) << 4);
                float dlG = dG * (float)(lsG - 32);
                uint2 qG = __ldg(reinterpret_cast<const uint2*>(wg + 8 + ib * 16 + ((part & 1) << 3)));
                int sft = (part >> 1) * 4;
                unsigned int nG0 = (qG.x >> sft) & 0x0F0F0F0Fu, nG1 = (qG.y >> sft) & 0x0F0F0F0Fu;
                unsigned int wG0 = ((unsigned int)(uint8_t)s_iq4[nG0 & 0xF]) | ((unsigned int)(uint8_t)s_iq4[(nG0 >> 8) & 0xF] << 8)
                                 | ((unsigned int)(uint8_t)s_iq4[(nG0 >> 16) & 0xF] << 16) | ((unsigned int)(uint8_t)s_iq4[(nG0 >> 24) & 0xF] << 24);
                unsigned int wG1 = ((unsigned int)(uint8_t)s_iq4[nG1 & 0xF]) | ((unsigned int)(uint8_t)s_iq4[(nG1 >> 8) & 0xF] << 8)
                                 | ((unsigned int)(uint8_t)s_iq4[(nG1 >> 16) & 0xF] << 16) | ((unsigned int)(uint8_t)s_iq4[(nG1 >> 24) & 0xF] << 24);

                float dU = h2f(__ldg(reinterpret_cast<const __half*>(wu)));
                uint16_t shU = __ldg(reinterpret_cast<const uint16_t*>(wu + 2));
                int lsU = ((__ldg(wu + 4 + (ib >> 1)) >> (4 * (ib & 1))) & 0x0F) | (((shU >> (2 * ib)) & 3) << 4);
                float dlU = dU * (float)(lsU - 32);
                uint2 qU = __ldg(reinterpret_cast<const uint2*>(wu + 8 + ib * 16 + ((part & 1) << 3)));
                unsigned int nU0 = (qU.x >> sft) & 0x0F0F0F0Fu, nU1 = (qU.y >> sft) & 0x0F0F0F0Fu;
                unsigned int wU0 = ((unsigned int)(uint8_t)s_iq4[nU0 & 0xF]) | ((unsigned int)(uint8_t)s_iq4[(nU0 >> 8) & 0xF] << 8)
                                 | ((unsigned int)(uint8_t)s_iq4[(nU0 >> 16) & 0xF] << 16) | ((unsigned int)(uint8_t)s_iq4[(nU0 >> 24) & 0xF] << 24);
                unsigned int wU1 = ((unsigned int)(uint8_t)s_iq4[nU1 & 0xF]) | ((unsigned int)(uint8_t)s_iq4[(nU1 >> 8) & 0xF] << 8)
                                 | ((unsigned int)(uint8_t)s_iq4[(nU1 >> 16) & 0xF] << 16) | ((unsigned int)(uint8_t)s_iq4[(nU1 >> 24) & 0xF] << 24);

                for (int i = 0; i < plen; i++)
                {
                    int tok = sortedTok[pb + i];
                    uint2 xq = __ldg(xqSeq + tok * xStride + sb * 32 + lane);
                    int sG = __dp4a((int)wG0, (int)xq.x, 0); sG = __dp4a((int)wG1, (int)xq.y, sG);
                    int sU = __dp4a((int)wU0, (int)xq.x, 0); sU = __dp4a((int)wU1, (int)xq.y, sU);
                    sG += __shfl_xor_sync(0xffffffffu, sG, 1); sG += __shfl_xor_sync(0xffffffffu, sG, 2);
                    sU += __shfl_xor_sync(0xffffffffu, sU, 1); sU += __shfl_xor_sync(0xffffffffu, sU, 2);
                    if ((lane & 3) == 0)
                    {
                        float dx = __ldg(xmeta + tok * nB + sb * 8 + b).x;
                        accG[i] += dlG * dx * (float)sG;
                        accU[i] += dlU * dx * (float)sU;
                    }
                }
            }
            else
            {
                const uint8_t* wg = gr + (long long)sb * 176;
                const uint8_t* wu = ur + (long long)sb * 176;
                int sub = lane >> 2, posB = (lane & 3) * 8, sh = (sub & 1) * 4;
                float dsG = h2f(__ldg(reinterpret_cast<const __half*>(wg))) * (float)get_scale_min_k4(wg + 4, sub);
                float dmG = h2f(__ldg(reinterpret_cast<const __half*>(wg + 2))) * (float)get_min_k4(wg + 4, sub);
                uint2 qG = __ldg(reinterpret_cast<const uint2*>(wg + 48 + (sub >> 1) * 32 + posB));
                uint2 hG = __ldg(reinterpret_cast<const uint2*>(wg + 16 + posB));
                unsigned int vG0 = ((qG.x >> sh) & 0x0F0F0F0Fu) | (((hG.x >> sub) & 0x01010101u) << 4);
                unsigned int vG1 = ((qG.y >> sh) & 0x0F0F0F0Fu) | (((hG.y >> sub) & 0x01010101u) << 4);

                float dsU = h2f(__ldg(reinterpret_cast<const __half*>(wu))) * (float)get_scale_min_k4(wu + 4, sub);
                float dmU = h2f(__ldg(reinterpret_cast<const __half*>(wu + 2))) * (float)get_min_k4(wu + 4, sub);
                uint2 qU = __ldg(reinterpret_cast<const uint2*>(wu + 48 + (sub >> 1) * 32 + posB));
                uint2 hU = __ldg(reinterpret_cast<const uint2*>(wu + 16 + posB));
                unsigned int vU0 = ((qU.x >> sh) & 0x0F0F0F0Fu) | (((hU.x >> sub) & 0x01010101u) << 4);
                unsigned int vU1 = ((qU.y >> sh) & 0x0F0F0F0Fu) | (((hU.y >> sub) & 0x01010101u) << 4);

                for (int i = 0; i < plen; i++)
                {
                    int tok = sortedTok[pb + i];
                    uint2 xq = __ldg(xqSeq + tok * xStride + sb * 32 + lane);
                    int sG = __dp4a((int)vG0, (int)xq.x, 0); sG = __dp4a((int)vG1, (int)xq.y, sG);
                    int sU = __dp4a((int)vU0, (int)xq.x, 0); sU = __dp4a((int)vU1, (int)xq.y, sU);
                    sG += __shfl_xor_sync(0xffffffffu, sG, 1); sG += __shfl_xor_sync(0xffffffffu, sG, 2);
                    sU += __shfl_xor_sync(0xffffffffu, sU, 1); sU += __shfl_xor_sync(0xffffffffu, sU, 2);
                    if ((lane & 3) == 0)
                    {
                        float2 xm = __ldg(xmeta + tok * nB + sb * 8 + b);
                        accG[i] += fmaf(dsG * xm.x, (float)sG, -dmG * xm.y);
                        accU[i] += fmaf(dsU * xm.x, (float)sU, -dmU * xm.y);
                    }
                }
            }
        }
        for (int i = 0; i < plen; i++)
        {
            float sG = warp_sum(accG[i]);
            float sU = warp_sum(accU[i]);
            if (lane == 0)
            {
                int slot = sortedSlot[pb + i];
                moeHidden[(long long)slot * rows + row] = siluF(sG) * sU;
            }
        }
    }
}

// Grouped Prefill MoE Down:
// Grid = (nExp, (rows + 7) / 8), Block = 256.
// cols=256 (1 super-block!), loads weight once per expert row, atomicAdds weighted outputs to projOut[tok, row]!
extern "C" __global__ void q4_moe_grouped_down(
    const uint8_t* __restrict__ downW,
    const uint2* __restrict__ hqSeq,
    const float2* __restrict__ hmeta,
    const int* __restrict__ expOffsets,
    const int* __restrict__ sortedTok,
    const int* __restrict__ sortedSlot,
    const float* __restrict__ sortedW,
    float* __restrict__ projOut,
    int rows, int cols, long long rowBytes, long long expBytes, int qtype)
{
    const int e = blockIdx.x;
    const int p0 = expOffsets[e];
    const int p1 = expOffsets[e + 1];
    if (p0 >= p1) return;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.y * 8 + warp;
    if (row >= rows) return;

    const uint8_t* wr = downW + (long long)e * expBytes + (long long)row * rowBytes;
    const int nsb = cols >> 8;
    const int nB = cols >> 5;
    const int xStride = nB * 4;
    const int sub = lane >> 2, posB = (lane & 3) * 8, sh = (sub & 1) * 4;

    if (nsb == 1)
    {
        float ds, dm;
        unsigned int v0, v1;
        if (qtype == 12)
        {
            ds = h2f(__ldg(reinterpret_cast<const __half*>(wr))) * (float)get_scale_min_k4(wr + 4, sub);
            dm = h2f(__ldg(reinterpret_cast<const __half*>(wr + 2))) * (float)get_min_k4(wr + 4, sub);
            uint2 q01 = __ldg(reinterpret_cast<const uint2*>(wr + 16 + (sub >> 1) * 32 + posB));
            v0 = (q01.x >> sh) & 0x0F0F0F0Fu;
            v1 = (q01.y >> sh) & 0x0F0F0F0Fu;
        }
        else
        {
            ds = h2f(__ldg(reinterpret_cast<const __half*>(wr))) * (float)get_scale_min_k4(wr + 4, sub);
            dm = h2f(__ldg(reinterpret_cast<const __half*>(wr + 2))) * (float)get_min_k4(wr + 4, sub);
            uint2 q01 = __ldg(reinterpret_cast<const uint2*>(wr + 48 + (sub >> 1) * 32 + posB));
            uint2 h01 = __ldg(reinterpret_cast<const uint2*>(wr + 16 + posB));
            v0 = ((q01.x >> sh) & 0x0F0F0F0Fu) | (((h01.x >> sub) & 0x01010101u) << 4);
            v1 = ((q01.y >> sh) & 0x0F0F0F0Fu) | (((h01.y >> sub) & 0x01010101u) << 4);
        }

        for (int p = p0; p < p1; p++)
        {
            int slot = sortedSlot[p];
            uint2 hq = __ldg(hqSeq + slot * xStride + lane);
            int si = __dp4a((int)v0, (int)hq.x, 0);
            si = __dp4a((int)v1, (int)hq.y, si);
            si += __shfl_xor_sync(0xffffffffu, si, 1);
            si += __shfl_xor_sync(0xffffffffu, si, 2);
            float acc = 0.0f;
            if ((lane & 3) == 0)
            {
                float2 hm = __ldg(hmeta + slot * nB + sub);
                acc = fmaf(ds * hm.x, (float)si, -dm * hm.y);
            }
            acc = warp_sum(acc);
            if (lane == 0)
                atomicAdd(&projOut[(long long)sortedTok[p] * rows + row], sortedW[p] * acc);
        }
    }
    else
    {
        for (int p = p0; p < p1; p++)
        {
            int slot = sortedSlot[p];
            float acc = 0.0f;
            for (int sb = 0; sb < nsb; sb++)
            {
                float ds, dm;
                int si = (qtype == 12)
                    ? dp4a_q4_k_lane(wr + (long long)sb * 144, hqSeq + slot * xStride + sb * 32, lane, ds, dm)
                    : dp4a_q5_k_lane(wr + (long long)sb * 176, hqSeq + slot * xStride + sb * 32, lane, ds, dm);
                if ((lane & 3) == 0)
                {
                    float2 hm = __ldg(hmeta + slot * nB + sb * 8 + sub);
                    acc += fmaf(ds * hm.x, (float)si, -dm * hm.y);
                }
            }
            acc = warp_sum(acc);
            if (lane == 0)
                atomicAdd(&projOut[(long long)sortedTok[p] * rows + row], sortedW[p] * acc);
        }
    }
}

// Add gated shared expert output to projOut: projOut[t, d] += sigmoid(shGate[t]) * shOut[t, d]
extern "C" __global__ void q4_add_shexp_gated(
    float* __restrict__ projOut,
    const float* __restrict__ shOut,
    const float* __restrict__ shGateLogit,
    int m, int hidden)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)m * hidden;
    if (idx >= total) return;
    int t = (int)(idx / hidden);
    projOut[idx] += sigmoidF(shGateLogit[t]) * shOut[idx];
}

// =====================================================================
// 6b. Tensor-Core (sm_75 m16n8k8) Grouped MoE Prefill Kernels v2
// =====================================================================

// Dequantize 2 consecutive sub-blocks (ib0, ib0+1 -> 16 halfs = 2 uint4) of IQ4_XS with 1 header load + __shfl_sync LUT
__device__ __forceinline__ void deq16_iq4_xs(
    const uint8_t* wSb, float iq4_f, int ib0, int part, uint4& out0, uint4& out1)
{
    uint2 hdr = __ldg(reinterpret_cast<const uint2*>(wSb));
    float d = h2f(__ushort_as_half((uint16_t)(hdr.x & 0xFFFFu)));
    uint16_t scales_h = (uint16_t)(hdr.x >> 16);
    int sh = (part >> 1) * 4;
    int pOff = (part & 1) << 3;

    int ls0 = ((hdr.y >> (4 * ib0)) & 0x0F) | (((scales_h >> (2 * ib0)) & 3) << 4);
    float dl0 = d * (float)(ls0 - 32);
    uint2 q0 = __ldg(reinterpret_cast<const uint2*>(wSb + 8 + ib0 * 16 + pOff));
    unsigned int n0 = (q0.x >> sh) & 0x0F0F0F0Fu;
    unsigned int n1 = (q0.y >> sh) & 0x0F0F0F0Fu;
    __half2 h0[4];
    h0[0] = __floats2half2_rn(dl0 * __shfl_sync(0xffffffffu, iq4_f, (int)(n0 & 0xFu), 16),
                              dl0 * __shfl_sync(0xffffffffu, iq4_f, (int)((n0 >> 8) & 0xFu), 16));
    h0[1] = __floats2half2_rn(dl0 * __shfl_sync(0xffffffffu, iq4_f, (int)((n0 >> 16) & 0xFu), 16),
                              dl0 * __shfl_sync(0xffffffffu, iq4_f, (int)((n0 >> 24) & 0xFu), 16));
    h0[2] = __floats2half2_rn(dl0 * __shfl_sync(0xffffffffu, iq4_f, (int)(n1 & 0xFu), 16),
                              dl0 * __shfl_sync(0xffffffffu, iq4_f, (int)((n1 >> 8) & 0xFu), 16));
    h0[3] = __floats2half2_rn(dl0 * __shfl_sync(0xffffffffu, iq4_f, (int)((n1 >> 16) & 0xFu), 16),
                              dl0 * __shfl_sync(0xffffffffu, iq4_f, (int)((n1 >> 24) & 0xFu), 16));
    out0 = *reinterpret_cast<const uint4*>(h0);

    int ib1 = ib0 + 1;
    int ls1 = ((hdr.y >> (4 * ib1)) & 0x0F) | (((scales_h >> (2 * ib1)) & 3) << 4);
    float dl1 = d * (float)(ls1 - 32);
    uint2 q1 = __ldg(reinterpret_cast<const uint2*>(wSb + 8 + ib1 * 16 + pOff));
    n0 = (q1.x >> sh) & 0x0F0F0F0Fu;
    n1 = (q1.y >> sh) & 0x0F0F0F0Fu;
    __half2 h1[4];
    h1[0] = __floats2half2_rn(dl1 * __shfl_sync(0xffffffffu, iq4_f, (int)(n0 & 0xFu), 16),
                              dl1 * __shfl_sync(0xffffffffu, iq4_f, (int)((n0 >> 8) & 0xFu), 16));
    h1[1] = __floats2half2_rn(dl1 * __shfl_sync(0xffffffffu, iq4_f, (int)((n0 >> 16) & 0xFu), 16),
                              dl1 * __shfl_sync(0xffffffffu, iq4_f, (int)((n0 >> 24) & 0xFu), 16));
    h1[2] = __floats2half2_rn(dl1 * __shfl_sync(0xffffffffu, iq4_f, (int)(n1 & 0xFu), 16),
                              dl1 * __shfl_sync(0xffffffffu, iq4_f, (int)((n1 >> 8) & 0xFu), 16));
    h1[3] = __floats2half2_rn(dl1 * __shfl_sync(0xffffffffu, iq4_f, (int)((n1 >> 16) & 0xFu), 16),
                              dl1 * __shfl_sync(0xffffffffu, iq4_f, (int)((n1 >> 24) & 0xFu), 16));
    out1 = *reinterpret_cast<const uint4*>(h1);
}

// Dequantize 2 consecutive sub-blocks (sub0 even, sub0+1 odd) of Q5_K sharing 1 uint4 hdr + 1 uint2 q01 + 1 uint2 h01!
__device__ __forceinline__ void deq16_q5_k(
    const uint8_t* wSb, int sub0, int part, uint4& out0, uint4& out1)
{
    uint4 hdr = __ldg(reinterpret_cast<const uint4*>(wSb));
    float ds0, dm0, ds1, dm1;
    unpack_k4_hdr(hdr, sub0, ds0, dm0);
    unpack_k4_hdr(hdr, sub0 + 1, ds1, dm1);
    int posB = part * 8;
    uint2 q01 = __ldg(reinterpret_cast<const uint2*>(wSb + 48 + (sub0 >> 1) * 32 + posB));
    uint2 h01 = __ldg(reinterpret_cast<const uint2*>(wSb + 16 + posB));

    unsigned int v0 = (q01.x & 0x0F0F0F0Fu) | (((h01.x >> sub0) & 0x01010101u) << 4);
    unsigned int v1 = (q01.y & 0x0F0F0F0Fu) | (((h01.y >> sub0) & 0x01010101u) << 4);
    __half2 h0[4];
    h0[0] = __floats2half2_rn(ds0 * (float)(v0 & 0xFFu) - dm0, ds0 * (float)((v0 >> 8) & 0xFFu) - dm0);
    h0[1] = __floats2half2_rn(ds0 * (float)((v0 >> 16) & 0xFFu) - dm0, ds0 * (float)((v0 >> 24) & 0xFFu) - dm0);
    h0[2] = __floats2half2_rn(ds0 * (float)(v1 & 0xFFu) - dm0, ds0 * (float)((v1 >> 8) & 0xFFu) - dm0);
    h0[3] = __floats2half2_rn(ds0 * (float)((v1 >> 16) & 0xFFu) - dm0, ds0 * (float)((v1 >> 24) & 0xFFu) - dm0);
    out0 = *reinterpret_cast<const uint4*>(h0);

    int sub1 = sub0 + 1;
    v0 = ((q01.x >> 4) & 0x0F0F0F0Fu) | (((h01.x >> sub1) & 0x01010101u) << 4);
    v1 = ((q01.y >> 4) & 0x0F0F0F0Fu) | (((h01.y >> sub1) & 0x01010101u) << 4);
    __half2 h1[4];
    h1[0] = __floats2half2_rn(ds1 * (float)(v0 & 0xFFu) - dm1, ds1 * (float)((v0 >> 8) & 0xFFu) - dm1);
    h1[1] = __floats2half2_rn(ds1 * (float)((v0 >> 16) & 0xFFu) - dm1, ds1 * (float)((v0 >> 24) & 0xFFu) - dm1);
    h1[2] = __floats2half2_rn(ds1 * (float)(v1 & 0xFFu) - dm1, ds1 * (float)((v1 >> 8) & 0xFFu) - dm1);
    h1[3] = __floats2half2_rn(ds1 * (float)((v1 >> 16) & 0xFFu) - dm1, ds1 * (float)((v1 >> 24) & 0xFFu) - dm1);
    out1 = *reinterpret_cast<const uint4*>(h1);
}

// Dequantize 2 consecutive sub-blocks (sub0 even, sub0+1 odd) of Q4_K sharing 1 uint4 hdr + 1 uint2 q01!
__device__ __forceinline__ void deq16_q4_k(
    const uint8_t* wSb, int sub0, int part, uint4& out0, uint4& out1)
{
    uint4 hdr = __ldg(reinterpret_cast<const uint4*>(wSb));
    float ds0, dm0, ds1, dm1;
    unpack_k4_hdr(hdr, sub0, ds0, dm0);
    unpack_k4_hdr(hdr, sub0 + 1, ds1, dm1);
    int posB = part * 8;
    uint2 q01 = __ldg(reinterpret_cast<const uint2*>(wSb + 16 + (sub0 >> 1) * 32 + posB));

    unsigned int v0 = q01.x & 0x0F0F0F0Fu;
    unsigned int v1 = q01.y & 0x0F0F0F0Fu;
    __half2 h0[4];
    h0[0] = __floats2half2_rn(ds0 * (float)(v0 & 0xFFu) - dm0, ds0 * (float)((v0 >> 8) & 0xFFu) - dm0);
    h0[1] = __floats2half2_rn(ds0 * (float)((v0 >> 16) & 0xFFu) - dm0, ds0 * (float)((v0 >> 24) & 0xFFu) - dm0);
    h0[2] = __floats2half2_rn(ds0 * (float)(v1 & 0xFFu) - dm0, ds0 * (float)((v1 >> 8) & 0xFFu) - dm0);
    h0[3] = __floats2half2_rn(ds0 * (float)((v1 >> 16) & 0xFFu) - dm0, ds0 * (float)((v1 >> 24) & 0xFFu) - dm0);
    out0 = *reinterpret_cast<const uint4*>(h0);

    v0 = (q01.x >> 4) & 0x0F0F0F0Fu;
    v1 = (q01.y >> 4) & 0x0F0F0F0Fu;
    __half2 h1[4];
    h1[0] = __floats2half2_rn(ds1 * (float)(v0 & 0xFFu) - dm1, ds1 * (float)((v0 >> 8) & 0xFFu) - dm1);
    h1[1] = __floats2half2_rn(ds1 * (float)((v0 >> 16) & 0xFFu) - dm1, ds1 * (float)((v0 >> 24) & 0xFFu) - dm1);
    h1[2] = __floats2half2_rn(ds1 * (float)(v1 & 0xFFu) - dm1, ds1 * (float)((v1 >> 8) & 0xFFu) - dm1);
    h1[3] = __floats2half2_rn(ds1 * (float)((v1 >> 16) & 0xFFu) - dm1, ds1 * (float)((v1 >> 24) & 0xFFu) - dm1);
    out1 = *reinterpret_cast<const uint4*>(h1);
}

// Gather F16 activations into expert-sorted contiguous buffer: dst[p, 0..cols-1] = src[sortedTok[p], 0..cols-1]
// Grid = totalSlots, Block = 256.
extern "C" __global__ void q4_moe_gather_f16(
    const __half* __restrict__ src,
    const int* __restrict__ sortedTok,
    __half* __restrict__ dst,
    int totalSlots, int cols)
{
    int p = blockIdx.x;
    if (p >= totalSlots) return;
    int tok = sortedTok[p];
    const __half* sr = src + (long long)tok * cols;
    __half* dr = dst + (long long)p * cols;
    for (int c = threadIdx.x * 8; c < cols; c += blockDim.x * 8)
        *reinterpret_cast<uint4*>(dr + c) = *reinterpret_cast<const uint4*>(sr + c);
}

// Tensor-Core Grouped MoE Gate + Up + SwiGLU v2:
// Grid = (nExp, (rows + 63) / 64), Block = 256 (8 warps = 2x4 over 32x64 or 64x64 dynamic tile!).
// Halves sortedX16 reads, uses ldmatrix.x2, shared header across 2 sub-blocks, __shfl_sync LUT, and skips mt=1 when rem <= 32!
extern "C" __global__ void q4_moe_tc_gate_up(
    const uint8_t* __restrict__ gateW,
    const uint8_t* __restrict__ upW,
    const __half* __restrict__ sortedX16,
    const int* __restrict__ expOffsets,
    __half* __restrict__ sortedHidden16,
    int rows, int cols, long long rowBytes, long long expBytes, int qtype)
{
    const int e = blockIdx.x;
    const int p0 = expOffsets[e];
    const int p1 = expOffsets[e + 1];
    if (p0 >= p1) return;

    const int rowBase = blockIdx.y * 64;
    if (rowBase >= rows) return;

    __shared__ __half sA[64 * 72];
    __shared__ __half sG[64 * 72];
    __shared__ __half sU[64 * 72];

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tid = lane & 3;
    const int wm = warp >> 2; // 0..1 (16 M-rows per mt tile)
    const int wn = warp & 3;  // 0..3 (16 N-rows = 2 MMA tiles)
    const float iq4_f = (float)c_iq4nl[lane & 15];

    const int rn = threadIdx.x >> 2; // 0..63 rows
    const int part = threadIdx.x & 3; // 0..3 (8 elements per sub-block)
    const int rowDeq = min(rowBase + rn, rows - 1);
    const uint8_t* grBase = gateW + (long long)e * expBytes + (long long)rowDeq * rowBytes;
    const uint8_t* urBase = upW   + (long long)e * expBytes + (long long)rowDeq * rowBytes;
    const long long sbBytes = (qtype == 23) ? 136LL : 176LL;

    for (int pb = p0; pb < p1; pb += 64)
    {
        const bool bigM = (p1 - pb > 32);
        float accG[2][2][4];
        float accU[2][2][4];
        #pragma unroll
        for (int mt = 0; mt < 2; mt++)
            #pragma unroll
            for (int nt = 0; nt < 2; nt++)
                #pragma unroll
                for (int i = 0; i < 4; i++) { accG[mt][nt][i] = 0.f; accU[mt][nt][i] = 0.f; }

        for (int k0 = 0; k0 < cols; k0 += 64)
        {
            // Load sA rows 0..31 (and 32..63 only if bigM)
            {
                int r = threadIdx.x >> 3;
                int c8 = (threadIdx.x & 7) << 3;
                uint4 v = (pb + r < p1)
                    ? *reinterpret_cast<const uint4*>(sortedX16 + (long long)(pb + r) * cols + k0 + c8)
                    : make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&sA[r * 72 + c8]) = v;
            }
            if (bigM)
            {
                int r = 32 + (threadIdx.x >> 3);
                int c8 = (threadIdx.x & 7) << 3;
                uint4 v = (pb + r < p1)
                    ? *reinterpret_cast<const uint4*>(sortedX16 + (long long)(pb + r) * cols + k0 + c8)
                    : make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&sA[r * 72 + c8]) = v;
            }

            // Dequantize 64 rows x 64 cols (2 sub-blocks per thread!) of Gate and Up
            int sb = k0 >> 8;
            int sub0 = (k0 & 255) >> 5;
            const uint8_t* wg = grBase + (long long)sb * sbBytes;
            const uint8_t* wu = urBase + (long long)sb * sbBytes;
            uint4 dg0, dg1, du0, du1;
            if (qtype == 23)
            {
                deq16_iq4_xs(wg, iq4_f, sub0, part, dg0, dg1);
                deq16_iq4_xs(wu, iq4_f, sub0, part, du0, du1);
            }
            else
            {
                deq16_q5_k(wg, sub0, part, dg0, dg1);
                deq16_q5_k(wu, sub0, part, du0, du1);
            }
            *reinterpret_cast<uint4*>(&sG[rn * 72 + part * 8]) = dg0;
            *reinterpret_cast<uint4*>(&sG[rn * 72 + 32 + part * 8]) = dg1;
            *reinterpret_cast<uint4*>(&sU[rn * 72 + part * 8]) = du0;
            *reinterpret_cast<uint4*>(&sU[rn * 72 + 32 + part * 8]) = du1;
            __syncthreads();

            int n0 = wn * 16;
            int lane16 = lane & 15;
            #pragma unroll
            for (int kk = 0; kk < 64; kk += 8)
            {
                unsigned int bG0, bG1, bU0, bU1;
                unsigned int addrG = (unsigned int)__cvta_generic_to_shared(&sG[(n0 + lane16) * 72 + kk]);
                unsigned int addrU = (unsigned int)__cvta_generic_to_shared(&sU[(n0 + lane16) * 72 + kk]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(bG0), "=r"(bG1) : "r"(addrG));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(bU0), "=r"(bU1) : "r"(addrU));

                // mt = 0 (rows wm*16 .. +15)
                {
                    unsigned int a0, a1;
                    unsigned int addrA = (unsigned int)__cvta_generic_to_shared(&sA[(wm * 16 + lane16) * 72 + kk]);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(a0), "=r"(a1) : "r"(addrA));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                        : "+f"(accG[0][0][0]), "+f"(accG[0][0][1]), "+f"(accG[0][0][2]), "+f"(accG[0][0][3]) : "r"(a0), "r"(a1), "r"(bG0));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                        : "+f"(accG[0][1][0]), "+f"(accG[0][1][1]), "+f"(accG[0][1][2]), "+f"(accG[0][1][3]) : "r"(a0), "r"(a1), "r"(bG1));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                        : "+f"(accU[0][0][0]), "+f"(accU[0][0][1]), "+f"(accU[0][0][2]), "+f"(accU[0][0][3]) : "r"(a0), "r"(a1), "r"(bU0));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                        : "+f"(accU[0][1][0]), "+f"(accU[0][1][1]), "+f"(accU[0][1][2]), "+f"(accU[0][1][3]) : "r"(a0), "r"(a1), "r"(bU1));
                }
                // mt = 1 (rows 32 + wm*16 .. +15, only if bigM)
                if (bigM)
                {
                    unsigned int a0, a1;
                    unsigned int addrA = (unsigned int)__cvta_generic_to_shared(&sA[(32 + wm * 16 + lane16) * 72 + kk]);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(a0), "=r"(a1) : "r"(addrA));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                        : "+f"(accG[1][0][0]), "+f"(accG[1][0][1]), "+f"(accG[1][0][2]), "+f"(accG[1][0][3]) : "r"(a0), "r"(a1), "r"(bG0));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                        : "+f"(accG[1][1][0]), "+f"(accG[1][1][1]), "+f"(accG[1][1][2]), "+f"(accG[1][1][3]) : "r"(a0), "r"(a1), "r"(bG1));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                        : "+f"(accU[1][0][0]), "+f"(accU[1][0][1]), "+f"(accU[1][0][2]), "+f"(accU[1][0][3]) : "r"(a0), "r"(a1), "r"(bU0));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                        : "+f"(accU[1][1][0]), "+f"(accU[1][1][1]), "+f"(accU[1][1][2]), "+f"(accU[1][1][3]) : "r"(a0), "r"(a1), "r"(bU1));
                }
            }
            __syncthreads();
        }

        int nMt = bigM ? 2 : 1;
        for (int mt = 0; mt < nMt; mt++)
        {
            int r0 = pb + mt * 32 + wm * 16 + gid;
            int r1 = r0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 2; nt++)
            {
                int col = rowBase + wn * 16 + nt * 8 + tid * 2;
                if (col < rows)
                {
                    if (r0 < p1)
                        *reinterpret_cast<__half2*>(&sortedHidden16[(long long)r0 * rows + col]) =
                            __floats2half2_rn(siluF(accG[mt][nt][0]) * accU[mt][nt][0], siluF(accG[mt][nt][1]) * accU[mt][nt][1]);
                    if (r1 < p1)
                        *reinterpret_cast<__half2*>(&sortedHidden16[(long long)r1 * rows + col]) =
                            __floats2half2_rn(siluF(accG[mt][nt][2]) * accU[mt][nt][2], siluF(accG[mt][nt][3]) * accU[mt][nt][3]);
                }
            }
        }
    }
}

// Tensor-Core Grouped MoE Down v2:
// Grid = (nExp, (rows + 63) / 64), Block = 256 (8 warps = 2x4 over 32x64 or 64x64 dynamic tile!).
// Shares 1 uint4 hdr + 1 uint2 q01 across 2 sub-blocks (2x fewer global loads!), uses ldmatrix.x2,
// and writes CONTIGUOUSLY to sortedOut16[p, col] (zero scattered writes!).
extern "C" __global__ void q4_moe_tc_down(
    const uint8_t* __restrict__ downW,
    const __half* __restrict__ sortedHidden16,
    const int* __restrict__ expOffsets,
    const float* __restrict__ sortedW,
    __half* __restrict__ sortedOut16,
    int rows, int cols, long long rowBytes, long long expBytes, int qtype)
{
    const int e = blockIdx.x;
    const int p0 = expOffsets[e];
    const int p1 = expOffsets[e + 1];
    if (p0 >= p1) return;

    const int rowBase = blockIdx.y * 64;
    if (rowBase >= rows) return;

    __shared__ __half sA[64 * 72];
    __shared__ __half sW[64 * 72];

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tid = lane & 3;
    const int wm = warp >> 2; // 0..1
    const int wn = warp & 3;  // 0..3

    const int rn = threadIdx.x >> 2;  // 0..63 rows
    const int part = threadIdx.x & 3; // 0..3
    const int rowDeq = min(rowBase + rn, rows - 1);
    const uint8_t* wrBase = downW + (long long)e * expBytes + (long long)rowDeq * rowBytes;
    const long long sbBytes = (qtype == 12) ? 144LL : 176LL;

    for (int pb = p0; pb < p1; pb += 64)
    {
        const bool bigM = (p1 - pb > 32);
        float acc[2][2][4];
        #pragma unroll
        for (int mt = 0; mt < 2; mt++)
            #pragma unroll
            for (int nt = 0; nt < 2; nt++)
                #pragma unroll
                for (int i = 0; i < 4; i++) acc[mt][nt][i] = 0.f;

        for (int k0 = 0; k0 < cols; k0 += 64)
        {
            {
                int rA = threadIdx.x >> 3;
                int cA = (threadIdx.x & 7) << 3;
                uint4 vA = (pb + rA < p1)
                    ? *reinterpret_cast<const uint4*>(sortedHidden16 + (long long)(pb + rA) * cols + k0 + cA)
                    : make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&sA[rA * 72 + cA]) = vA;
            }
            if (bigM)
            {
                int rA = 32 + (threadIdx.x >> 3);
                int cA = (threadIdx.x & 7) << 3;
                uint4 vA = (pb + rA < p1)
                    ? *reinterpret_cast<const uint4*>(sortedHidden16 + (long long)(pb + rA) * cols + k0 + cA)
                    : make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&sA[rA * 72 + cA]) = vA;
            }

            int sb = k0 >> 8;
            int sub0 = (k0 & 255) >> 5;
            const uint8_t* wr = wrBase + (long long)sb * sbBytes;
            uint4 dw0, dw1;
            if (qtype == 12) deq16_q4_k(wr, sub0, part, dw0, dw1);
            else deq16_q5_k(wr, sub0, part, dw0, dw1);
            *reinterpret_cast<uint4*>(&sW[rn * 72 + part * 8]) = dw0;
            *reinterpret_cast<uint4*>(&sW[rn * 72 + 32 + part * 8]) = dw1;
            __syncthreads();

            int n0 = wn * 16;
            int lane16 = lane & 15;
            #pragma unroll
            for (int kk = 0; kk < 64; kk += 8)
            {
                unsigned int b0, b1;
                unsigned int addrB = (unsigned int)__cvta_generic_to_shared(&sW[(n0 + lane16) * 72 + kk]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(addrB));

                {
                    unsigned int a0, a1;
                    unsigned int addrA = (unsigned int)__cvta_generic_to_shared(&sA[(wm * 16 + lane16) * 72 + kk]);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(a0), "=r"(a1) : "r"(addrA));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                        : "+f"(acc[0][0][0]), "+f"(acc[0][0][1]), "+f"(acc[0][0][2]), "+f"(acc[0][0][3]) : "r"(a0), "r"(a1), "r"(b0));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                        : "+f"(acc[0][1][0]), "+f"(acc[0][1][1]), "+f"(acc[0][1][2]), "+f"(acc[0][1][3]) : "r"(a0), "r"(a1), "r"(b1));
                }
                if (bigM)
                {
                    unsigned int a0, a1;
                    unsigned int addrA = (unsigned int)__cvta_generic_to_shared(&sA[(32 + wm * 16 + lane16) * 72 + kk]);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(a0), "=r"(a1) : "r"(addrA));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                        : "+f"(acc[1][0][0]), "+f"(acc[1][0][1]), "+f"(acc[1][0][2]), "+f"(acc[1][0][3]) : "r"(a0), "r"(a1), "r"(b0));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                        : "+f"(acc[1][1][0]), "+f"(acc[1][1][1]), "+f"(acc[1][1][2]), "+f"(acc[1][1][3]) : "r"(a0), "r"(a1), "r"(b1));
                }
            }
            __syncthreads();
        }

        int nMt = bigM ? 2 : 1;
        for (int mt = 0; mt < nMt; mt++)
        {
            int pIdx0 = pb + mt * 32 + wm * 16 + gid;
            int pIdx1 = pIdx0 + 8;
            bool ok0 = (pIdx0 < p1);
            bool ok1 = (pIdx1 < p1);
            float w0 = ok0 ? sortedW[pIdx0] : 0.0f;
            float w1 = ok1 ? sortedW[pIdx1] : 0.0f;

            #pragma unroll
            for (int nt = 0; nt < 2; nt++)
            {
                int col = rowBase + wn * 16 + nt * 8 + tid * 2;
                if (col < rows)
                {
                    if (ok0)
                        *reinterpret_cast<__half2*>(&sortedOut16[(long long)pIdx0 * rows + col]) = __floats2half2_rn(acc[mt][nt][0] * w0, acc[mt][nt][1] * w0);
                    if (ok1)
                        *reinterpret_cast<__half2*>(&sortedOut16[(long long)pIdx1 * rows + col]) = __floats2half2_rn(acc[mt][nt][2] * w1, acc[mt][nt][3] * w1);
                }
            }
        }
    }
}

// Sum 8 slots per token + add gated shared expert: projOut[t, d] = sum_{k=0..7} sortedOut16[slotToP[t*8+k], d] + sigmoid(shGateLogit[t]) * shOut[t, d]
// Grid = m, Block = 256 (8 elements per thread -> 2048 elements/block, 100% coalesced 4 KB row reads!).
extern "C" __global__ void q4_moe_scatter_add(
    const __half* __restrict__ sortedOut16,
    const int* __restrict__ slotToP,
    const float* __restrict__ shOut,
    const float* __restrict__ shGateLogit,
    float* __restrict__ projOut,
    int m, int hidden)
{
    int t = blockIdx.x;
    if (t >= m) return;
    __shared__ int sP[8];
    if (threadIdx.x < 8) sP[threadIdx.x] = slotToP[t * 8 + threadIdx.x];
    __syncthreads();
    float shG = sigmoidF(shGateLogit[t]);

    for (int d = threadIdx.x * 8; d < hidden; d += blockDim.x * 8)
    {
        float acc[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
        #pragma unroll
        for (int k = 0; k < 8; k++)
        {
            uint4 u = *reinterpret_cast<const uint4*>(&sortedOut16[(long long)sP[k] * hidden + d]);
            const __half2* h = reinterpret_cast<const __half2*>(&u);
            #pragma unroll
            for (int j = 0; j < 4; j++)
            {
                float2 f = __half22float2(h[j]);
                acc[2 * j]     += f.x;
                acc[2 * j + 1] += f.y;
            }
        }
        float4 s0 = *reinterpret_cast<const float4*>(&shOut[(long long)t * hidden + d]);
        float4 s1 = *reinterpret_cast<const float4*>(&shOut[(long long)t * hidden + d + 4]);
        *reinterpret_cast<float4*>(&projOut[(long long)t * hidden + d]) =
            make_float4(acc[0] + shG * s0.x, acc[1] + shG * s0.y, acc[2] + shG * s0.z, acc[3] + shG * s0.w);
        *reinterpret_cast<float4*>(&projOut[(long long)t * hidden + d + 4]) =
            make_float4(acc[4] + shG * s1.x, acc[5] + shG * s1.y, acc[6] + shG * s1.z, acc[7] + shG * s1.w);
    }
}

// =====================================================================
// 7. QSA & Lightning Indexer Kernels
// =====================================================================

// Deinterleave Q_full[m, heads * 2 * headDim] -> Q[m, heads, headDim], Gate[m, heads, headDim]
// + RMSNorm + NeoX partial RoPE on Q, AND RMSNorm + NeoX partial RoPE on K[m, kvHeads, headDim].
// Grid = m * (heads + kvHeads) blocks, Block = headDim (256).
extern "C" __global__ void q4_qsa_qknorm_rope(
    const float* __restrict__ qFull,
    float* __restrict__ kBuf,
    float* __restrict__ qOut,
    float* __restrict__ gateOut,
    const float* __restrict__ qNormW,
    const float* __restrict__ kNormW,
    const float* __restrict__ freqs,
    int posBase, int m, int heads, int kvHeads, int headDim, int ropeHalf, float eps, const int* __restrict__ dPos)
{
    int pb = dPos ? *dPos : posBase;
    int row = blockIdx.x;
    int totH = heads + kvHeads;
    if (row >= m * totH) return;
    int t = row / totH;
    int h = row - t * totH;
    int d = threadIdx.x;
    __shared__ float sh[256 + 8];
    float* red = sh + 256;

    if (h < heads)
    {
        long long baseF = ((long long)t * heads + h) * (2 * headDim);
        float qv = qFull[baseF + d];
        float gv = qFull[baseF + headDim + d];
        gateOut[((long long)t * heads + h) * headDim + d] = gv;

        float ss = blockReduceSum<8>(qv * qv, red);
        float inv = 1.0f / sqrtf(ss / (float)headDim + eps);
        sh[d] = qv * inv * qNormW[d];
        __syncthreads();
        if (d < ropeHalf)
        {
            float a = sh[d], b = sh[d + ropeHalf];
            float theta = (float)(pb + t) * freqs[d];
            float c = cosf(theta), s = sinf(theta);
            sh[d] = a * c - b * s;
            sh[d + ropeHalf] = a * s + b * c;
        }
        __syncthreads();
        qOut[((long long)t * heads + h) * headDim + d] = sh[d];
    }
    else
    {
        int kvh = h - heads;
        long long baseK = ((long long)t * kvHeads + kvh) * headDim;
        float kv = kBuf[baseK + d];
        float ss = blockReduceSum<8>(kv * kv, red);
        float inv = 1.0f / sqrtf(ss / (float)headDim + eps);
        sh[d] = kv * inv * kNormW[d];
        __syncthreads();
        if (d < ropeHalf)
        {
            float a = sh[d], b = sh[d + ropeHalf];
            float theta = (float)(pb + t) * freqs[d];
            float c = cosf(theta), s = sinf(theta);
            sh[d] = a * c - b * s;
            sh[d + ropeHalf] = a * s + b * c;
        }
        __syncthreads();
        kBuf[baseK + d] = sh[d];
    }
}

// Append raw indexer keys kRaw[m, 128] (F32) into paged idxRawPages (F16, 256 tokens/page)
extern "C" __global__ void q4_idx_k_append(
    const float* __restrict__ kRaw,
    __half* const* __restrict__ idxRawPages,
    int posBase, int m, int idxDim, const int* __restrict__ dPos)
{
    int pb = dPos ? *dPos : posBase;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)m * idxDim;
    if (i >= total) return;
    int t = (int)(i / idxDim);
    int d = (int)(i - (long long)t * idxDim);
    int pos = pb + t;
    int pg = pos >> 8;
    int off = pos & 255;
    idxRawPages[pg][(long long)off * idxDim + d] = __float2half_rn(kRaw[i]);
}

// Pool newly completed 4-token blocks b in [bFirst .. bLast] (inclusive):
//   mean(raw[4b..4b+3]) -> rmsnorm(idxKNorm) -> NeoX partial RoPE(pos=4b) -> F16 idxPoolPages[b>>6][(b&63)*128]
// Grid = (bLast - bFirst + 1), Block = 128.
extern "C" __global__ void q4_idx_k_pool(
    __half* const* __restrict__ idxRawPages,
    __half* const* __restrict__ idxPoolPages,
    const float* __restrict__ idxKNorm,
    const float* __restrict__ freqs,
    int bFirst, int idxDim, int ropeHalf, float eps, const int* __restrict__ dPos, int m)
{
    int bf = dPos ? (*dPos >> 2) : bFirst;
    int bl = dPos ? (((*dPos + m) >> 2) - 1) : (bFirst + gridDim.x - 1);
    int b = bf + blockIdx.x;
    if (b > bl) return;
    int d = threadIdx.x;
    __shared__ float sh[128 + 8];
    float* red = sh + 128;

    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; k++)
    {
        int pos = b * 4 + k;
        int pg = pos >> 8;
        int off = pos & 255;
        sum += h2f(idxRawPages[pg][(long long)off * idxDim + d]);
    }
    float mean = sum * 0.25f;
    float ss = blockReduceSum<4>(mean * mean, red);
    float inv = 1.0f / sqrtf(ss / (float)idxDim + eps);
    sh[d] = mean * inv * idxKNorm[d];
    __syncthreads();
    if (d < ropeHalf)
    {
        float x0 = sh[d], x1 = sh[d + ropeHalf];
        float theta = (float)(b * 4) * freqs[d];
        float c = cosf(theta), s = sinf(theta);
        sh[d] = x0 * c - x1 * s;
        sh[d + ropeHalf] = x0 * s + x1 * c;
    }
    __syncthreads();
    int ppg = b >> 6;
    int poff = b & 63;
    idxPoolPages[ppg][(long long)poff * idxDim + d] = __float2half_rn(sh[d]);
}

// Indexer Q RMSNorm + NeoX partial RoPE: idxQ[m, 4, 128]
// Grid = m * 4, Block = 128.
extern "C" __global__ void q4_idx_q_norm_rope(
    float* __restrict__ idxQ,
    const float* __restrict__ idxQNorm,
    const float* __restrict__ freqs,
    int posBase, int m, int idxHeads, int idxDim, int ropeHalf, float eps, const int* __restrict__ dPos)
{
    int pb = dPos ? *dPos : posBase;
    int row = blockIdx.x;
    if (row >= m * idxHeads) return;
    int t = row / idxHeads;
    int d = threadIdx.x;
    __shared__ float sh[128 + 8];
    float* red = sh + 128;

    float qv = idxQ[(long long)row * idxDim + d];
    float ss = blockReduceSum<4>(qv * qv, red);
    float inv = 1.0f / sqrtf(ss / (float)idxDim + eps);
    sh[d] = qv * inv * idxQNorm[d];
    __syncthreads();
    if (d < ropeHalf)
    {
        float x0 = sh[d], x1 = sh[d + ropeHalf];
        float theta = (float)(pb + t) * freqs[d];
        float c = cosf(theta), s = sinf(theta);
        sh[d] = x0 * c - x1 * s;
        sh[d + ropeHalf] = x0 * s + x1 * c;
    }
    __syncthreads();
    idxQ[(long long)row * idxDim + d] = sh[d];
}

// Lightning Indexer Score:
//   scores[t, b] = (1/sqrt(128)) * sum_{h=0..3} max(dot(idxQ[t, h], idxPool[b]), 0)   if b < (posBase + t + 1) / 4
//                  else -INF_F
// Grid = ((nvMax + 63) / 64, m), Block = 256 (8 warps, 8 pools/warp = 64 pools/block; 32 lanes * 4 = 128 dims!).
extern "C" __global__ void q4_lightning_indexer_score(
    const float* __restrict__ idxQ,
    __half* const* __restrict__ idxPoolPages,
    float* __restrict__ scores,
    int posBase, int m, int nvMax, int scoreStride, const int* __restrict__ dPos, int topKPools)
{
    const int pb = dPos ? *dPos : posBase;
    const int nvm = dPos ? ((pb + m) >> 2) : nvMax;
    if (nvm <= topKPools) return;
    const int ss = dPos ? nvm : scoreStride;

    __shared__ float4 sQ[4][32];
    const int t = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;

    if (threadIdx.x < 128)
    {
        int h = threadIdx.x >> 5;
        int l = threadIdx.x & 31;
        sQ[h][l] = *reinterpret_cast<const float4*>(idxQ + ((long long)t * 4 + h) * 128 + l * 4);
    }
    __syncthreads();

    const int nv = (pb + t + 1) >> 2;
    const float wScale = rsqrtf(128.0f);
    const int bBase = blockIdx.x * 64 + warp * 8;

    #pragma unroll
    for (int j = 0; j < 8; j++)
    {
        int b = bBase + j;
        if (b >= nvm) break;
        if (b >= nv)
        {
            if (lane == 0) scores[(long long)t * ss + b] = NINF_F;
            continue;
        }
        const __half* kp = idxPoolPages[b >> 6] + (long long)(b & 63) * 128 + lane * 4;
        uint2 ku = *reinterpret_cast<const uint2*>(kp);
        const __half2* k2 = reinterpret_cast<const __half2*>(&ku);
        float2 kf0 = __half22float2(k2[0]);
        float2 kf1 = __half22float2(k2[1]);

        float sc = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; h++)
        {
            float4 qv = sQ[h][lane];
            float d = qv.x * kf0.x + qv.y * kf0.y + qv.z * kf1.x + qv.w * kf1.y;
            d = warp_sum(d);
            if (lane == 0) sc += fmaxf(d, 0.0f) * wScale;
        }
        if (lane == 0) scores[(long long)t * ss + b] = sc;
    }
}

// Tensor-Core Lightning Indexer Score (sm_75 m16n8k8, 16 tokens x 32 pools per CTA):
// Grid = ((nvMax + 31) / 32, (m + 15) / 16), Block = 128 (4 warps = 4 heads).
extern "C" __global__ void q4_lightning_indexer_score_tc(
    const float* __restrict__ idxQ,
    __half* const* __restrict__ idxPoolPages,
    float* __restrict__ scores,
    int posBase, int m, int nvMax, int scoreStride)
{
    const int t0 = blockIdx.y * 16;
    const int b0 = blockIdx.x * 32;
    const int tEnd = min(m, t0 + 16);
    const int nvTileMax = (posBase + tEnd) >> 2;
    if (b0 >= nvTileMax) return;

    // 4*16*136 + 32*136 = 13,056 halves = 26,112 B (<32 KB -> 2 CTAs/SM!)
    __shared__ __half sQ[4][16 * 136];
    __shared__ __half sP[32 * 136];

    const int warp = threadIdx.x >> 5; // 0..3 = head h
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2, tid = lane & 3;

    // Load sQ[warp][16, 128] (512 float4s -> 16 per lane)
    #pragma unroll
    for (int r = 0; r < 16; r++)
    {
        int t = t0 + r;
        if (t < m)
        {
            float4 qv = *reinterpret_cast<const float4*>(idxQ + ((long long)t * 4 + warp) * 128 + lane * 4);
            __half2 h0 = __floats2half2_rn(qv.x, qv.y);
            __half2 h1 = __floats2half2_rn(qv.z, qv.w);
            *reinterpret_cast<uint2*>(&sQ[warp][r * 136 + lane * 4]) =
                make_uint2(*reinterpret_cast<unsigned int*>(&h0), *reinterpret_cast<unsigned int*>(&h1));
        }
        else
        {
            *reinterpret_cast<uint2*>(&sQ[warp][r * 136 + lane * 4]) = make_uint2(0, 0);
        }
    }

    // Load sP[32, 128] (512 uint4s across 128 threads -> 4 per thread)
    #pragma unroll
    for (int u = threadIdx.x; u < 512; u += 128)
    {
        int j = u >> 4;
        int d8 = (u & 15) << 3;
        int b = b0 + j;
        uint4 v = (b < nvTileMax)
            ? *reinterpret_cast<const uint4*>(idxPoolPages[b >> 6] + (long long)(b & 63) * 128 + d8)
            : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sP[j * 136 + d8]) = v;
    }
    __syncthreads();

    float acc[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; nt++)
        acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;

    int r0 = gid, r1 = gid + 8;
    #pragma unroll
    for (int kk = 0; kk < 128; kk += 8)
    {
        unsigned int a0 = *reinterpret_cast<const unsigned int*>(&sQ[warp][r0 * 136 + kk + tid * 2]);
        unsigned int a1 = *reinterpret_cast<const unsigned int*>(&sQ[warp][r1 * 136 + kk + tid * 2]);

        #pragma unroll
        for (int nt = 0; nt < 4; nt++)
        {
            unsigned int b;
            unsigned int addr = (unsigned int)__cvta_generic_to_shared(&sP[(nt * 8 + (lane & 7)) * 136 + kk]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];\n" : "=r"(b) : "r"(addr));
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                : "r"(a0), "r"(a1), "r"(b));
        }
    }
    __syncthreads();

    // Reuse sQ storage (34,816 B total >= 4 * 16 * 32 * 4 = 8,192 B!) for sOut[4][512]
    float* sOut = reinterpret_cast<float*>(&sQ[0][0]) + warp * 512;
    const float wScale = rsqrtf(128.0f);
    #pragma unroll
    for (int nt = 0; nt < 4; nt++)
    {
        int c = nt * 8 + tid * 2;
        sOut[r0 * 32 + c + 0] = fmaxf(acc[nt][0], 0.0f) * wScale;
        sOut[r0 * 32 + c + 1] = fmaxf(acc[nt][1], 0.0f) * wScale;
        sOut[r1 * 32 + c + 0] = fmaxf(acc[nt][2], 0.0f) * wScale;
        sOut[r1 * 32 + c + 1] = fmaxf(acc[nt][3], 0.0f) * wScale;
    }
    __syncthreads();

    const float* sOutBase = reinterpret_cast<const float*>(&sQ[0][0]);
    #pragma unroll
    for (int u = threadIdx.x; u < 512; u += 128)
    {
        int r = u >> 5;
        int c = u & 31;
        int t = t0 + r;
        int b = b0 + c;
        if (t < m && b < nvMax)
        {
            int nv = (posBase + t + 1) >> 2;
            float sc = (b < nv)
                ? (sOutBase[u] + sOutBase[512 + u] + sOutBase[1024 + u] + sOutBase[1536 + u])
                : NINF_F;
            scores[(long long)t * scoreStride + b] = sc;
        }
    }
}

// Exact 3-pass radix top-K (K = 512) over non-negative float scores[t, 0..nv(t)-1]
// Parallel descending histogram prefix scan for Block = 512 (16 warps), N = 512 * K bins.
template<int N, int K>
__device__ __forceinline__ void hist_desc_find_bin(
    const int* __restrict__ hist, int* __restrict__ warpSum,
    int rem, int& sChosen, int& sNeed)
{
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int hi = N - 1 - tid * K;

    int c[K];
    int s = 0;
    #pragma unroll
    for (int k = 0; k < K; k++)
    {
        c[k] = hist[hi - k];
        s += c[k];
    }

    int ws = s;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1)
    {
        int v = __shfl_up_sync(0xffffffffu, ws, o);
        if (lane >= o) ws += v;
    }
    if (lane == 31) warpSum[wid] = ws;
    __syncthreads();

    if (wid == 0)
    {
        int x = (lane < 16) ? warpSum[lane] : 0;
        #pragma unroll
        for (int o = 1; o < 16; o <<= 1)
        {
            int v = __shfl_up_sync(0xffffffffu, x, o);
            if (lane >= o) x += v;
        }
        if (lane < 16) warpSum[lane] = x;
    }
    __syncthreads();

    int tot = ws + (wid > 0 ? warpSum[wid - 1] : 0);
    int prev = tot - s;
    if (prev < rem && tot >= rem)
    {
        int r = rem - prev;
        #pragma unroll
        for (int k = 0; k < K; k++)
        {
            if (c[k] >= r)
            {
                sChosen = hi - k;
                sNeed = r;
                break;
            }
            r -= c[k];
        }
    }
    __syncthreads();
}

// Grid = m, Block = 512.
extern "C" __global__ void q4_idx_topk_512(
    const float* __restrict__ scores,
    int* __restrict__ topPools,
    int posBase, int m, int scoreStride, int topK, const int* __restrict__ dPos)
{
    int t = blockIdx.x;
    if (t >= m) return;
    int pb = dPos ? *dPos : posBase;
    int nv = (pb + t + 1) >> 2;
    if (nv <= topK) return; // dense path handles nv <= 512
    int ss = dPos ? ((pb + m) >> 2) : scoreStride;

    __shared__ int hist[2048];
    __shared__ int warpSum[16];
    __shared__ int sChosenB1, sChosenB2, sChosenB3;
    __shared__ int sNeed, sOutCnt;
    const float* sc = scores + (long long)t * ss;

    if (threadIdx.x == 0) { sChosenB1 = 0; sChosenB2 = 0; sChosenB3 = 0; sNeed = topK; sOutCnt = 0; }

    // Pass 1: top 11 bits (20..30)
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) hist[i] = 0;
    __syncthreads();
    for (int b = threadIdx.x; b < nv; b += blockDim.x)
    {
        unsigned int bits = (unsigned int)__float_as_int(fmaxf(sc[b], 0.0f));
        atomicAdd(&hist[(bits >> 20) & 0x7FFu], 1);
    }
    __syncthreads();
    hist_desc_find_bin<2048, 4>(hist, warpSum, topK, sChosenB1, sNeed);
    int b1 = sChosenB1;

    // Pass 2: bits 10..19
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) hist[i] = 0;
    __syncthreads();
    for (int b = threadIdx.x; b < nv; b += blockDim.x)
    {
        unsigned int bits = (unsigned int)__float_as_int(fmaxf(sc[b], 0.0f));
        if ((int)((bits >> 20) & 0x7FFu) == b1)
            atomicAdd(&hist[(bits >> 10) & 0x3FFu], 1);
    }
    __syncthreads();
    hist_desc_find_bin<1024, 2>(hist, warpSum, sNeed, sChosenB2, sNeed);
    int prefix2 = (b1 << 10) | sChosenB2;

    // Pass 3: bits 0..9
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) hist[i] = 0;
    __syncthreads();
    for (int b = threadIdx.x; b < nv; b += blockDim.x)
    {
        unsigned int bits = (unsigned int)__float_as_int(fmaxf(sc[b], 0.0f));
        if ((int)(bits >> 10) == prefix2)
            atomicAdd(&hist[bits & 0x3FFu], 1);
    }
    __syncthreads();
    hist_desc_find_bin<1024, 2>(hist, warpSum, sNeed, sChosenB3, sNeed);

    unsigned int thresh = ((unsigned int)prefix2 << 10) | (unsigned int)sChosenB3;
    int* dst = topPools + (long long)t * topK;
    for (int b = threadIdx.x; b < nv; b += blockDim.x)
    {
        unsigned int bits = (unsigned int)__float_as_int(fmaxf(sc[b], 0.0f));
        if (bits > thresh)
        {
            int idx = atomicAdd(&sOutCnt, 1);
            if (idx < topK) dst[idx] = b;
        }
    }
    __syncthreads();
    for (int b = threadIdx.x; b < nv; b += blockDim.x)
    {
        if (sOutCnt >= topK) break;
        unsigned int bits = (unsigned int)__float_as_int(fmaxf(sc[b], 0.0f));
        if (bits == thresh)
        {
            int idx = atomicAdd(&sOutCnt, 1);
            if (idx < topK) dst[idx] = b;
        }
    }
}

// QSA Sparse + Dense Gated Flash Attention (headDim=256, 8 warps/block, 1 block per (t, h))
// If (pos + 1) / 4 <= topKPools (512): attends densely to 0 .. pos!
// Else: attends to topPools[t, 0..511]*4 + (0..3) AND tail positions (nv*4 .. pos)!
extern "C" __global__ void q4_qsa_attn_fwd(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const __half* const* __restrict__ pagesK,
    const __half* const* __restrict__ pagesV,
    const int* __restrict__ topPools,
    float* __restrict__ out,
    int posBase, int m, int heads, int kvHeads, int headDim, int topKPools, float scale, const int* __restrict__ dPos)
{
    int bh = blockIdx.x;
    if (bh >= m * heads) return;
    int t = bh / heads;
    int h = bh - t * heads;
    int kvh = h / (heads / kvHeads);
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;

    int pos = (dPos ? *dPos : posBase) + t;
    int nKv = pos + 1;
    int nv = nKv >> 2;
    bool sparse = (nv > topKPools);
    int nSel = sparse ? (topKPools * 4 + (nKv & 3)) : nKv;

    __shared__ float sM[8], sL[8], sOut[8][256];

    const float* qp = q + (long long)bh * headDim + lane * 8;
    float qLocal[8];
    #pragma unroll
    for (int e = 0; e < 8; e++) qLocal[e] = qp[e] * scale;

    float m_w = NINF_F, l_w = 0.0f;
    float av[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int* tp = sparse ? (topPools + (long long)t * topKPools) : nullptr;
    const int tailBase = nv << 2;
    const int selPoolsEnd = topKPools << 2;

    for (int idx = warp; idx < nSel; idx += 8)
    {
        int p = !sparse ? idx : (idx < selPoolsEnd ? (tp[idx >> 2] * 4 + (idx & 3)) : (tailBase + (idx - selPoolsEnd)));
        int pg = p >> 8;
        long long off = ((long long)kvh * KV_PAGE_SIZE + (p & 255)) * headDim + lane * 8;

        uint4 k4 = *reinterpret_cast<const uint4*>(pagesK[pg] + off);
        const __half2* k2 = reinterpret_cast<const __half2*>(&k4);
        float dot = 0.0f;
        #pragma unroll
        for (int e = 0; e < 4; e++)
        {
            float2 kf = __half22float2(k2[e]);
            dot += qLocal[2 * e] * kf.x + qLocal[2 * e + 1] * kf.y;
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, o);
        float score = __shfl_sync(0xffffffffu, dot, 0);

        float alpha, w;
        if (score > m_w)
        {
            alpha = (m_w == NINF_F) ? 0.0f : expf(m_w - score);
            w = 1.0f;
            m_w = score;
        }
        else
        {
            alpha = 1.0f;
            w = expf(score - m_w);
        }
        l_w = l_w * alpha + w;

        uint4 v4 = *reinterpret_cast<const uint4*>(pagesV[pg] + off);
        const __half2* v2 = reinterpret_cast<const __half2*>(&v4);
        #pragma unroll
        for (int e = 0; e < 4; e++)
        {
            float2 vf = __half22float2(v2[e]);
            av[2 * e]     = av[2 * e]     * alpha + w * vf.x;
            av[2 * e + 1] = av[2 * e + 1] * alpha + w * vf.y;
        }
    }

    if (lane == 0) { sM[warp] = m_w; sL[warp] = l_w; }
    #pragma unroll
    for (int e = 0; e < 8; e++) sOut[warp][lane * 8 + e] = av[e];
    __syncthreads();

    float mMax = NINF_F;
    for (int w = 0; w < 8; w++) mMax = fmaxf(mMax, sM[w]);
    float lTot = 0.0f;
    float wScale[8];
    for (int w = 0; w < 8; w++)
    {
        float ws = (sM[w] == NINF_F) ? 0.0f : expf(sM[w] - mMax) * sL[w];
        wScale[w] = (sM[w] == NINF_F) ? 0.0f : expf(sM[w] - mMax);
        lTot += ws;
    }
    float invL = (lTot > 0.0f) ? (1.0f / lTot) : 0.0f;

    float* dst = out + (long long)bh * headDim;
    const float* gp = gate + (long long)bh * headDim;
    int d = threadIdx.x;
    float sum = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; w++) sum += sOut[w][d] * wScale[w];
    dst[d] = sum * invL * sigmoidF(gp[d]);
}

// Fast shared-KV QSA attention for GQA=8 (1 block handles all 8 Q-heads sharing 1 KV-head -> 8x less KV DRAM traffic!)
// Split-K decode/MTP-verify: Grid = (nSplits, m, kvHeads), Block = 256 (8 warps = 8 Q-heads).
// partial layout: [m, heads, nSplits, 2 + 256] F32 (m_w, l_w, o[0..255]), nSplits <= 40.
extern "C" __global__ void q4_qsa_attn_split(
    const float* __restrict__ q,
    const __half* const* __restrict__ pagesK,
    const __half* const* __restrict__ pagesV,
    const int* __restrict__ topPools,
    float* __restrict__ partial,
    int posBase, int m, int heads, int kvHeads, int headDim, int topKPools, float scale, const int* __restrict__ dPos, int nSplits)
{
    const int split = blockIdx.x; // 0..nSplits-1
    const int t = blockIdx.y;
    const int kvh = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gqa = heads / kvHeads; // 8

    __shared__ __half sK[8][256];
    __shared__ __half sV[8][256];

    const int pos = (dPos ? *dPos : posBase) + t;
    const int nKv = pos + 1;
    const int nv = nKv >> 2;
    const bool sparse = (nv > topKPools);
    const int nSel = sparse ? (topKPools * 4 + (nKv & 3)) : nKv;
    const int* tp = sparse ? (topPools + (long long)t * topKPools) : nullptr;
    const int tailBase = nv << 2;
    const int selPoolsEnd = topKPools << 2;

    const int h = kvh * gqa + warp;
    const float* qp = q + ((long long)t * heads + h) * headDim + lane * 8;
    float qLocal[8];
    #pragma unroll
    for (int e = 0; e < 8; e++) qLocal[e] = qp[e] * scale;

    float m_w = NINF_F, l_w = 0.0f;
    float av[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int splitStride = nSplits * 8;
    for (int idx0 = split * 8; idx0 < nSel; idx0 += splitStride)
    {
        int idxLoad = idx0 + warp;
        if (idxLoad < nSel)
        {
            int p = !sparse ? idxLoad : (idxLoad < selPoolsEnd ? (tp[idxLoad >> 2] * 4 + (idxLoad & 3)) : (tailBase + (idxLoad - selPoolsEnd)));
            int pg = p >> 8;
            long long off = ((long long)kvh * KV_PAGE_SIZE + (p & 255)) * headDim + lane * 8;
            *reinterpret_cast<uint4*>(&sK[warp][lane * 8]) = *reinterpret_cast<const uint4*>(pagesK[pg] + off);
            *reinterpret_cast<uint4*>(&sV[warp][lane * 8]) = *reinterpret_cast<const uint4*>(pagesV[pg] + off);
        }
        __syncthreads();

        int cnt = min(8, nSel - idx0);
        for (int j = 0; j < cnt; j++)
        {
            uint4 k4 = *reinterpret_cast<const uint4*>(&sK[j][lane * 8]);
            const __half2* k2 = reinterpret_cast<const __half2*>(&k4);
            float dot = 0.0f;
            #pragma unroll
            for (int e = 0; e < 4; e++)
            {
                float2 kf = __half22float2(k2[e]);
                dot += qLocal[2 * e] * kf.x + qLocal[2 * e + 1] * kf.y;
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, o);
            float score = __shfl_sync(0xffffffffu, dot, 0);

            float alpha, w;
            if (score > m_w)
            {
                alpha = (m_w == NINF_F) ? 0.0f : expf(m_w - score);
                w = 1.0f;
                m_w = score;
            }
            else
            {
                alpha = 1.0f;
                w = expf(score - m_w);
            }
            l_w = l_w * alpha + w;

            uint4 v4 = *reinterpret_cast<const uint4*>(&sV[j][lane * 8]);
            const __half2* v2 = reinterpret_cast<const __half2*>(&v4);
            #pragma unroll
            for (int e = 0; e < 4; e++)
            {
                float2 vf = __half22float2(v2[e]);
                av[2 * e]     = av[2 * e]     * alpha + w * vf.x;
                av[2 * e + 1] = av[2 * e + 1] * alpha + w * vf.y;
            }
        }
        __syncthreads();
    }

    float* pDst = partial + ((((long long)t * heads + h) * nSplits + split) * 260);
    if (lane == 0) { pDst[0] = m_w; pDst[1] = l_w; }
    *reinterpret_cast<float4*>(pDst + 4 + lane * 8) = make_float4(av[0], av[1], av[2], av[3]);
    *reinterpret_cast<float4*>(pDst + 4 + lane * 8 + 4) = make_float4(av[4], av[5], av[6], av[7]);
}

// Reduce nSplits splits + apply sigmoid(gate): Grid = m * heads, Block = 256.
extern "C" __global__ void q4_qsa_attn_reduce(
    const float* __restrict__ partial,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int m, int heads, int headDim, int nSplits)
{
    int bh = blockIdx.x;
    if (bh >= m * heads) return;
    int d = threadIdx.x;
    __shared__ float sM[40], sL[40];
    const float* pBase = partial + (long long)bh * nSplits * 260;
    if (d < nSplits)
    {
        sM[d] = pBase[d * 260 + 0];
        sL[d] = pBase[d * 260 + 1];
    }
    __syncthreads();

    float mMax = NINF_F;
    for (int s = 0; s < nSplits; s++) mMax = fmaxf(mMax, sM[s]);

    float lTot = 0.0f;
    float sum = 0.0f;
    for (int s = 0; s < nSplits; s++)
    {
        float ws = (sM[s] == NINF_F) ? 0.0f : expf(sM[s] - mMax);
        lTot += ws * sL[s];
        sum += ws * pBase[s * 260 + 4 + d];
    }
    float invL = (lTot > 0.0f) ? (1.0f / lTot) : 0.0f;
    out[(long long)bh * headDim + d] = sum * invL * sigmoidF(gate[(long long)bh * headDim + d]);
}

// Prefill shared-KV QSA attention for GQA=8: Grid = (m, kvHeads), Block = 256 (8 warps = 8 Q-heads).
extern "C" __global__ void q4_qsa_attn_prefill(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const __half* const* __restrict__ pagesK,
    const __half* const* __restrict__ pagesV,
    const int* __restrict__ topPools,
    float* __restrict__ out,
    int posBase, int m, int heads, int kvHeads, int headDim, int topKPools, float scale)
{
    const int t = blockIdx.x;
    const int kvh = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gqa = heads / kvHeads; // 8

    __shared__ __half sK[8][256];
    __shared__ __half sV[8][256];

    const int pos = posBase + t;
    const int nKv = pos + 1;
    const int nv = nKv >> 2;
    const bool sparse = (nv > topKPools);
    const int nSel = sparse ? (topKPools * 4 + (nKv & 3)) : nKv;
    const int* tp = sparse ? (topPools + (long long)t * topKPools) : nullptr;
    const int tailBase = nv << 2;
    const int selPoolsEnd = topKPools << 2;

    const int h = kvh * gqa + warp;
    const long long bh = (long long)t * heads + h;
    const float* qp = q + bh * headDim + lane * 8;
    float qLocal[8];
    #pragma unroll
    for (int e = 0; e < 8; e++) qLocal[e] = qp[e] * scale;

    float m_w = NINF_F, l_w = 0.0f;
    float av[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int idx0 = 0; idx0 < nSel; idx0 += 8)
    {
        int idxLoad = idx0 + warp;
        if (idxLoad < nSel)
        {
            int p = !sparse ? idxLoad : (idxLoad < selPoolsEnd ? (tp[idxLoad >> 2] * 4 + (idxLoad & 3)) : (tailBase + (idxLoad - selPoolsEnd)));
            int pg = p >> 8;
            long long off = ((long long)kvh * KV_PAGE_SIZE + (p & 255)) * headDim + lane * 8;
            *reinterpret_cast<uint4*>(&sK[warp][lane * 8]) = *reinterpret_cast<const uint4*>(pagesK[pg] + off);
            *reinterpret_cast<uint4*>(&sV[warp][lane * 8]) = *reinterpret_cast<const uint4*>(pagesV[pg] + off);
        }
        __syncthreads();

        int cnt = min(8, nSel - idx0);
        for (int j = 0; j < cnt; j++)
        {
            uint4 k4 = *reinterpret_cast<const uint4*>(&sK[j][lane * 8]);
            const __half2* k2 = reinterpret_cast<const __half2*>(&k4);
            float dot = 0.0f;
            #pragma unroll
            for (int e = 0; e < 4; e++)
            {
                float2 kf = __half22float2(k2[e]);
                dot += qLocal[2 * e] * kf.x + qLocal[2 * e + 1] * kf.y;
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, o);
            float score = __shfl_sync(0xffffffffu, dot, 0);

            float alpha, w;
            if (score > m_w)
            {
                alpha = (m_w == NINF_F) ? 0.0f : expf(m_w - score);
                w = 1.0f;
                m_w = score;
            }
            else
            {
                alpha = 1.0f;
                w = expf(score - m_w);
            }
            l_w = l_w * alpha + w;

            uint4 v4 = *reinterpret_cast<const uint4*>(&sV[j][lane * 8]);
            const __half2* v2 = reinterpret_cast<const __half2*>(&v4);
            #pragma unroll
            for (int e = 0; e < 4; e++)
            {
                float2 vf = __half22float2(v2[e]);
                av[2 * e]     = av[2 * e]     * alpha + w * vf.x;
                av[2 * e + 1] = av[2 * e + 1] * alpha + w * vf.y;
            }
        }
        __syncthreads();
    }

    float invL = (l_w > 0.0f) ? (1.0f / l_w) : 0.0f;
    const float* gp = gate + bh * headDim + lane * 8;
    float* dst = out + bh * headDim + lane * 8;
    #pragma unroll
    for (int e = 0; e < 8; e++)
        dst[e] = av[e] * invL * sigmoidF(gp[e]);
}

// Tensor-Core (sm_75 m16n8k8 + ldmatrix.trans) Prefill QSA Sparse Attention for GQA=8, headDim=256!
// Grid = (m, kvHeads), Block = 128 (4 warps). 64-key tiles with block online softmax!
extern "C" __global__ void q4_qsa_attn_prefill_tc(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const __half* const* __restrict__ pagesK,
    const __half* const* __restrict__ pagesV,
    const int* __restrict__ topPools,
    float* __restrict__ out,
    int posBase, int m, int heads, int kvHeads, int headDim, int topKPools, float scale)
{
    const int t = blockIdx.x;
    const int kvh = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int lane16 = lane & 15;
    const int lane8 = lane & 7;

    __shared__ __half sQ[8][264];
    __shared__ __half sKV[64][136];
    __shared__ float sS[8][64];
    __shared__ __half sP[8][64];
    __shared__ float sM[8], sL[8], sAlpha[8];
    __shared__ int sPos[64];

    const int pos = posBase + t;
    const int nKv = pos + 1;
    const int nv = nKv >> 2;
    const bool sparse = (nv > topKPools);
    const int nSel = sparse ? (topKPools * 4 + (nKv & 3)) : nKv;
    const int* tp = sparse ? (topPools + (long long)t * topKPools) : nullptr;
    const int tailBase = nv << 2;
    const int selPoolsEnd = topKPools << 2;

    // Load 8 Q-heads * 256 dims (pre-scaled) into sQ[8][264]
    const float* qBase = q + ((long long)t * heads + kvh * 8) * 256;
    for (int i = threadIdx.x; i < 8 * 256; i += 128)
    {
        int h = i >> 8;
        int d = i & 255;
        sQ[h][d] = __float2half_rn(qBase[i] * scale);
    }
    if (threadIdx.x < 8) { sM[threadIdx.x] = NINF_F; sL[threadIdx.x] = 0.0f; }
    __syncthreads();

    float accO[2][2][4];
    #pragma unroll
    for (int dh = 0; dh < 2; dh++)
        #pragma unroll
        for (int mt = 0; mt < 2; mt++)
            #pragma unroll
            for (int i = 0; i < 4; i++) accO[dh][mt][i] = 0.0f;

    const int kBase = warp * 16;

    for (int idx0 = 0; idx0 < nSel; idx0 += 64)
    {
        int cnt = min(64, nSel - idx0);
        if (threadIdx.x < 64)
        {
            int idxLoad = idx0 + threadIdx.x;
            int p = -1;
            if (idxLoad < nSel)
                p = !sparse ? idxLoad : (idxLoad < selPoolsEnd ? (tp[idxLoad >> 2] * 4 + (idxLoad & 3)) : (tailBase + (idxLoad - selPoolsEnd)));
            sPos[threadIdx.x] = p;
        }
        __syncthreads();

        // Phase 1: S = K @ Q^T (64 x 8) across 2 halves of headDim (128 each)
        float accS[4] = {0.f, 0.f, 0.f, 0.f};
        for (int dh = 0; dh < 2; dh++)
        {
            int dOff = dh * 128;
            #pragma unroll
            for (int u = threadIdx.x; u < 1024; u += 128)
            {
                int r = u >> 4;
                int c8 = (u & 15) << 3;
                int p = sPos[r];
                uint4 v = make_uint4(0, 0, 0, 0);
                if (p >= 0)
                {
                    int pg = p >> 8;
                    long long off = ((long long)kvh * KV_PAGE_SIZE + (p & 255)) * 256 + dOff + c8;
                    v = *reinterpret_cast<const uint4*>(pagesK[pg] + off);
                }
                *reinterpret_cast<uint4*>(&sKV[r][c8]) = v;
            }
            __syncthreads();

            #pragma unroll
            for (int kk = 0; kk < 128; kk += 8)
            {
                unsigned int a0, a1, b0;
                unsigned int addrA = (unsigned int)__cvta_generic_to_shared(&sKV[kBase + lane16][kk]);
                unsigned int addrB = (unsigned int)__cvta_generic_to_shared(&sQ[lane8][dOff + kk]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(a0), "=r"(a1) : "r"(addrA));
                asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];\n" : "=r"(b0) : "r"(addrB));
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                    : "+f"(accS[0]), "+f"(accS[1]), "+f"(accS[2]), "+f"(accS[3]) : "r"(a0), "r"(a1), "r"(b0));
            }
            __syncthreads();
        }

        {
            int key0 = kBase + gid, key1 = key0 + 8;
            int h0 = tid * 2;
            sS[h0 + 0][key0] = accS[0];
            sS[h0 + 1][key0] = accS[1];
            sS[h0 + 0][key1] = accS[2];
            sS[h0 + 1][key1] = accS[3];
        }
        __syncthreads();

        // Phase 2: Online block softmax over 64 keys (4 warps x 2 heads = 8 heads)
        #pragma unroll
        for (int kh = 0; kh < 2; kh++)
        {
            int h = warp * 2 + kh;
            int k0 = lane, k1 = lane + 32;
            float v0 = (k0 < cnt) ? sS[h][k0] : NINF_F;
            float v1 = (k1 < cnt) ? sS[h][k1] : NINF_F;
            float mx = fmaxf(v0, v1);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            float mOld = sM[h];
            float mNew = fmaxf(mOld, mx);
            float alpha = (mOld == NINF_F) ? 0.0f : expf(mOld - mNew);
            float p0 = (k0 < cnt) ? expf(v0 - mNew) : 0.0f;
            float p1 = (k1 < cnt) ? expf(v1 - mNew) : 0.0f;
            float sumP = warp_sum(p0 + p1);
            sP[h][k0] = __float2half_rn(p0);
            sP[h][k1] = __float2half_rn(p1);
            if (lane == 0)
            {
                sM[h] = mNew;
                sL[h] = sL[h] * alpha + sumP;
                sAlpha[h] = alpha;
            }
        }
        __syncthreads();

        // Rescale accO once per 64-key tile
        float al0 = sAlpha[tid * 2 + 0];
        float al1 = sAlpha[tid * 2 + 1];
        #pragma unroll
        for (int dh = 0; dh < 2; dh++)
            #pragma unroll
            for (int mt = 0; mt < 2; mt++)
            {
                accO[dh][mt][0] *= al0; accO[dh][mt][1] *= al1;
                accO[dh][mt][2] *= al0; accO[dh][mt][3] *= al1;
            }

        // Phase 3: O += V^T @ P^T (256 x 8) across 2 halves of headDim
        for (int dh = 0; dh < 2; dh++)
        {
            int dOff = dh * 128;
            #pragma unroll
            for (int u = threadIdx.x; u < 1024; u += 128)
            {
                int r = u >> 4;
                int c8 = (u & 15) << 3;
                int p = sPos[r];
                uint4 v = make_uint4(0, 0, 0, 0);
                if (p >= 0)
                {
                    int pg = p >> 8;
                    long long off = ((long long)kvh * KV_PAGE_SIZE + (p & 255)) * 256 + dOff + c8;
                    v = *reinterpret_cast<const uint4*>(pagesV[pg] + off);
                }
                *reinterpret_cast<uint4*>(&sKV[r][c8]) = v;
            }
            __syncthreads();

            int dOffW = warp * 32;
            int colBit = (lane & 8) ? 8 : 0;
            #pragma unroll
            for (int kk = 0; kk < 64; kk += 8)
            {
                unsigned int b0;
                unsigned int addrB = (unsigned int)__cvta_generic_to_shared(&sP[lane8][kk]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];\n" : "=r"(b0) : "r"(addrB));

                #pragma unroll
                for (int mt = 0; mt < 2; mt++)
                {
                    unsigned int a0, a1;
                    int dBase = dOffW + mt * 16;
                    unsigned int addrA = (unsigned int)__cvta_generic_to_shared(&sKV[kk + lane8][dBase + colBit]);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(a0), "=r"(a1) : "r"(addrA));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                        : "+f"(accO[dh][mt][0]), "+f"(accO[dh][mt][1]), "+f"(accO[dh][mt][2]), "+f"(accO[dh][mt][3]) : "r"(a0), "r"(a1), "r"(b0));
                }
            }
            __syncthreads();
        }
    }

    if (threadIdx.x < 8)
        sAlpha[threadIdx.x] = (sL[threadIdx.x] > 0.0f) ? (1.0f / sL[threadIdx.x]) : 0.0f;
    __syncthreads();

    float invL0 = sAlpha[tid * 2 + 0];
    float invL1 = sAlpha[tid * 2 + 1];
    int h0 = kvh * 8 + tid * 2;
    long long b0 = ((long long)t * heads + h0) * 256;
    long long b1 = ((long long)t * heads + h0 + 1) * 256;
    #pragma unroll
    for (int dh = 0; dh < 2; dh++)
    {
        #pragma unroll
        for (int mt = 0; mt < 2; mt++)
        {
            int d0 = dh * 128 + warp * 32 + mt * 16 + gid;
            int d1 = d0 + 8;
            out[b0 + d0] = accO[dh][mt][0] * invL0 * sigmoidF(gate[b0 + d0]);
            out[b1 + d0] = accO[dh][mt][1] * invL1 * sigmoidF(gate[b1 + d0]);
            out[b0 + d1] = accO[dh][mt][2] * invL0 * sigmoidF(gate[b0 + d1]);
            out[b1 + d1] = accO[dh][mt][3] * invL1 * sigmoidF(gate[b1 + d1]);
        }
    }
}

// Batched greedy argmax + top-2 value: Grid = m, Block = 1024.
// Writes packed (bestIdx, float_as_int(bestVal), float_as_int(secondVal)) per row into outPairs[3 * m]
// for single DtoH readback and zero-cost MTP draft confidence early stopping.
extern "C" __global__ void q4_argmax_batch(
    const float* __restrict__ logits,
    int n,
    int* __restrict__ outPairs)
{
    int row = blockIdx.x;
    const float* lp = logits + (long long)row * n;
    __shared__ float sv1[32], sv2[32];
    __shared__ int si1[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    float bv1 = NINF_F, bv2 = NINF_F;
    int bi1 = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
    {
        float v = lp[i];
        if (v > bv1) { bv2 = bv1; bv1 = v; bi1 = i; }
        else if (v > bv2) { bv2 = v; }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
    {
        float ov1 = __shfl_down_sync(0xffffffffu, bv1, o);
        float ov2 = __shfl_down_sync(0xffffffffu, bv2, o);
        int oi1 = __shfl_down_sync(0xffffffffu, bi1, o);
        if (ov1 > bv1 || (ov1 == bv1 && oi1 < bi1)) { bv2 = fmaxf(bv1, ov2); bv1 = ov1; bi1 = oi1; }
        else { bv2 = fmaxf(bv2, ov1); }
    }
    if (lane == 0) { sv1[wid] = bv1; sv2[wid] = bv2; si1[wid] = bi1; }
    __syncthreads();
    if (wid == 0)
    {
        int nw = (int)(blockDim.x >> 5);
        bv1 = (lane < nw) ? sv1[lane] : NINF_F;
        bv2 = (lane < nw) ? sv2[lane] : NINF_F;
        bi1 = (lane < nw) ? si1[lane] : 0x7fffffff;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1)
        {
            float ov1 = __shfl_down_sync(0xffffffffu, bv1, o);
            float ov2 = __shfl_down_sync(0xffffffffu, bv2, o);
            int oi1 = __shfl_down_sync(0xffffffffu, bi1, o);
            if (ov1 > bv1 || (ov1 == bv1 && oi1 < bi1)) { bv2 = fmaxf(bv1, ov2); bv1 = ov1; bi1 = oi1; }
            else { bv2 = fmaxf(bv2, ov1); }
        }
        if (lane == 0)
        {
            outPairs[row * 3 + 0] = bi1;
            outPairs[row * 3 + 1] = __float_as_int(bv1);
            outPairs[row * 3 + 2] = __float_as_int(bv2);
        }
    }
}

// Final top-2 reduction over block-argmax triples produced by q4_gemv_dp4a_q4_0_2p_argmax_m1: Grid = 1, Block = 1024.
extern "C" __global__ void q4_argmax_triples_reduce(
    const int* __restrict__ triples,
    int nTriples,
    int* __restrict__ outPairs)
{
    __shared__ float sv1[32], sv2[32];
    __shared__ int si1[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    float bv1 = NINF_F, bv2 = NINF_F;
    int bi1 = 0x7fffffff;
    for (int i = threadIdx.x; i < nTriples; i += blockDim.x)
    {
        int ti1 = triples[i * 3 + 0];
        float tv1 = __int_as_float(triples[i * 3 + 1]);
        float tv2 = __int_as_float(triples[i * 3 + 2]);
        if (tv1 > bv1 || (tv1 == bv1 && ti1 < bi1)) { bv2 = fmaxf(bv1, tv2); bv1 = tv1; bi1 = ti1; }
        else { bv2 = fmaxf(bv2, tv1); }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
    {
        float ov1 = __shfl_down_sync(0xffffffffu, bv1, o);
        float ov2 = __shfl_down_sync(0xffffffffu, bv2, o);
        int oi1 = __shfl_down_sync(0xffffffffu, bi1, o);
        if (ov1 > bv1 || (ov1 == bv1 && oi1 < bi1)) { bv2 = fmaxf(bv1, ov2); bv1 = ov1; bi1 = oi1; }
        else { bv2 = fmaxf(bv2, ov1); }
    }
    if (lane == 0) { sv1[wid] = bv1; sv2[wid] = bv2; si1[wid] = bi1; }
    __syncthreads();
    if (wid == 0)
    {
        int nw = (int)(blockDim.x >> 5);
        bv1 = (lane < nw) ? sv1[lane] : NINF_F;
        bv2 = (lane < nw) ? sv2[lane] : NINF_F;
        bi1 = (lane < nw) ? si1[lane] : 0x7fffffff;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1)
        {
            float ov1 = __shfl_down_sync(0xffffffffu, bv1, o);
            float ov2 = __shfl_down_sync(0xffffffffu, bv2, o);
            int oi1 = __shfl_down_sync(0xffffffffu, bi1, o);
            if (ov1 > bv1 || (ov1 == bv1 && oi1 < bi1)) { bv2 = fmaxf(bv1, ov2); bv1 = ov1; bi1 = oi1; }
            else { bv2 = fmaxf(bv2, ov1); }
        }
        if (lane == 0)
        {
            outPairs[0] = bi1;
            outPairs[1] = __float_as_int(bv1);
            outPairs[2] = __float_as_int(bv2);
        }
    }
}
