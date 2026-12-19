// Quantized GEMV: y[r] = sum_c dequant(W[r, c]) * x[c]   (f32 accumulate).
// Type-specialized: one compiled kernel per quant type (no per-element branch),
// 4-way unrolled inner loop for memory-level parallelism, forced-inline dequant.
// One block per output row; threads stride the input dimension.
#include <cuda_fp16.h>

typedef unsigned char uint8_t;
typedef signed char int8_t;

#define QT_F32   0
#define QT_F16   1
#define QT_Q4_0  2
#define QT_Q4_1  3
#define QT_Q5_0  6
#define QT_Q5_1  7
#define QT_Q8_0  8
#define QT_Q4_K  12
#define QT_Q5_K  13
#define QT_Q6_K  14

__device__ __forceinline__ unsigned int rd32(const uint8_t* p)
{
    return (unsigned int)p[0] | ((unsigned int)p[1] << 8) | ((unsigned int)p[2] << 16) | ((unsigned int)p[3] << 24);
}

__device__ __forceinline__ float h2f(__half h) { return __half2float(h); }

__device__ __forceinline__ int get_scale_min_k4(const uint8_t* s, int index)
{
    if (index < 4)
        return s[index] & 0x3F;
    return (s[index + 4] & 0x0F) | ((s[index - 4] >> 6) << 4);
}

__device__ __forceinline__ int get_min_k4(const uint8_t* s, int index)
{
    if (index < 4)
        return s[index + 4] & 0x3F;
    return (s[index + 4] >> 4) | ((s[index] >> 6) << 4);
}

// ---- per-type forced-inline single-element dequant (exact mirrors of the
//      llama.cpp-parity-tested qvalue_at, but with the type known at compile time) ----

template<int QT>
__device__ __forceinline__ float deq1(const uint8_t* row, int col)
{
    if (QT == QT_F32)
        return __ldg(reinterpret_cast<const float*>(row) + col);
    if (QT == QT_F16)
        return h2f(__ldg(reinterpret_cast<const __half*>(row) + col));

    if (QT == QT_Q4_0)
    {
        const uint8_t* block = row + (col >> 5) * 18;
        float d = h2f(*reinterpret_cast<const __half*>(block));
        int lane = col & 31;
        uint8_t packed = block[2 + (lane & 15)];
        int v = lane < 16 ? (packed & 0x0F) : (packed >> 4);
        return d * (float)(v - 8);
    }

    if (QT == QT_Q4_1)
    {
        const uint8_t* block = row + (col >> 5) * 20;
        float d = h2f(*reinterpret_cast<const __half*>(block));
        float m = h2f(*reinterpret_cast<const __half*>(block + 2));
        int lane = col & 31;
        uint8_t packed = block[4 + (lane & 15)];
        int v = lane < 16 ? (packed & 0x0F) : (packed >> 4);
        return d * (float)v + m;
    }

    if (QT == QT_Q5_0)
    {
        const uint8_t* block = row + (col >> 5) * 22;
        float d = h2f(*reinterpret_cast<const __half*>(block));
        unsigned int qh = rd32(block + 2);
        int lane = col & 31;
        uint8_t packed = block[6 + (lane & 15)];
        int qhbit = (qh >> lane) & 1;
        int v = (lane < 16 ? (packed & 0x0F) : (packed >> 4)) | (qhbit << 4);
        return d * (float)(v - 16);
    }

    if (QT == QT_Q5_1)
    {
        const uint8_t* block = row + (col >> 5) * 24;
        float d = h2f(*reinterpret_cast<const __half*>(block));
        float m = h2f(*reinterpret_cast<const __half*>(block + 2));
        unsigned int qh = rd32(block + 4);
        int lane = col & 31;
        uint8_t packed = block[8 + (lane & 15)];
        int qhbit = (qh >> lane) & 1;
        int v = (lane < 16 ? (packed & 0x0F) : (packed >> 4)) | (qhbit << 4);
        return d * (float)v + m;
    }

    if (QT == QT_Q8_0)
    {
        const uint8_t* block = row + (col >> 5) * 34;
        float d = h2f(*reinterpret_cast<const __half*>(block));
        const int8_t* qs = reinterpret_cast<const int8_t*>(block + 2);
        return d * (float)qs[col & 31];
    }

    if (QT == QT_Q4_K)
    {
        const uint8_t* block = row + (col >> 8) * 144;
        int t = col & 255;
        float d = h2f(*reinterpret_cast<const __half*>(block));
        float dmin = h2f(*reinterpret_cast<const __half*>(block + 2));
        const uint8_t* scales = block + 4;
        const uint8_t* qs = block + 16;
        int pair = t >> 6;
        int pos = t & 63;
        int is_odd = pos >> 5;
        int j = pos & 31;
        int sub = pair * 2 + is_odd;
        int sc = get_scale_min_k4(scales, sub);
        int m = get_min_k4(scales, sub);
        uint8_t packed = qs[pair * 32 + j];
        int v = is_odd ? (packed >> 4) : (packed & 0x0F);
        return d * (float)sc * (float)v - dmin * (float)m;
    }

    if (QT == QT_Q5_K)
    {
        const uint8_t* block = row + (col >> 8) * 176;
        int t = col & 255;
        float d = h2f(*reinterpret_cast<const __half*>(block));
        float dmin = h2f(*reinterpret_cast<const __half*>(block + 2));
        const uint8_t* scales = block + 4;
        const uint8_t* qh = block + 16;
        const uint8_t* qs = block + 48;
        int sub = t >> 5;
        int pos = t & 31;
        int pair = sub >> 1;
        int sc = get_scale_min_k4(scales, sub);
        int m = get_min_k4(scales, sub);
        uint8_t packed = qs[pair * 32 + pos];
        int bit = (qh[pos] >> sub) & 1;
        int v = ((sub & 1) ? (packed >> 4) : (packed & 0x0F)) | (bit << 4);
        return d * (float)sc * (float)v - dmin * (float)m;
    }

    if (QT == QT_Q6_K)
    {
        const uint8_t* block = row + (col >> 8) * 210;
        int t = col & 255;
        const uint8_t* ql = block;
        const uint8_t* qh = block + 128;
        const int8_t* scales = reinterpret_cast<const int8_t*>(block + 192);
        float d = h2f(*reinterpret_cast<const __half*>(block + 208));
        int half_idx = t >> 7;
        int pos = t & 127;
        const uint8_t* ql_half = ql + half_idx * 64;
        const uint8_t* qh_half = qh + half_idx * 32;
        const int8_t* sc_half = scales + half_idx * 8;
        int group = pos >> 5;
        int l = pos & 31;
        int q;
        if (group == 0)
            q = ((ql_half[l] & 0x0F) | (((qh_half[l] >> 0) & 3) << 4)) - 32;
        else if (group == 1)
            q = ((ql_half[l + 32] & 0x0F) | (((qh_half[l] >> 2) & 3) << 4)) - 32;
        else if (group == 2)
            q = ((ql_half[l] >> 4) | (((qh_half[l] >> 4) & 3) << 4)) - 32;
        else
            q = ((ql_half[l + 32] >> 4) | (((qh_half[l] >> 6) & 3) << 4)) - 32;
        int isc = l >> 4;
        return d * (float)sc_half[isc + group * 2] * (float)q;
    }

    return 0.0f;
}

// ---- GEMV body: block-per-row, N-way unrolled for MLP ----
template<int QT, int UNROLL>
__device__ __forceinline__ void gemv_impl(const uint8_t* __restrict__ W, const float* __restrict__ x,
                                          float* __restrict__ y, int rows, int cols, long long rowBytes)
{
    int row = blockIdx.x;
    if (row >= rows) return;
    const uint8_t* w = W + (long long)row * rowBytes;

    float acc = 0.0f;
    float a[UNROLL];
    #pragma unroll
    for (int u = 0; u < UNROLL; u++) a[u] = 0.0f;
    int c = threadIdx.x;
    const int stride = blockDim.x;

    for (; c + (UNROLL - 1) * stride < cols; c += UNROLL * stride)
    {
        #pragma unroll
        for (int u = 0; u < UNROLL; u++)
            a[u] += deq1<QT>(w, c + u * stride) * __ldg(x + c + u * stride);
    }
    for (; c < cols; c += stride)
        a[0] += deq1<QT>(w, c) * __ldg(x + c);

    #pragma unroll
    for (int u = 1; u < UNROLL; u++) acc += a[u];
    acc += a[0];

    // warp reduce
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, o);

    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = acc;
    __syncthreads();

    if (wid == 0)
    {
        int nwarp = (int)(blockDim.x >> 5);
        acc = (lane < nwarp) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, o);
        if (lane == 0) y[row] = acc;
    }
}

#define DEFINE_GEMV(NAME, QT, UNROLL) \
extern "C" __global__ void NAME(const uint8_t* __restrict__ W, const float* __restrict__ x, \
                                float* __restrict__ y, int rows, int cols, long long rowBytes) \
{ \
    gemv_impl<QT, UNROLL>(W, x, y, rows, cols, rowBytes); \
}

DEFINE_GEMV(gemv_f32,   QT_F32, 4)
DEFINE_GEMV(gemv_f16,   QT_F16, 4)
DEFINE_GEMV(gemv_q4_0,  QT_Q4_0, 4)
DEFINE_GEMV(gemv_q4_1,  QT_Q4_1, 4)
DEFINE_GEMV(gemv_q5_0,  QT_Q5_0, 4)
DEFINE_GEMV(gemv_q5_1,  QT_Q5_1, 4)
DEFINE_GEMV(gemv_q8_0,  QT_Q8_0, 4)
DEFINE_GEMV(gemv_q4_k,  QT_Q4_K, 4)
DEFINE_GEMV(gemv_q5_k,  QT_Q5_K, 4)
DEFINE_GEMV(gemv_q6_k,  QT_Q6_K, 4)

// experimental variants for benchmarking (not used by the engine yet)
DEFINE_GEMV(gemv_q4_0_u2, QT_Q4_0, 2)
DEFINE_GEMV(gemv_q4_0_u8, QT_Q4_0, 8)
DEFINE_GEMV(gemv_q6_k_u8, QT_Q6_K, 8)
DEFINE_GEMV(gemv_q5_k_u8, QT_Q5_K, 8)

// =====================================================================
// v2: warp-per-row, whole-quant-block loads (coalesced across warp).
// Each warp owns one output row; each thread loads one or more complete
// 32-element quant blocks contiguously, dequantizes, and accumulates.
// A block of NW warps processes NW rows. Far better DRAM coalescing than
// the strided single-column pattern above.
// =====================================================================

// Q4_0: block = 18 bytes (half d, half unused?, 16 packed nibbles), 32 elems.
// Layout per block: [0..1]=d (half), [2..17]=packed qs (16 bytes).
extern "C" __global__ void gemv_q4_0_v2(const uint8_t* __restrict__ W, const float* __restrict__ x,
                                        float* __restrict__ y, int rows, int cols, long long rowBytes)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nwarp = blockDim.x >> 5;
    const int row = blockIdx.x * nwarp + warp;
    if (row >= rows) return;

    const uint8_t* w = W + (long long)row * rowBytes;
    const int nblocks = cols >> 5;   // 32 elems per Q4_0 block

    float acc = 0.0f;
    for (int b = lane; b < nblocks; b += 32)
    {
        const uint8_t* blk = w + b * 18;
        float d = h2f(*reinterpret_cast<const __half*>(blk));
        // load 16 packed bytes as 4x uint32 (coalesced within warp across threads)
        unsigned int q0 = rd32(blk + 2);
        unsigned int q1 = rd32(blk + 6);
        unsigned int q2 = rd32(blk + 10);
        unsigned int q3 = rd32(blk + 14);
        const float* xb = x + b * 32;
        // 32 elements: nibbles 0..15 in low, 16..31 in high of each byte
        #pragma unroll
        for (int k = 0; k < 4; k++)
        {
            unsigned int q = (k == 0) ? q0 : (k == 1) ? q1 : (k == 2) ? q2 : q3;
            #pragma unroll
            for (int j = 0; j < 4; j++)
            {
                int byteIdx = k * 4 + j;          // 0..15
                int lo = (q >> (j * 8)) & 0xFF;
                float vlo = d * (float)((lo & 0x0F) - 8);
                float vhi = d * (float)((lo >> 4) - 8);
                acc += vlo * __ldg(xb + byteIdx) + vhi * __ldg(xb + byteIdx + 16);
            }
        }
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) y[row] = acc;
}

// Pure-streaming ceiling probe: reads W with the same block-strided pattern as
// Q4_0 but does almost no compute — isolates memory-system efficiency.
extern "C" __global__ void gemv_stream(const uint8_t* __restrict__ W, const float* __restrict__ x,
                                       float* __restrict__ y, int rows, int cols, long long rowBytes)
{
    int row = blockIdx.x;
    if (row >= rows) return;
    const uint8_t* w = W + (long long)row * rowBytes;
    float acc = 0.0f;
    int c = threadIdx.x;
    const int stride = blockDim.x;
    for (; c + 3 * stride < cols; c += 4 * stride)
    {
        // mimic Q4_0: read the 18-byte block's scale + a quant byte, plus x
        const uint8_t* b0 = w + (c >> 5) * 18;
        const uint8_t* b1 = w + ((c + stride) >> 5) * 18;
        const uint8_t* b2 = w + ((c + 2 * stride) >> 5) * 18;
        const uint8_t* b3 = w + ((c + 3 * stride) >> 5) * 18;
        acc += (float)(b0[0] ^ b0[2]) + (float)(b1[0] ^ b1[2])
             + (float)(b2[0] ^ b2[2]) + (float)(b3[0] ^ b3[2])
             + __ldg(x + c) + __ldg(x + c + stride) + __ldg(x + c + 2 * stride) + __ldg(x + c + 3 * stride);
    }
    for (; c < cols; c += stride)
        acc += (float)w[c & (rowBytes - 1)] + __ldg(x + c);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, o);
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = acc;
    __syncthreads();
    if (wid == 0)
    {
        int nwarp = (int)(blockDim.x >> 5);
        acc = (lane < nwarp) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, o);
        if (lane == 0) y[row] = acc;
    }
}

// True DRAM bandwidth ceiling: grid-stride a large buffer with 16-byte vectorized
// loads. Interprets the weight buffer as float4. Reports nothing; sums into y[0].
extern "C" __global__ void bw_probe(const float4* __restrict__ buf, long long n4, float* __restrict__ y)
{
    float4 acc = make_float4(0, 0, 0, 0);
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i + 3 * stride < n4; i += 4 * stride)
    {
        float4 a = __ldg(buf + i);
        float4 b = __ldg(buf + i + stride);
        float4 c = __ldg(buf + i + 2 * stride);
        float4 d = __ldg(buf + i + 3 * stride);
        acc.x += a.x + b.x + c.x + d.x;
        acc.y += a.y + b.y + c.y + d.y;
        acc.z += a.z + b.z + c.z + d.z;
        acc.w += a.w + b.w + c.w + d.w;
    }
    for (; i < n4; i += stride) { float4 a = __ldg(buf + i); acc.x += a.x; acc.y += a.y; acc.z += a.z; acc.w += a.w; }
    float s = (acc.x + acc.y) + (acc.z + acc.w);
    if (s == 12345.678f) y[0] = s;   // never true; prevents dead-code elimination
}

// =====================================================================
// smem variant: warp-per-row. BOTH the row's Q4_0 weights AND the input x are
// staged into shared memory with coalesced float4 loads (matching the bw
// probe's access pattern); dequant then reads both from smem, so neither the
// weight nor the activation access is strided/uncoalesced. x is shared by all
// warps in the block (loaded once). Blocks of NW warps process NW rows.
// =====================================================================
extern "C" __global__ void gemv_q4_0_smem(const uint8_t* __restrict__ W, const float* __restrict__ x,
                                          float* __restrict__ y, int rows, int cols, long long rowBytes)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nwarp = blockDim.x >> 5;
    const int row = blockIdx.x * nwarp + warp;
    if (row >= rows) return;

    extern __shared__ unsigned char smem_raw[];
    // layout: [0 .. cols*4)              = x (shared by all warps)
    //         [cols*4 .. + nwarp*slice) = per-warp W row slices
    float* sX = (float*)smem_raw;
    const int slice = (int)((rowBytes + 15) & ~15);      // 16-byte aligned
    uint8_t* sW = smem_raw + cols * 4 + warp * slice;
    const uint8_t* w = W + (long long)row * rowBytes;

    // coalesced load of x (cols floats) into smem — shared across the block
    for (int i = threadIdx.x; i < cols; i += blockDim.x)
        sX[i] = __ldg(x + i);

    // coalesced load of this warp's row into its smem slice as float4
    const int n4 = (int)(rowBytes >> 4);
    const float4* w4 = (const float4*)w;
    float4* sW4 = (float4*)sW;
    for (int i = lane; i < n4; i += 32)
        sW4[i] = __ldg(w4 + i);
    for (int b = n4 * 16 + lane; b < (int)rowBytes; b += 32)   // tail
        sW[b] = w[b];
    __syncthreads();

    const int nblocks = cols >> 5;
    float acc = 0.0f;
    for (int b = lane; b < nblocks; b += 32)
    {
        const uint8_t* blk = sW + b * 18;
        float d = h2f(*reinterpret_cast<const __half*>(blk));
        unsigned int q0 = rd32(blk + 2);
        unsigned int q1 = rd32(blk + 6);
        unsigned int q2 = rd32(blk + 10);
        unsigned int q3 = rd32(blk + 14);
        const float* xb = sX + b * 32;
        #pragma unroll
        for (int k = 0; k < 4; k++)
        {
            unsigned int q = (k == 0) ? q0 : (k == 1) ? q1 : (k == 2) ? q2 : q3;
            #pragma unroll
            for (int j = 0; j < 4; j++)
            {
                int bi = k * 4 + j;
                unsigned int byte = (q >> (j * 8)) & 0xFFu;
                acc += d * (float)((int)(byte & 0x0F) - 8) * xb[bi]
                   + d * (float)((int)(byte >> 4) - 8) * xb[bi + 16];
            }
        }
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) y[row] = acc;
}

// =====================================================================
// smem2 variant: BLOCK-per-row. The row's Q4_0 weights are staged into shared
// memory with coalesced float4 loads; x is read directly from global (which is
// already coalesced in the block-per-row layout). Dequant reads W from smem,
// so the scattered 18-byte global reads of the strided kernel become one
// contiguous vectorized read per row. One block per row => full block reduction.
// =====================================================================
extern "C" __global__ void gemv_q4_0_smem2(const uint8_t* __restrict__ W, const float* __restrict__ x,
                                           float* __restrict__ y, int rows, int cols, long long rowBytes)
{
    const int row = blockIdx.x;
    if (row >= rows) return;
    extern __shared__ unsigned char sW[];
    const uint8_t* w = W + (long long)row * rowBytes;

    // coalesced load of the row into smem as float4
    const int n4 = (int)(rowBytes >> 4);
    const float4* w4 = (const float4*)w;
    float4* sW4 = (float4*)sW;
    for (int i = threadIdx.x; i < n4; i += blockDim.x)
        sW4[i] = __ldg(w4 + i);
    for (int b = n4 * 16 + threadIdx.x; b < (int)rowBytes; b += blockDim.x)   // tail
        sW[b] = w[b];
    __syncthreads();

    // element-wise dequant+dot from smem; x read coalesced from global
    float acc = 0.0f;
    for (int col = threadIdx.x; col < cols; col += blockDim.x)
    {
        const uint8_t* blk = sW + (col >> 5) * 18;
        float d = h2f(*reinterpret_cast<const __half*>(blk));
        int lane = col & 31;
        uint8_t packed = blk[2 + (lane & 15)];
        int v = (lane < 16) ? (packed & 0x0F) : (packed >> 4);
        acc += d * (float)(v - 8) * __ldg(x + col);
    }

    // block reduce
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, o);
    __shared__ float warpSum[32];
    int wl = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (wl == 0) warpSum[wid] = acc;
    __syncthreads();
    if (wid == 0)
    {
        int nwarp = (int)(blockDim.x >> 5);
        acc = (wl < nwarp) ? warpSum[wl] : 0.0f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, o);
        if (wl == 0) y[row] = acc;
    }
}

// Q6_K dequant of one element from a smem-resident 210-byte super-block.
__device__ __forceinline__ float deq_q6_k_smem(const uint8_t* block, int col)
{
    int t = col & 255;
    const uint8_t* ql = block;
    const uint8_t* qh = block + 128;
    const int8_t* scales = reinterpret_cast<const int8_t*>(block + 192);
    float d = h2f(*reinterpret_cast<const __half*>(block + 208));
    int half_idx = t >> 7;
    int pos = t & 127;
    const uint8_t* ql_half = ql + half_idx * 64;
    const uint8_t* qh_half = qh + half_idx * 32;
    const int8_t* sc_half = scales + half_idx * 8;
    int group = pos >> 5;
    int l = pos & 31;
    int q;
    if (group == 0)      q = ((ql_half[l] & 0x0F) | (((qh_half[l] >> 0) & 3) << 4)) - 32;
    else if (group == 1) q = ((ql_half[l + 32] & 0x0F) | (((qh_half[l] >> 2) & 3) << 4)) - 32;
    else if (group == 2) q = ((ql_half[l] >> 4) | (((qh_half[l] >> 4) & 3) << 4)) - 32;
    else                 q = ((ql_half[l + 32] >> 4) | (((qh_half[l] >> 6) & 3) << 4)) - 32;
    int isc = l >> 4;
    return d * (float)sc_half[isc + group * 2] * (float)q;
}

// Block-per-row Q6_K GEMV with the row staged into smem via coalesced loads.
extern "C" __global__ void gemv_q6_k_smem2(const uint8_t* __restrict__ W, const float* __restrict__ x,
                                           float* __restrict__ y, int rows, int cols, long long rowBytes)
{
    const int row = blockIdx.x;
    if (row >= rows) return;
    extern __shared__ unsigned char sW[];
    const uint8_t* w = W + (long long)row * rowBytes;

    // coalesced 4-byte-aligned load of the row into smem (rowBytes may be only 4-aligned)
    const int n32 = (int)(rowBytes >> 2);
    const unsigned int* w32 = (const unsigned int*)w;
    unsigned int* sW32 = (unsigned int*)sW;
    for (int i = threadIdx.x; i < n32; i += blockDim.x)
        sW32[i] = __ldg(w32 + i);
    for (int b = n32 * 4 + threadIdx.x; b < (int)rowBytes; b += blockDim.x)
        sW[b] = w[b];
    __syncthreads();

    float acc = 0.0f;
    for (int col = threadIdx.x; col < cols; col += blockDim.x)
        acc += deq_q6_k_smem(sW + (col >> 8) * 210, col) * __ldg(x + col);

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, o);
    __shared__ float warpSum[32];
    int wl = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (wl == 0) warpSum[wid] = acc;
    __syncthreads();
    if (wid == 0)
    {
        int nwarp = (int)(blockDim.x >> 5);
        acc = (wl < nwarp) ? warpSum[wl] : 0.0f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, o);
        if (wl == 0) y[row] = acc;
    }
}

// =====================================================================
// PLANE-REPACKED WEIGHTS + COALESCED GEMV  (the fast path)
//
// At load time each quantized tensor is repacked into two planes per row:
//   - Q4_0/Q4_1 nibble plane: u32 i holds elements 8i..8i+7 with nibble k
//     = element 8i+k, so a warp reads 32 consecutive u32 (128 B) per step.
//   - Q5_K/Q6_K int8 plane: one byte per element (uint2 j = elements 8j..8j+7).
//   - Scale plane: Q4_0 one d per 32 elems (__half, lossless copy); Q4_1
//     [d,m] per 32 (__half, lossless); Q6_K d*sc per 16 (__half, ~2e-4 rel);
//     Q5_K [d*sc, dmin*m] per 32 stays FLOAT32 — its dequant subtracts dmin*m,
//     and rounding both scales to half amplifies cancellation past parity.
//     Half scales keep Q4 planes byte-identical to the original quant size.
// The GEMV then streams W with fully coalesced vector loads — the same access
// pattern as bw_probe (~250 GB/s ceiling) — instead of scattered 18-byte
// block reads. Warp-per-row: no __syncthreads, warp-shuffle reduce only.
// =====================================================================

// ---- repack: one thread per 32-element quant block ----
extern "C" __global__ void repack_q4_0(const uint8_t* __restrict__ src, uint8_t* __restrict__ nib,
                                       __half* __restrict__ sc, int rows, int cols, long long rowBytes)
{
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int nb = cols >> 5;
    if (tid >= (long long)rows * nb) return;
    long long row = tid / nb;
    int lb = (int)(tid - row * nb);
    const uint8_t* w = src + row * rowBytes + (long long)lb * 18;
    sc[tid] = *reinterpret_cast<const __half*>(w);   // lossless half copy
    unsigned int q0 = rd32(w + 2), q1 = rd32(w + 6), q2 = rd32(w + 10), q3 = rd32(w + 14);
    int u[32];
    #pragma unroll
    for (int e = 0; e < 16; e++)
    {
        unsigned int byte = (e < 4) ? ((q0 >> (8 * e)) & 0xFFu)
                          : (e < 8) ? ((q1 >> (8 * (e - 4))) & 0xFFu)
                          : (e < 12) ? ((q2 >> (8 * (e - 8))) & 0xFFu)
                                     : ((q3 >> (8 * (e - 12))) & 0xFFu);
        u[e] = (int)(byte & 0x0F);
        u[16 + e] = (int)(byte >> 4);
    }
    // new u32 i = elements 8i..8i+7 of the block, nibble k = element 8i+k
    unsigned int* d32 = (unsigned int*)(nib + row * (long long)(cols >> 1) + (long long)lb * 16);
    #pragma unroll
    for (int i = 0; i < 4; i++)
    {
        unsigned int v = 0;
        #pragma unroll
        for (int j = 0; j < 8; j++) v |= ((unsigned int)u[8 * i + j]) << (4 * j);
        d32[i] = v;
    }
}

extern "C" __global__ void repack_q4_1(const uint8_t* __restrict__ src, uint8_t* __restrict__ nib,
                                       __half* __restrict__ sc, int rows, int cols, long long rowBytes)
{
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int nb = cols >> 5;
    if (tid >= (long long)rows * nb) return;
    long long row = tid / nb;
    int lb = (int)(tid - row * nb);
    const uint8_t* w = src + row * rowBytes + (long long)lb * 20;
    sc[2 * tid] = *reinterpret_cast<const __half*>(w);       // lossless half copies
    sc[2 * tid + 1] = *reinterpret_cast<const __half*>(w + 2);
    unsigned int q0 = rd32(w + 4), q1 = rd32(w + 8), q2 = rd32(w + 12), q3 = rd32(w + 16);
    int u[32];
    #pragma unroll
    for (int e = 0; e < 16; e++)
    {
        unsigned int byte = (e < 4) ? ((q0 >> (8 * e)) & 0xFFu)
                          : (e < 8) ? ((q1 >> (8 * (e - 4))) & 0xFFu)
                          : (e < 12) ? ((q2 >> (8 * (e - 8))) & 0xFFu)
                                     : ((q3 >> (8 * (e - 12))) & 0xFFu);
        u[e] = (int)(byte & 0x0F);
        u[16 + e] = (int)(byte >> 4);
    }
    unsigned int* d32 = (unsigned int*)(nib + row * (long long)(cols >> 1) + (long long)lb * 16);
    #pragma unroll
    for (int i = 0; i < 4; i++)
    {
        unsigned int v = 0;
        #pragma unroll
        for (int j = 0; j < 8; j++) v |= ((unsigned int)u[8 * i + j]) << (4 * j);
        d32[i] = v;
    }
}

// ---- repack: one thread per 256-element super-block (Q5_K / Q6_K) ----
extern "C" __global__ void repack_q5_k_i8(const uint8_t* __restrict__ src, uint8_t* __restrict__ q,
                                          float* __restrict__ sc, int rows, int cols, long long rowBytes)
{
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int nsb = cols >> 8;
    if (tid >= (long long)rows * nsb) return;
    long long row = tid / nsb;
    int sb = (int)(tid - row * nsb);
    const uint8_t* w = src + row * rowBytes + (long long)sb * 176;
    float d = h2f(*reinterpret_cast<const __half*>(w));
    float dmin = h2f(*reinterpret_cast<const __half*>(w + 2));
    const uint8_t* scales = w + 4;
    const uint8_t* qh = w + 16;
    const uint8_t* qs = w + 48;
    long long sub0 = row * (cols >> 5) + (long long)sb * 8;
    #pragma unroll
    for (int s = 0; s < 8; s++)
    {
        int scv = get_scale_min_k4(scales, s);
        int mv = get_min_k4(scales, s);
        sc[2 * (sub0 + s)] = d * (float)scv;        // float32: see PlaneSizes note (cancellation)
        sc[2 * (sub0 + s) + 1] = dmin * (float)mv;
    }
    uint8_t* dst = q + row * (long long)cols + (long long)sb * 256;
    #pragma unroll
    for (int t = 0; t < 256; t++)
    {
        int sub = t >> 5, pos = t & 31, pair = sub >> 1;
        uint8_t packed = qs[pair * 32 + pos];
        int bit = (qh[pos] >> sub) & 1;
        int v = ((sub & 1) ? (packed >> 4) : (packed & 0x0F)) | (bit << 4);
        dst[t] = (uint8_t)v;
    }
}

extern "C" __global__ void repack_q6_k_i8(const uint8_t* __restrict__ src, uint8_t* __restrict__ q,
                                          __half* __restrict__ sc, int rows, int cols, long long rowBytes)
{
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int nsb = cols >> 8;
    if (tid >= (long long)rows * nsb) return;
    long long row = tid / nsb;
    int sb = (int)(tid - row * nsb);
    const uint8_t* w = src + row * rowBytes + (long long)sb * 210;
    float d = h2f(*reinterpret_cast<const __half*>(w + 208));
    const uint8_t* ql = w;
    const uint8_t* qh = w + 128;
    const int8_t* scales = reinterpret_cast<const int8_t*>(w + 192);
    long long g0 = row * (cols >> 4) + (long long)sb * 16;
    #pragma unroll
    for (int hg = 0; hg < 16; hg++)
    {
        int e0 = hg * 16;
        int half_idx = e0 >> 7;
        int pos = e0 & 127;
        int group = pos >> 5;
        int isc = (pos & 31) >> 4;
        sc[g0 + hg] = __float2half(d * (float)scales[half_idx * 8 + isc + group * 2]);
    }
    uint8_t* dst = q + row * (long long)cols + (long long)sb * 256;
    #pragma unroll
    for (int t = 0; t < 256; t++)
    {
        int half_idx = t >> 7;
        int pos = t & 127;
        const uint8_t* ql_half = ql + half_idx * 64;
        const uint8_t* qh_half = qh + half_idx * 32;
        int group = pos >> 5;
        int l = pos & 31;
        int qv;
        if (group == 0)      qv = ((ql_half[l] & 0x0F) | (((qh_half[l] >> 0) & 3) << 4)) - 32;
        else if (group == 1) qv = ((ql_half[l + 32] & 0x0F) | (((qh_half[l] >> 2) & 3) << 4)) - 32;
        else if (group == 2) qv = ((ql_half[l] >> 4) | (((qh_half[l] >> 4) & 3) << 4)) - 32;
        else                 qv = ((ql_half[l + 32] >> 4) | (((qh_half[l] >> 6) & 3) << 4)) - 32;
        dst[t] = (uint8_t)(int8_t)qv;
    }
}

// ---- two-plane Q6_K repack (lm_head byte reduction) ----
// PQ layout: [low 4-bit plane: rows * cols/2 bytes][high 2-bit plane: rows * cols/4 bytes]
//   low plane  u32 i holds elements 8i..8i+7 (nibble (e&7)*4)
//   high plane u16 i holds elements 8i..8i+7 (2-bit field (e&7)*2)
// PSC: identical premultiplied half scales to the int8 plane (one half per 16 elems).
// 0.875 B/elem vs 1.125 for the int8 plane (-159 MB on token_embd 248320x2560).
__device__ __forceinline__ unsigned int q6k_u6(const uint8_t* __restrict__ ql, const uint8_t* __restrict__ qh, int t)
{
    int halfIdx = t >> 7;
    int pos = t & 127;
    int group = pos >> 5;
    int l = pos & 31;
    const uint8_t* qlh = ql + halfIdx * 64;
    const uint8_t* qhh = qh + halfIdx * 32;
    unsigned int lo4, hi2;
    if (group == 0)      { lo4 =  qlh[l] & 0x0Fu;     hi2 =  qhh[l] & 3u; }
    else if (group == 1) { lo4 = (qlh[l + 32] & 0x0Fu); hi2 = (qhh[l] >> 2) & 3u; }
    else if (group == 2) { lo4 = (qlh[l] >> 4);       hi2 = (qhh[l] >> 4) & 3u; }
    else                 { lo4 = (qlh[l + 32] >> 4);  hi2 = (qhh[l] >> 6) & 3u; }
    return lo4 | (hi2 << 4);
}

extern "C" __global__ void repack_q6_k_2p(const uint8_t* __restrict__ src, uint8_t* __restrict__ q,
                                          __half* __restrict__ sc, int rows, int cols, long long rowBytes)
{
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int nsb = cols >> 8;
    if (tid >= (long long)rows * nsb) return;
    long long row = tid / nsb;
    int sb = (int)(tid - row * nsb);
    const uint8_t* w = src + row * rowBytes + (long long)sb * 210;
    float d = h2f(*reinterpret_cast<const __half*>(w + 208));
    const uint8_t* ql = w;
    const uint8_t* qh = w + 128;
    const int8_t* scales = reinterpret_cast<const int8_t*>(w + 192);
    long long g0 = row * (cols >> 4) + (long long)sb * 16;
    #pragma unroll
    for (int hg = 0; hg < 16; hg++)
    {
        int e0 = hg * 16;
        int half_idx = e0 >> 7;
        int pos = e0 & 127;
        int group = pos >> 5;
        int isc = (pos & 31) >> 4;
        sc[g0 + hg] = __float2half(d * (float)scales[half_idx * 8 + isc + group * 2]);
    }
    unsigned int* lo = reinterpret_cast<unsigned int*>(q + row * (long long)(cols >> 1) + (long long)sb * 128);
    unsigned short* hi = reinterpret_cast<unsigned short*>(q + (long long)rows * (cols >> 1)
                                                        + row * (long long)(cols >> 2) + (long long)sb * 64);
    #pragma unroll
    for (int grp = 0; grp < 32; grp++)
    {
        unsigned int lw = 0, hw = 0;
        #pragma unroll
        for (int k = 0; k < 8; k++)
        {
            unsigned int u = q6k_u6(ql, qh, grp * 8 + k);
            lw |= (u & 0xFu) << (4 * k);
            hw |= (u >> 4) << (2 * k);
        }
        lo[grp] = lw;
        hi[grp] = (unsigned short)hw;
    }
}

// ---- plane GEMV: warp-per-row, coalesced plane reads ----
// Fast Q4 nibble->float dequant (bit-identical to (float)(int)n - 8.f, no I2F):
// 0x4B000000|n is exactly float(8388608+n) for n in [0,15] (ULP = 1 at 2^23),
// so one exact subtraction of 8388616 yields n - 8.
__device__ __forceinline__ float q4lo_f(unsigned int b)
{
    return __int_as_float(0x4B000000u | (b & 0x0Fu)) - 8388616.f;
}
__device__ __forceinline__ float q4hi_f(unsigned int b)
{
    return __int_as_float(0x4B000000u | ((b >> 4) & 0x0Fu)) - 8388616.f;
}
__device__ __forceinline__ float warp_sum(float v)
{
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

extern "C" __global__ void gemv_plane_q4_0(const uint8_t* __restrict__ Q, const __half* __restrict__ SC,
                                           const float* __restrict__ x, float* __restrict__ y,
                                           int rows, int cols, long long qRowBytes)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nwarp = (int)(blockDim.x >> 5);
    const int row = blockIdx.x * nwarp + warp;
    if (row >= rows) return;
    const unsigned int* qw = (const unsigned int*)(Q + (long long)row * qRowBytes);
    const __half* scw = SC + (long long)row * (cols >> 5);
    const int nU = cols >> 3;
    float a0 = 0.f, a1 = 0.f;
    int i = lane;
    for (; i + 32 < nU; i += 64)
    {
        unsigned int v0 = qw[i], v1 = qw[i + 32];
        float d0 = h2f(__ldg(scw + (i >> 2))), d1 = h2f(__ldg(scw + ((i + 32) >> 2)));
        float4 xa = __ldg((const float4*)(x + 8 * i));
        float4 xb = __ldg((const float4*)(x + 8 * i + 4));
        float4 xc = __ldg((const float4*)(x + 8 * (i + 32)));
        float4 xd = __ldg((const float4*)(x + 8 * (i + 32) + 4));
        float xv[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w };
        float yv[8] = { xc.x, xc.y, xc.z, xc.w, xd.x, xd.y, xd.z, xd.w };
        #pragma unroll
        for (int j = 0; j < 4; j++)
        {
            unsigned int b0 = (v0 >> (8 * j)) & 0xFFu;
            unsigned int b1 = (v1 >> (8 * j)) & 0xFFu;
            float lo0 = (float)(int)(b0 & 0x0F) - 8.f, hi0 = (float)(int)(b0 >> 4) - 8.f;
            float lo1 = (float)(int)(b1 & 0x0F) - 8.f, hi1 = (float)(int)(b1 >> 4) - 8.f;
            a0 += d0 * (lo0 * xv[2 * j] + hi0 * xv[2 * j + 1]);
            a1 += d1 * (lo1 * yv[2 * j] + hi1 * yv[2 * j + 1]);
        }
    }
    if (i < nU)
    {
        unsigned int v0 = qw[i];
        float d0 = h2f(__ldg(scw + (i >> 2)));
        float4 xa = __ldg((const float4*)(x + 8 * i));
        float4 xb = __ldg((const float4*)(x + 8 * i + 4));
        float xv[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w };
        #pragma unroll
        for (int j = 0; j < 4; j++)
        {
            unsigned int b0 = (v0 >> (8 * j)) & 0xFFu;
            float lo0 = (float)(int)(b0 & 0x0F) - 8.f, hi0 = (float)(int)(b0 >> 4) - 8.f;
            a0 += d0 * (lo0 * xv[2 * j] + hi0 * xv[2 * j + 1]);
        }
    }
    float acc = warp_sum(a0 + a1);
    if (lane == 0) y[row] = acc;
}

// exact mirrors of fwd.cu's scalar helpers (for the SwiGLU epilogue below)
__device__ __forceinline__ float sigmoidF(float x)
{
    if (x >= 0.0f) { float e = expf(-x); return 1.0f / (1.0f + e); }
    float e = expf(x); return e / (1.0f + e);
}
__device__ __forceinline__ float siluF(float x) { return x * sigmoidF(x); }

// Q4_0 plane GEMV with SwiGLU epilogue: y[row] = silu(gate[row]) * dot(W[row,:], x).
// Body is an exact copy of gemv_plane_q4_0 (identical FP op order) so the result
// matches up-GEMV + separate silu_mul bit-for-bit; used for ffn_up to eliminate
// the silu_mul launch. The gate buffer may alias y (same row read/written by the
// same lane, before the store — no race).
extern "C" __global__ void gemv_plane_q4_0_sil(const uint8_t* __restrict__ Q, const __half* __restrict__ SC,
                                               const float* __restrict__ x, const float* __restrict__ gate,
                                               float* __restrict__ y,
                                               int rows, int cols, long long qRowBytes)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nwarp = (int)(blockDim.x >> 5);
    const int row = blockIdx.x * nwarp + warp;
    if (row >= rows) return;
    const unsigned int* qw = (const unsigned int*)(Q + (long long)row * qRowBytes);
    const __half* scw = SC + (long long)row * (cols >> 5);
    const int nU = cols >> 3;
    float a0 = 0.f, a1 = 0.f;
    int i = lane;
    for (; i + 32 < nU; i += 64)
    {
        unsigned int v0 = qw[i], v1 = qw[i + 32];
        float d0 = h2f(__ldg(scw + (i >> 2))), d1 = h2f(__ldg(scw + ((i + 32) >> 2)));
        float4 xa = __ldg((const float4*)(x + 8 * i));
        float4 xb = __ldg((const float4*)(x + 8 * i + 4));
        float4 xc = __ldg((const float4*)(x + 8 * (i + 32)));
        float4 xd = __ldg((const float4*)(x + 8 * (i + 32) + 4));
        float xv[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w };
        float yv[8] = { xc.x, xc.y, xc.z, xc.w, xd.x, xd.y, xd.z, xd.w };
        #pragma unroll
        for (int j = 0; j < 4; j++)
        {
            unsigned int b0 = (v0 >> (8 * j)) & 0xFFu;
            unsigned int b1 = (v1 >> (8 * j)) & 0xFFu;
            float lo0 = (float)(int)(b0 & 0x0F) - 8.f, hi0 = (float)(int)(b0 >> 4) - 8.f;
            float lo1 = (float)(int)(b1 & 0x0F) - 8.f, hi1 = (float)(int)(b1 >> 4) - 8.f;
            a0 += d0 * (lo0 * xv[2 * j] + hi0 * xv[2 * j + 1]);
            a1 += d1 * (lo1 * yv[2 * j] + hi1 * yv[2 * j + 1]);
        }
    }
    if (i < nU)
    {
        unsigned int v0 = qw[i];
        float d0 = h2f(__ldg(scw + (i >> 2)));
        float4 xa = __ldg((const float4*)(x + 8 * i));
        float4 xb = __ldg((const float4*)(x + 8 * i + 4));
        float xv[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w };
        #pragma unroll
        for (int j = 0; j < 4; j++)
        {
            unsigned int b0 = (v0 >> (8 * j)) & 0xFFu;
            float lo0 = (float)(int)(b0 & 0x0F) - 8.f, hi0 = (float)(int)(b0 >> 4) - 8.f;
            a0 += d0 * (lo0 * xv[2 * j] + hi0 * xv[2 * j + 1]);
        }
    }
    float acc = warp_sum(a0 + a1);
    if (lane == 0) y[row] = siluF(__ldg(gate + row)) * acc;
}

// ---- 2-rows-per-warp variants ----
// Under the T4's 70 W power cap the SM clock sags to ~570-810 MHz during
// sustained decode; at that clock the 1-row kernels leave the DRAM pipe underfed
// (~115 GB/s vs ~200 unthrottled). Each warp here owns TWO adjacent rows:
//  - doubles the q bytes in flight per lane (two independent 4 B chunk streams),
//  - shares the x float4 loads between both rows (x is row-independent),
//  - cuts load instructions per element ~25%.
// Per-row FP op order is identical to gemv_plane_q4_0 -> bit-identical results.
// Rows handled: r0 = 2*(blockIdx*nwarp + warp), r1 = r0 + 1 (hasB guards odd rows).
extern "C" __global__ void gemv_plane_q4_0_x2(const uint8_t* __restrict__ Q, const __half* __restrict__ SC,
                                              const float* __restrict__ x, float* __restrict__ y,
                                              int rows, int cols, long long qRowBytes)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nwarp = (int)(blockDim.x >> 5);
    const int row0 = (blockIdx.x * nwarp + warp) * 2;
    const int row1 = row0 + 1;
    if (row0 >= rows) return;
    const bool hasB = row1 < rows;
    const unsigned int* qwA = (const unsigned int*)(Q + (long long)row0 * qRowBytes);
    const unsigned int* qwB = qwA + (qRowBytes >> 2);
    const __half* scA = SC + (long long)row0 * (cols >> 5);
    const __half* scB = scA + (cols >> 5);
    const int nU = cols >> 3;
    float a0A = 0.f, a1A = 0.f, a0B = 0.f, a1B = 0.f;
    int i = lane;
    for (; i + 32 < nU; i += 64)
    {
        unsigned int v0A = qwA[i], v1A = qwA[i + 32];
        unsigned int v0B = 0u, v1B = 0u;
        float d0A = h2f(__ldg(scA + (i >> 2))), d1A = h2f(__ldg(scA + ((i + 32) >> 2)));
        float d0B = 0.f, d1B = 0.f;
        if (hasB)
        {
            v0B = qwB[i]; v1B = qwB[i + 32];
            d0B = h2f(__ldg(scB + (i >> 2))); d1B = h2f(__ldg(scB + ((i + 32) >> 2)));
        }
        float4 xa = __ldg((const float4*)(x + 8 * i));
        float4 xb = __ldg((const float4*)(x + 8 * i + 4));
        float4 xc = __ldg((const float4*)(x + 8 * (i + 32)));
        float4 xd = __ldg((const float4*)(x + 8 * (i + 32) + 4));
        float xv[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w };
        float yv[8] = { xc.x, xc.y, xc.z, xc.w, xd.x, xd.y, xd.z, xd.w };
        #pragma unroll
        for (int j = 0; j < 4; j++)
        {
            unsigned int b0A = (v0A >> (8 * j)) & 0xFFu;
            unsigned int b1A = (v1A >> (8 * j)) & 0xFFu;
            float lo0A = (float)(int)(b0A & 0x0F) - 8.f, hi0A = (float)(int)(b0A >> 4) - 8.f;
            float lo1A = (float)(int)(b1A & 0x0F) - 8.f, hi1A = (float)(int)(b1A >> 4) - 8.f;
            a0A += d0A * (lo0A * xv[2 * j] + hi0A * xv[2 * j + 1]);
            a1A += d1A * (lo1A * yv[2 * j] + hi1A * yv[2 * j + 1]);
            unsigned int b0B = (v0B >> (8 * j)) & 0xFFu;
            unsigned int b1B = (v1B >> (8 * j)) & 0xFFu;
            float lo0B = (float)(int)(b0B & 0x0F) - 8.f, hi0B = (float)(int)(b0B >> 4) - 8.f;
            float lo1B = (float)(int)(b1B & 0x0F) - 8.f, hi1B = (float)(int)(b1B >> 4) - 8.f;
            a0B += d0B * (lo0B * xv[2 * j] + hi0B * xv[2 * j + 1]);
            a1B += d1B * (lo1B * yv[2 * j] + hi1B * yv[2 * j + 1]);
        }
    }
    if (i < nU)
    {
        unsigned int v0A = qwA[i];
        unsigned int v0B = 0u;
        float d0A = h2f(__ldg(scA + (i >> 2)));
        float d0B = 0.f;
        if (hasB) { v0B = qwB[i]; d0B = h2f(__ldg(scB + (i >> 2))); }
        float4 xa = __ldg((const float4*)(x + 8 * i));
        float4 xb = __ldg((const float4*)(x + 8 * i + 4));
        float xv[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w };
        #pragma unroll
        for (int j = 0; j < 4; j++)
        {
            unsigned int b0A = (v0A >> (8 * j)) & 0xFFu;
            unsigned int b0B = (v0B >> (8 * j)) & 0xFFu;
            float lo0A = (float)(int)(b0A & 0x0F) - 8.f, hi0A = (float)(int)(b0A >> 4) - 8.f;
            float lo0B = (float)(int)(b0B & 0x0F) - 8.f, hi0B = (float)(int)(b0B >> 4) - 8.f;
            a0A += d0A * (lo0A * xv[2 * j] + hi0A * xv[2 * j + 1]);
            a0B += d0B * (lo0B * xv[2 * j] + hi0B * xv[2 * j + 1]);
        }
    }
    float accA = warp_sum(a0A + a1A);
    if (lane == 0) y[row0] = accA;
    if (hasB)
    {
        float accB = warp_sum(a0B + a1B);
        if (lane == 0) y[row1] = accB;
    }
}

// 2-rows-per-warp with the I2F-free fast dequant (still bit-identical per row).
extern "C" __global__ void gemv_plane_q4_0_x2fast(const uint8_t* __restrict__ Q, const __half* __restrict__ SC,
                                                  const float* __restrict__ x, float* __restrict__ y,
                                                  int rows, int cols, long long qRowBytes)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nwarp = (int)(blockDim.x >> 5);
    const int row0 = (blockIdx.x * nwarp + warp) * 2;
    const int row1 = row0 + 1;
    if (row0 >= rows) return;
    const bool hasB = row1 < rows;
    const unsigned int* qwA = (const unsigned int*)(Q + (long long)row0 * qRowBytes);
    const unsigned int* qwB = qwA + (qRowBytes >> 2);
    const __half* scA = SC + (long long)row0 * (cols >> 5);
    const __half* scB = scA + (cols >> 5);
    const int nU = cols >> 3;
    float a0A = 0.f, a1A = 0.f, a0B = 0.f, a1B = 0.f;
    int i = lane;
    for (; i + 32 < nU; i += 64)
    {
        unsigned int v0A = qwA[i], v1A = qwA[i + 32];
        unsigned int v0B = 0u, v1B = 0u;
        float d0A = h2f(__ldg(scA + (i >> 2))), d1A = h2f(__ldg(scA + ((i + 32) >> 2)));
        float d0B = 0.f, d1B = 0.f;
        if (hasB)
        {
            v0B = qwB[i]; v1B = qwB[i + 32];
            d0B = h2f(__ldg(scB + (i >> 2))); d1B = h2f(__ldg(scB + ((i + 32) >> 2)));
        }
        float4 xa = __ldg((const float4*)(x + 8 * i));
        float4 xb = __ldg((const float4*)(x + 8 * i + 4));
        float4 xc = __ldg((const float4*)(x + 8 * (i + 32)));
        float4 xd = __ldg((const float4*)(x + 8 * (i + 32) + 4));
        float xv[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w };
        float yv[8] = { xc.x, xc.y, xc.z, xc.w, xd.x, xd.y, xd.z, xd.w };
        #pragma unroll
        for (int j = 0; j < 4; j++)
        {
            a0A += d0A * (q4lo_f(v0A >> (8 * j)) * xv[2 * j] + q4hi_f(v0A >> (8 * j)) * xv[2 * j + 1]);
            a1A += d1A * (q4lo_f(v1A >> (8 * j)) * yv[2 * j] + q4hi_f(v1A >> (8 * j)) * yv[2 * j + 1]);
            a0B += d0B * (q4lo_f(v0B >> (8 * j)) * xv[2 * j] + q4hi_f(v0B >> (8 * j)) * xv[2 * j + 1]);
            a1B += d1B * (q4lo_f(v1B >> (8 * j)) * yv[2 * j] + q4hi_f(v1B >> (8 * j)) * yv[2 * j + 1]);
        }
    }
    if (i < nU)
    {
        unsigned int v0A = qwA[i];
        unsigned int v0B = 0u;
        float d0A = h2f(__ldg(scA + (i >> 2)));
        float d0B = 0.f;
        if (hasB) { v0B = qwB[i]; d0B = h2f(__ldg(scB + (i >> 2))); }
        float4 xa = __ldg((const float4*)(x + 8 * i));
        float4 xb = __ldg((const float4*)(x + 8 * i + 4));
        float xv[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w };
        #pragma unroll
        for (int j = 0; j < 4; j++)
        {
            a0A += d0A * (q4lo_f(v0A >> (8 * j)) * xv[2 * j] + q4hi_f(v0A >> (8 * j)) * xv[2 * j + 1]);
            a0B += d0B * (q4lo_f(v0B >> (8 * j)) * xv[2 * j] + q4hi_f(v0B >> (8 * j)) * xv[2 * j + 1]);
        }
    }
    float accA = warp_sum(a0A + a1A);
    if (lane == 0) y[row0] = accA;
    if (hasB)
    {
        float accB = warp_sum(a0B + a1B);
        if (lane == 0) y[row1] = accB;
    }
}

// One u32 (8 Q4_0 elements) of a uint4 group, FMAd into acc. FP shape matches gemv_plane_q4_0_x2.
#define Q4X2U4_FMA(ACC, V, D, XV, OFF) \
    do { \
        unsigned int _b0 = (V) & 0xFFu, _b1 = ((V) >> 8) & 0xFFu, _b2 = ((V) >> 16) & 0xFFu, _b3 = ((V) >> 24) & 0xFFu; \
        (ACC) += (D) * (((float)(int)(_b0 & 0x0F) - 8.f) * (XV)[(OFF) + 0] + ((float)(int)(_b0 >> 4) - 8.f) * (XV)[(OFF) + 1]); \
        (ACC) += (D) * (((float)(int)(_b1 & 0x0F) - 8.f) * (XV)[(OFF) + 2] + ((float)(int)(_b1 >> 4) - 8.f) * (XV)[(OFF) + 3]); \
        (ACC) += (D) * (((float)(int)(_b2 & 0x0F) - 8.f) * (XV)[(OFF) + 4] + ((float)(int)(_b2 >> 4) - 8.f) * (XV)[(OFF) + 5]); \
        (ACC) += (D) * (((float)(int)(_b3 & 0x0F) - 8.f) * (XV)[(OFF) + 6] + ((float)(int)(_b3 >> 4) - 8.f) * (XV)[(OFF) + 7]); \
    } while (0)

// 2-rows-per-warp with uint4 (16 B) weight loads: each lane step covers one 32-element
// scale group = 1 weight load + 1 scale load + 8 x float4 loads per row pair, halving the
// weight/scale LSU instruction count vs gemv_plane_q4_0_x2. FP accumulation order differs
// from x2 (group-contiguous instead of interleaved), so results are not bit-identical.
extern "C" __global__ void gemv_plane_q4_0_x2u4(const uint8_t* __restrict__ Q, const __half* __restrict__ SC,
                                                const float* __restrict__ x, float* __restrict__ y,
                                                int rows, int cols, long long qRowBytes)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nwarp = (int)(blockDim.x >> 5);
    const int row0 = (blockIdx.x * nwarp + warp) * 2;
    const int row1 = row0 + 1;
    if (row0 >= rows) return;
    const bool hasB = row1 < rows;
    const uint4* qwA = (const uint4*)(Q + (long long)row0 * qRowBytes);
    const uint4* qwB = qwA + (qRowBytes >> 4);
    const __half* scA = SC + (long long)row0 * (cols >> 5);
    const __half* scB = scA + (cols >> 5);
    const int nG = cols >> 5;
    float a0 = 0.f, a1 = 0.f, c0 = 0.f, c1 = 0.f;
    for (int k = lane; k < nG; k += 32)
    {
        uint4 wa = __ldg(qwA + k);
        uint4 wb = hasB ? __ldg(qwB + k) : make_uint4(0u, 0u, 0u, 0u);
        float da = h2f(__ldg(scA + k));
        float db = hasB ? h2f(__ldg(scB + k)) : 0.f;
        const float4* xp = (const float4*)(x + 32 * k);
        float4 x0 = __ldg(xp), x1 = __ldg(xp + 1), x2 = __ldg(xp + 2), x3 = __ldg(xp + 3);
        float4 x4 = __ldg(xp + 4), x5 = __ldg(xp + 5), x6 = __ldg(xp + 6), x7 = __ldg(xp + 7);
        float xv[32] = { x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w,
                         x2.x, x2.y, x2.z, x2.w, x3.x, x3.y, x3.z, x3.w,
                         x4.x, x4.y, x4.z, x4.w, x5.x, x5.y, x5.z, x5.w,
                         x6.x, x6.y, x6.z, x6.w, x7.x, x7.y, x7.z, x7.w };
        Q4X2U4_FMA(a0, wa.x, da, xv, 0);
        Q4X2U4_FMA(a0, wa.y, da, xv, 8);
        Q4X2U4_FMA(a0, wa.z, da, xv, 16);
        Q4X2U4_FMA(a0, wa.w, da, xv, 24);
        Q4X2U4_FMA(c0, wb.x, db, xv, 0);
        Q4X2U4_FMA(c0, wb.y, db, xv, 8);
        Q4X2U4_FMA(c0, wb.z, db, xv, 16);
        Q4X2U4_FMA(c0, wb.w, db, xv, 24);
    }
    float accA = warp_sum(a0 + a1);
    if (lane == 0) y[row0] = accA;
    if (hasB)
    {
        float accB = warp_sum(c0 + c1);
        if (lane == 0) y[row1] = accB;
    }
}

// 4-rows-per-warp: halves x-load instructions per row vs x2 and doubles in-flight
// weight loads per warp. Per-row FP shape identical to gemv_plane_q4_0_x2.
extern "C" __global__ void gemv_plane_q4_0_x4(const uint8_t* __restrict__ Q, const __half* __restrict__ SC,
                                              const float* __restrict__ x, float* __restrict__ y,
                                              int rows, int cols, long long qRowBytes)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nwarp = (int)(blockDim.x >> 5);
    const int row0 = (blockIdx.x * nwarp + warp) * 4;
    if (row0 >= rows) return;
    const bool hB = row0 + 1 < rows, hC = row0 + 2 < rows, hD = row0 + 3 < rows;
    const unsigned int* qwA = (const unsigned int*)(Q + (long long)row0 * qRowBytes);
    const unsigned int* qwB = qwA + (qRowBytes >> 2);
    const unsigned int* qwC = qwB + (qRowBytes >> 2);
    const unsigned int* qwD = qwC + (qRowBytes >> 2);
    const __half* scA = SC + (long long)row0 * (cols >> 5);
    const __half* scB = scA + (cols >> 5);
    const __half* scC = scB + (cols >> 5);
    const __half* scD = scC + (cols >> 5);
    const int nU = cols >> 3;
    float a0A = 0.f, a1A = 0.f, a0B = 0.f, a1B = 0.f;
    float a0C = 0.f, a1C = 0.f, a0D = 0.f, a1D = 0.f;
    int i = lane;
    for (; i + 32 < nU; i += 64)
    {
        unsigned int v0A = qwA[i], v1A = qwA[i + 32];
        unsigned int v0B = 0u, v1B = 0u, v0C = 0u, v1C = 0u, v0D = 0u, v1D = 0u;
        float d0A = h2f(__ldg(scA + (i >> 2))), d1A = h2f(__ldg(scA + ((i + 32) >> 2)));
        float d0B = 0.f, d1B = 0.f, d0C = 0.f, d1C = 0.f, d0D = 0.f, d1D = 0.f;
        if (hB) { v0B = qwB[i]; v1B = qwB[i + 32]; d0B = h2f(__ldg(scB + (i >> 2))); d1B = h2f(__ldg(scB + ((i + 32) >> 2))); }
        if (hC) { v0C = qwC[i]; v1C = qwC[i + 32]; d0C = h2f(__ldg(scC + (i >> 2))); d1C = h2f(__ldg(scC + ((i + 32) >> 2))); }
        if (hD) { v0D = qwD[i]; v1D = qwD[i + 32]; d0D = h2f(__ldg(scD + (i >> 2))); d1D = h2f(__ldg(scD + ((i + 32) >> 2))); }
        float4 xa = __ldg((const float4*)(x + 8 * i));
        float4 xb = __ldg((const float4*)(x + 8 * i + 4));
        float4 xc = __ldg((const float4*)(x + 8 * (i + 32)));
        float4 xd = __ldg((const float4*)(x + 8 * (i + 32) + 4));
        float xv[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w };
        float yv[8] = { xc.x, xc.y, xc.z, xc.w, xd.x, xd.y, xd.z, xd.w };
        #pragma unroll
        for (int j = 0; j < 4; j++)
        {
            unsigned int b0A = (v0A >> (8 * j)) & 0xFFu;
            unsigned int b1A = (v1A >> (8 * j)) & 0xFFu;
            float lo0A = (float)(int)(b0A & 0x0F) - 8.f, hi0A = (float)(int)(b0A >> 4) - 8.f;
            float lo1A = (float)(int)(b1A & 0x0F) - 8.f, hi1A = (float)(int)(b1A >> 4) - 8.f;
            a0A += d0A * (lo0A * xv[2 * j] + hi0A * xv[2 * j + 1]);
            a1A += d1A * (lo1A * yv[2 * j] + hi1A * yv[2 * j + 1]);
            unsigned int b0B = (v0B >> (8 * j)) & 0xFFu;
            unsigned int b1B = (v1B >> (8 * j)) & 0xFFu;
            float lo0B = (float)(int)(b0B & 0x0F) - 8.f, hi0B = (float)(int)(b0B >> 4) - 8.f;
            float lo1B = (float)(int)(b1B & 0x0F) - 8.f, hi1B = (float)(int)(b1B >> 4) - 8.f;
            a0B += d0B * (lo0B * xv[2 * j] + hi0B * xv[2 * j + 1]);
            a1B += d1B * (lo1B * yv[2 * j] + hi1B * yv[2 * j + 1]);
            unsigned int b0C = (v0C >> (8 * j)) & 0xFFu;
            unsigned int b1C = (v1C >> (8 * j)) & 0xFFu;
            float lo0C = (float)(int)(b0C & 0x0F) - 8.f, hi0C = (float)(int)(b0C >> 4) - 8.f;
            float lo1C = (float)(int)(b1C & 0x0F) - 8.f, hi1C = (float)(int)(b1C >> 4) - 8.f;
            a0C += d0C * (lo0C * xv[2 * j] + hi0C * xv[2 * j + 1]);
            a1C += d1C * (lo1C * yv[2 * j] + hi1C * yv[2 * j + 1]);
            unsigned int b0D = (v0D >> (8 * j)) & 0xFFu;
            unsigned int b1D = (v1D >> (8 * j)) & 0xFFu;
            float lo0D = (float)(int)(b0D & 0x0F) - 8.f, hi0D = (float)(int)(b0D >> 4) - 8.f;
            float lo1D = (float)(int)(b1D & 0x0F) - 8.f, hi1D = (float)(int)(b1D >> 4) - 8.f;
            a0D += d0D * (lo0D * xv[2 * j] + hi0D * xv[2 * j + 1]);
            a1D += d1D * (lo1D * yv[2 * j] + hi1D * yv[2 * j + 1]);
        }
    }
    if (i < nU)
    {
        unsigned int v0A = qwA[i];
        unsigned int v0B = 0u, v0C = 0u, v0D = 0u;
        float d0A = h2f(__ldg(scA + (i >> 2)));
        float d0B = 0.f, d0C = 0.f, d0D = 0.f;
        if (hB) { v0B = qwB[i]; d0B = h2f(__ldg(scB + (i >> 2))); }
        if (hC) { v0C = qwC[i]; d0C = h2f(__ldg(scC + (i >> 2))); }
        if (hD) { v0D = qwD[i]; d0D = h2f(__ldg(scD + (i >> 2))); }
        float4 xa = __ldg((const float4*)(x + 8 * i));
        float4 xb = __ldg((const float4*)(x + 8 * i + 4));
        float xv[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w };
        #pragma unroll
        for (int j = 0; j < 4; j++)
        {
            unsigned int b0A = (v0A >> (8 * j)) & 0xFFu;
            float lo0A = (float)(int)(b0A & 0x0F) - 8.f, hi0A = (float)(int)(b0A >> 4) - 8.f;
            a0A += d0A * (lo0A * xv[2 * j] + hi0A * xv[2 * j + 1]);
            unsigned int b0B = (v0B >> (8 * j)) & 0xFFu;
            float lo0B = (float)(int)(b0B & 0x0F) - 8.f, hi0B = (float)(int)(b0B >> 4) - 8.f;
            a0B += d0B * (lo0B * xv[2 * j] + hi0B * xv[2 * j + 1]);
            unsigned int b0C = (v0C >> (8 * j)) & 0xFFu;
            float lo0C = (float)(int)(b0C & 0x0F) - 8.f, hi0C = (float)(int)(b0C >> 4) - 8.f;
            a0C += d0C * (lo0C * xv[2 * j] + hi0C * xv[2 * j + 1]);
            unsigned int b0D = (v0D >> (8 * j)) & 0xFFu;
            float lo0D = (float)(int)(b0D & 0x0F) - 8.f, hi0D = (float)(int)(b0D >> 4) - 8.f;
            a0D += d0D * (lo0D * xv[2 * j] + hi0D * xv[2 * j + 1]);
        }
    }
    float accA = warp_sum(a0A + a1A);
    if (lane == 0) y[row0] = accA;
    if (hB) { float acc = warp_sum(a0B + a1B); if (lane == 0) y[row0 + 1] = acc; }
    if (hC) { float acc = warp_sum(a0C + a1C); if (lane == 0) y[row0 + 2] = acc; }
    if (hD) { float acc = warp_sum(a0D + a1D); if (lane == 0) y[row0 + 3] = acc; }
}

// 1-row-per-warp with the I2F-free fast dequant (bit-identical to gemv_plane_q4_0).
extern "C" __global__ void gemv_plane_q4_0_fast(const uint8_t* __restrict__ Q, const __half* __restrict__ SC,
                                                const float* __restrict__ x, float* __restrict__ y,
                                                int rows, int cols, long long qRowBytes)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nwarp = (int)(blockDim.x >> 5);
    const int row = blockIdx.x * nwarp + warp;
    if (row >= rows) return;
    const unsigned int* qw = (const unsigned int*)(Q + (long long)row * qRowBytes);
    const __half* scw = SC + (long long)row * (cols >> 5);
    const int nU = cols >> 3;
    float a0 = 0.f, a1 = 0.f;
    int i = lane;
    for (; i + 32 < nU; i += 64)
    {
        unsigned int v0 = qw[i], v1 = qw[i + 32];
        float d0 = h2f(__ldg(scw + (i >> 2))), d1 = h2f(__ldg(scw + ((i + 32) >> 2)));
        float4 xa = __ldg((const float4*)(x + 8 * i));
        float4 xb = __ldg((const float4*)(x + 8 * i + 4));
        float4 xc = __ldg((const float4*)(x + 8 * (i + 32)));
        float4 xd = __ldg((const float4*)(x + 8 * (i + 32) + 4));
        float xv[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w };
        float yv[8] = { xc.x, xc.y, xc.z, xc.w, xd.x, xd.y, xd.z, xd.w };
        #pragma unroll
        for (int j = 0; j < 4; j++)
        {
            a0 += d0 * (q4lo_f(v0 >> (8 * j)) * xv[2 * j] + q4hi_f(v0 >> (8 * j)) * xv[2 * j + 1]);
            a1 += d1 * (q4lo_f(v1 >> (8 * j)) * yv[2 * j] + q4hi_f(v1 >> (8 * j)) * yv[2 * j + 1]);
        }
    }
    if (i < nU)
    {
        unsigned int v0 = qw[i];
        float d0 = h2f(__ldg(scw + (i >> 2)));
        float4 xa = __ldg((const float4*)(x + 8 * i));
        float4 xb = __ldg((const float4*)(x + 8 * i + 4));
        float xv[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w };
        #pragma unroll
        for (int j = 0; j < 4; j++)
            a0 += d0 * (q4lo_f(v0 >> (8 * j)) * xv[2 * j] + q4hi_f(v0 >> (8 * j)) * xv[2 * j + 1]);
    }
    float acc = warp_sum(a0 + a1);
    if (lane == 0) y[row] = acc;
}

// 2-rows-per-warp Q4_1 (dot + row-sum form), same MLP rationale as q4_0_x2.
extern "C" __global__ void gemv_plane_q4_1_x2(const uint8_t* __restrict__ Q, const __half* __restrict__ SC,
                                              const float* __restrict__ x, float* __restrict__ y,
                                              int rows, int cols, long long qRowBytes)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nwarp = (int)(blockDim.x >> 5);
    const int row0 = (blockIdx.x * nwarp + warp) * 2;
    const int row1 = row0 + 1;
    if (row0 >= rows) return;
    const bool hasB = row1 < rows;
    const unsigned int* qwA = (const unsigned int*)(Q + (long long)row0 * qRowBytes);
    const unsigned int* qwB = qwA + (qRowBytes >> 2);
    const __half* scA = SC + (long long)row0 * ((cols >> 5) << 1);
    const __half* scB = scA + ((cols >> 5) << 1);
    const int nU = cols >> 3;
    float a0A = 0.f, a1A = 0.f, a0B = 0.f, a1B = 0.f;
    int i = lane;
    for (; i + 32 < nU; i += 64)
    {
        unsigned int v0A = qwA[i], v1A = qwA[i + 32];
        unsigned int v0B = 0u, v1B = 0u;
        int s0 = i >> 2, s1 = (i + 32) >> 2;
        float d0A = h2f(__ldg(scA + 2 * s0)), m0A = h2f(__ldg(scA + 2 * s0 + 1));
        float d1A = h2f(__ldg(scA + 2 * s1)), m1A = h2f(__ldg(scA + 2 * s1 + 1));
        float d0B = 0.f, m0B = 0.f, d1B = 0.f, m1B = 0.f;
        if (hasB)
        {
            v0B = qwB[i]; v1B = qwB[i + 32];
            d0B = h2f(__ldg(scB + 2 * s0)); m0B = h2f(__ldg(scB + 2 * s0 + 1));
            d1B = h2f(__ldg(scB + 2 * s1)); m1B = h2f(__ldg(scB + 2 * s1 + 1));
        }
        float4 xa = __ldg((const float4*)(x + 8 * i));
        float4 xb = __ldg((const float4*)(x + 8 * i + 4));
        float4 xc = __ldg((const float4*)(x + 8 * (i + 32)));
        float4 xd = __ldg((const float4*)(x + 8 * (i + 32) + 4));
        float xv[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w };
        float yv[8] = { xc.x, xc.y, xc.z, xc.w, xd.x, xd.y, xd.z, xd.w };
        float dot0A = 0.f, dot1A = 0.f, sum0A = 0.f, sum1A = 0.f;
        float dot0B = 0.f, dot1B = 0.f, sum0B = 0.f, sum1B = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; k++) { sum0A += xv[k]; sum1A += yv[k]; sum0B += xv[k]; sum1B += yv[k]; }
        #pragma unroll
        for (int j = 0; j < 4; j++)
        {
            unsigned int b0A = (v0A >> (8 * j)) & 0xFFu;
            unsigned int b1A = (v1A >> (8 * j)) & 0xFFu;
            dot0A += (float)(int)(b0A & 0x0F) * xv[2 * j] + (float)(int)(b0A >> 4) * xv[2 * j + 1];
            dot1A += (float)(int)(b1A & 0x0F) * yv[2 * j] + (float)(int)(b1A >> 4) * yv[2 * j + 1];
            unsigned int b0B = (v0B >> (8 * j)) & 0xFFu;
            unsigned int b1B = (v1B >> (8 * j)) & 0xFFu;
            dot0B += (float)(int)(b0B & 0x0F) * xv[2 * j] + (float)(int)(b0B >> 4) * xv[2 * j + 1];
            dot1B += (float)(int)(b1B & 0x0F) * yv[2 * j] + (float)(int)(b1B >> 4) * yv[2 * j + 1];
        }
        a0A += d0A * dot0A + m0A * sum0A;
        a1A += d1A * dot1A + m1A * sum1A;
        a0B += d0B * dot0B + m0B * sum0B;
        a1B += d1B * dot1B + m1B * sum1B;
    }
    if (i < nU)
    {
        unsigned int v0A = qwA[i];
        unsigned int v0B = 0u;
        int s0 = i >> 2;
        float d0A = h2f(__ldg(scA + 2 * s0)), m0A = h2f(__ldg(scA + 2 * s0 + 1));
        float d0B = 0.f, m0B = 0.f;
        if (hasB) { v0B = qwB[i]; d0B = h2f(__ldg(scB + 2 * s0)); m0B = h2f(__ldg(scB + 2 * s0 + 1)); }
        float4 xa = __ldg((const float4*)(x + 8 * i));
        float4 xb = __ldg((const float4*)(x + 8 * i + 4));
        float xv[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w };
        float dot0A = 0.f, sum0A = 0.f, dot0B = 0.f, sum0B = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; k++) { sum0A += xv[k]; sum0B += xv[k]; }
        #pragma unroll
        for (int j = 0; j < 4; j++)
        {
            unsigned int b0A = (v0A >> (8 * j)) & 0xFFu;
            unsigned int b0B = (v0B >> (8 * j)) & 0xFFu;
            dot0A += (float)(int)(b0A & 0x0F) * xv[2 * j] + (float)(int)(b0A >> 4) * xv[2 * j + 1];
            dot0B += (float)(int)(b0B & 0x0F) * xv[2 * j] + (float)(int)(b0B >> 4) * xv[2 * j + 1];
        }
        a0A += d0A * dot0A + m0A * sum0A;
        a0B += d0B * dot0B + m0B * sum0B;
    }
    float accA = warp_sum(a0A + a1A);
    if (lane == 0) y[row0] = accA;
    if (hasB)
    {
        float accB = warp_sum(a0B + a1B);
        if (lane == 0) y[row1] = accB;
    }
}

// 4-rows-per-warp Q4_1 (mirrors gemv_plane_q4_1_x2 with 4 streams).
extern "C" __global__ void gemv_plane_q4_1_x4(const uint8_t* __restrict__ Q, const __half* __restrict__ SC,
                                              const float* __restrict__ x, float* __restrict__ y,
                                              int rows, int cols, long long qRowBytes)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nwarp = (int)(blockDim.x >> 5);
    const int row0 = (blockIdx.x * nwarp + warp) * 4;
    if (row0 >= rows) return;
    const bool hB = row0 + 1 < rows, hC = row0 + 2 < rows, hD = row0 + 3 < rows;
    const unsigned int* qwA = (const unsigned int*)(Q + (long long)row0 * qRowBytes);
    const unsigned int* qwB = qwA + (qRowBytes >> 2);
    const unsigned int* qwC = qwB + (qRowBytes >> 2);
    const unsigned int* qwD = qwC + (qRowBytes >> 2);
    const __half* scA = SC + (long long)row0 * ((cols >> 5) << 1);
    const __half* scB = scA + ((cols >> 5) << 1);
    const __half* scC = scB + ((cols >> 5) << 1);
    const __half* scD = scC + ((cols >> 5) << 1);
    const int nU = cols >> 3;
    float a0A = 0.f, a1A = 0.f, a0B = 0.f, a1B = 0.f;
    float a0C = 0.f, a1C = 0.f, a0D = 0.f, a1D = 0.f;
    int i = lane;
    for (; i + 32 < nU; i += 64)
    {
        unsigned int v0A = qwA[i], v1A = qwA[i + 32];
        unsigned int v0B = 0u, v1B = 0u, v0C = 0u, v1C = 0u, v0D = 0u, v1D = 0u;
        int s0 = i >> 2, s1 = (i + 32) >> 2;
        float d0A = h2f(__ldg(scA + 2 * s0)), m0A = h2f(__ldg(scA + 2 * s0 + 1));
        float d1A = h2f(__ldg(scA + 2 * s1)), m1A = h2f(__ldg(scA + 2 * s1 + 1));
        float d0B = 0.f, m0B = 0.f, d1B = 0.f, m1B = 0.f;
        float d0C = 0.f, m0C = 0.f, d1C = 0.f, m1C = 0.f;
        float d0D = 0.f, m0D = 0.f, d1D = 0.f, m1D = 0.f;
        if (hB) { v0B = qwB[i]; v1B = qwB[i + 32]; d0B = h2f(__ldg(scB + 2 * s0)); m0B = h2f(__ldg(scB + 2 * s0 + 1)); d1B = h2f(__ldg(scB + 2 * s1)); m1B = h2f(__ldg(scB + 2 * s1 + 1)); }
        if (hC) { v0C = qwC[i]; v1C = qwC[i + 32]; d0C = h2f(__ldg(scC + 2 * s0)); m0C = h2f(__ldg(scC + 2 * s0 + 1)); d1C = h2f(__ldg(scC + 2 * s1)); m1C = h2f(__ldg(scC + 2 * s1 + 1)); }
        if (hD) { v0D = qwD[i]; v1D = qwD[i + 32]; d0D = h2f(__ldg(scD + 2 * s0)); m0D = h2f(__ldg(scD + 2 * s0 + 1)); d1D = h2f(__ldg(scD + 2 * s1)); m1D = h2f(__ldg(scD + 2 * s1 + 1)); }
        float4 xa = __ldg((const float4*)(x + 8 * i));
        float4 xb = __ldg((const float4*)(x + 8 * i + 4));
        float4 xc = __ldg((const float4*)(x + 8 * (i + 32)));
        float4 xd = __ldg((const float4*)(x + 8 * (i + 32) + 4));
        float xv[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w };
        float yv[8] = { xc.x, xc.y, xc.z, xc.w, xd.x, xd.y, xd.z, xd.w };
        float sum0 = 0.f, sum1 = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; k++) { sum0 += xv[k]; sum1 += yv[k]; }
        float dot0A = 0.f, dot1A = 0.f, dot0B = 0.f, dot1B = 0.f;
        float dot0C = 0.f, dot1C = 0.f, dot0D = 0.f, dot1D = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; j++)
        {
            unsigned int b0A = (v0A >> (8 * j)) & 0xFFu;
            unsigned int b1A = (v1A >> (8 * j)) & 0xFFu;
            dot0A += (float)(int)(b0A & 0x0F) * xv[2 * j] + (float)(int)(b0A >> 4) * xv[2 * j + 1];
            dot1A += (float)(int)(b1A & 0x0F) * yv[2 * j] + (float)(int)(b1A >> 4) * yv[2 * j + 1];
            unsigned int b0B = (v0B >> (8 * j)) & 0xFFu;
            unsigned int b1B = (v1B >> (8 * j)) & 0xFFu;
            dot0B += (float)(int)(b0B & 0x0F) * xv[2 * j] + (float)(int)(b0B >> 4) * xv[2 * j + 1];
            dot1B += (float)(int)(b1B & 0x0F) * yv[2 * j] + (float)(int)(b1B >> 4) * yv[2 * j + 1];
            unsigned int b0C = (v0C >> (8 * j)) & 0xFFu;
            unsigned int b1C = (v1C >> (8 * j)) & 0xFFu;
            dot0C += (float)(int)(b0C & 0x0F) * xv[2 * j] + (float)(int)(b0C >> 4) * xv[2 * j + 1];
            dot1C += (float)(int)(b1C & 0x0F) * yv[2 * j] + (float)(int)(b1C >> 4) * yv[2 * j + 1];
            unsigned int b0D = (v0D >> (8 * j)) & 0xFFu;
            unsigned int b1D = (v1D >> (8 * j)) & 0xFFu;
            dot0D += (float)(int)(b0D & 0x0F) * xv[2 * j] + (float)(int)(b0D >> 4) * xv[2 * j + 1];
            dot1D += (float)(int)(b1D & 0x0F) * yv[2 * j] + (float)(int)(b1D >> 4) * yv[2 * j + 1];
        }
        a0A += d0A * dot0A + m0A * sum0;
        a1A += d1A * dot1A + m1A * sum1;
        a0B += d0B * dot0B + m0B * sum0;
        a1B += d1B * dot1B + m1B * sum1;
        a0C += d0C * dot0C + m0C * sum0;
        a1C += d1C * dot1C + m1C * sum1;
        a0D += d0D * dot0D + m0D * sum0;
        a1D += d1D * dot1D + m1D * sum1;
    }
    if (i < nU)
    {
        unsigned int v0A = qwA[i];
        unsigned int v0B = 0u, v0C = 0u, v0D = 0u;
        int s0 = i >> 2;
        float d0A = h2f(__ldg(scA + 2 * s0)), m0A = h2f(__ldg(scA + 2 * s0 + 1));
        float d0B = 0.f, m0B = 0.f, d0C = 0.f, m0C = 0.f, d0D = 0.f, m0D = 0.f;
        if (hB) { v0B = qwB[i]; d0B = h2f(__ldg(scB + 2 * s0)); m0B = h2f(__ldg(scB + 2 * s0 + 1)); }
        if (hC) { v0C = qwC[i]; d0C = h2f(__ldg(scC + 2 * s0)); m0C = h2f(__ldg(scC + 2 * s0 + 1)); }
        if (hD) { v0D = qwD[i]; d0D = h2f(__ldg(scD + 2 * s0)); m0D = h2f(__ldg(scD + 2 * s0 + 1)); }
        float4 xa = __ldg((const float4*)(x + 8 * i));
        float4 xb = __ldg((const float4*)(x + 8 * i + 4));
        float xv[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w };
        float sum0 = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; k++) sum0 += xv[k];
        float dot0A = 0.f, dot0B = 0.f, dot0C = 0.f, dot0D = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; j++)
        {
            unsigned int b0A = (v0A >> (8 * j)) & 0xFFu;
            unsigned int b0B = (v0B >> (8 * j)) & 0xFFu;
            unsigned int b0C = (v0C >> (8 * j)) & 0xFFu;
            unsigned int b0D = (v0D >> (8 * j)) & 0xFFu;
            dot0A += (float)(int)(b0A & 0x0F) * xv[2 * j] + (float)(int)(b0A >> 4) * xv[2 * j + 1];
            dot0B += (float)(int)(b0B & 0x0F) * xv[2 * j] + (float)(int)(b0B >> 4) * xv[2 * j + 1];
            dot0C += (float)(int)(b0C & 0x0F) * xv[2 * j] + (float)(int)(b0C >> 4) * xv[2 * j + 1];
            dot0D += (float)(int)(b0D & 0x0F) * xv[2 * j] + (float)(int)(b0D >> 4) * xv[2 * j + 1];
        }
        a0A += d0A * dot0A + m0A * sum0;
        a0B += d0B * dot0B + m0B * sum0;
        a0C += d0C * dot0C + m0C * sum0;
        a0D += d0D * dot0D + m0D * sum0;
    }
    float accA = warp_sum(a0A + a1A);
    if (lane == 0) y[row0] = accA;
    if (hB) { float acc = warp_sum(a0B + a1B); if (lane == 0) y[row0 + 1] = acc; }
    if (hC) { float acc = warp_sum(a0C + a1C); if (lane == 0) y[row0 + 2] = acc; }
    if (hD) { float acc = warp_sum(a0D + a1D); if (lane == 0) y[row0 + 3] = acc; }
}

// 2-rows-per-warp Q4_0 with SwiGLU epilogue (mirrors gemv_plane_q4_0_sil).
extern "C" __global__ void gemv_plane_q4_0_sil_x2(const uint8_t* __restrict__ Q, const __half* __restrict__ SC,
                                                  const float* __restrict__ x, const float* __restrict__ gate,
                                                  float* __restrict__ y,
                                                  int rows, int cols, long long qRowBytes)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nwarp = (int)(blockDim.x >> 5);
    const int row0 = (blockIdx.x * nwarp + warp) * 2;
    const int row1 = row0 + 1;
    if (row0 >= rows) return;
    const bool hasB = row1 < rows;
    const unsigned int* qwA = (const unsigned int*)(Q + (long long)row0 * qRowBytes);
    const unsigned int* qwB = qwA + (qRowBytes >> 2);
    const __half* scA = SC + (long long)row0 * (cols >> 5);
    const __half* scB = scA + (cols >> 5);
    const int nU = cols >> 3;
    float a0A = 0.f, a1A = 0.f, a0B = 0.f, a1B = 0.f;
    int i = lane;
    for (; i + 32 < nU; i += 64)
    {
        unsigned int v0A = qwA[i], v1A = qwA[i + 32];
        unsigned int v0B = 0u, v1B = 0u;
        float d0A = h2f(__ldg(scA + (i >> 2))), d1A = h2f(__ldg(scA + ((i + 32) >> 2)));
        float d0B = 0.f, d1B = 0.f;
        if (hasB)
        {
            v0B = qwB[i]; v1B = qwB[i + 32];
            d0B = h2f(__ldg(scB + (i >> 2))); d1B = h2f(__ldg(scB + ((i + 32) >> 2)));
        }
        float4 xa = __ldg((const float4*)(x + 8 * i));
        float4 xb = __ldg((const float4*)(x + 8 * i + 4));
        float4 xc = __ldg((const float4*)(x + 8 * (i + 32)));
        float4 xd = __ldg((const float4*)(x + 8 * (i + 32) + 4));
        float xv[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w };
        float yv[8] = { xc.x, xc.y, xc.z, xc.w, xd.x, xd.y, xd.z, xd.w };
        #pragma unroll
        for (int j = 0; j < 4; j++)
        {
            unsigned int b0A = (v0A >> (8 * j)) & 0xFFu;
            unsigned int b1A = (v1A >> (8 * j)) & 0xFFu;
            float lo0A = (float)(int)(b0A & 0x0F) - 8.f, hi0A = (float)(int)(b0A >> 4) - 8.f;
            float lo1A = (float)(int)(b1A & 0x0F) - 8.f, hi1A = (float)(int)(b1A >> 4) - 8.f;
            a0A += d0A * (lo0A * xv[2 * j] + hi0A * xv[2 * j + 1]);
            a1A += d1A * (lo1A * yv[2 * j] + hi1A * yv[2 * j + 1]);
            unsigned int b0B = (v0B >> (8 * j)) & 0xFFu;
            unsigned int b1B = (v1B >> (8 * j)) & 0xFFu;
            float lo0B = (float)(int)(b0B & 0x0F) - 8.f, hi0B = (float)(int)(b0B >> 4) - 8.f;
            float lo1B = (float)(int)(b1B & 0x0F) - 8.f, hi1B = (float)(int)(b1B >> 4) - 8.f;
            a0B += d0B * (lo0B * xv[2 * j] + hi0B * xv[2 * j + 1]);
            a1B += d1B * (lo1B * yv[2 * j] + hi1B * yv[2 * j + 1]);
        }
    }
    if (i < nU)
    {
        unsigned int v0A = qwA[i];
        unsigned int v0B = 0u;
        float d0A = h2f(__ldg(scA + (i >> 2)));
        float d0B = 0.f;
        if (hasB) { v0B = qwB[i]; d0B = h2f(__ldg(scB + (i >> 2))); }
        float4 xa = __ldg((const float4*)(x + 8 * i));
        float4 xb = __ldg((const float4*)(x + 8 * i + 4));
        float xv[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w };
        #pragma unroll
        for (int j = 0; j < 4; j++)
        {
            unsigned int b0A = (v0A >> (8 * j)) & 0xFFu;
            unsigned int b0B = (v0B >> (8 * j)) & 0xFFu;
            float lo0A = (float)(int)(b0A & 0x0F) - 8.f, hi0A = (float)(int)(b0A >> 4) - 8.f;
            float lo0B = (float)(int)(b0B & 0x0F) - 8.f, hi0B = (float)(int)(b0B >> 4) - 8.f;
            a0A += d0A * (lo0A * xv[2 * j] + hi0A * xv[2 * j + 1]);
            a0B += d0B * (lo0B * xv[2 * j] + hi0B * xv[2 * j + 1]);
        }
    }
    float accA = warp_sum(a0A + a1A);
    if (lane == 0) y[row0] = siluF(__ldg(gate + row0)) * accA;
    if (hasB)
    {
        float accB = warp_sum(a0B + a1B);
        if (lane == 0) y[row1] = siluF(__ldg(gate + row1)) * accB;
    }
}

// 4-rows-per-warp Q4_0 with SwiGLU epilogue (mirrors gemv_plane_q4_0_x4).
extern "C" __global__ void gemv_plane_q4_0_sil_x4(const uint8_t* __restrict__ Q, const __half* __restrict__ SC,
                                                  const float* __restrict__ x, const float* __restrict__ gate,
                                                  float* __restrict__ y,
                                                  int rows, int cols, long long qRowBytes)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nwarp = (int)(blockDim.x >> 5);
    const int row0 = (blockIdx.x * nwarp + warp) * 4;
    if (row0 >= rows) return;
    const bool hB = row0 + 1 < rows, hC = row0 + 2 < rows, hD = row0 + 3 < rows;
    const unsigned int* qwA = (const unsigned int*)(Q + (long long)row0 * qRowBytes);
    const unsigned int* qwB = qwA + (qRowBytes >> 2);
    const unsigned int* qwC = qwB + (qRowBytes >> 2);
    const unsigned int* qwD = qwC + (qRowBytes >> 2);
    const __half* scA = SC + (long long)row0 * (cols >> 5);
    const __half* scB = scA + (cols >> 5);
    const __half* scC = scB + (cols >> 5);
    const __half* scD = scC + (cols >> 5);
    const int nU = cols >> 3;
    float a0A = 0.f, a1A = 0.f, a0B = 0.f, a1B = 0.f;
    float a0C = 0.f, a1C = 0.f, a0D = 0.f, a1D = 0.f;
    int i = lane;
    for (; i + 32 < nU; i += 64)
    {
        unsigned int v0A = qwA[i], v1A = qwA[i + 32];
        unsigned int v0B = 0u, v1B = 0u, v0C = 0u, v1C = 0u, v0D = 0u, v1D = 0u;
        float d0A = h2f(__ldg(scA + (i >> 2))), d1A = h2f(__ldg(scA + ((i + 32) >> 2)));
        float d0B = 0.f, d1B = 0.f, d0C = 0.f, d1C = 0.f, d0D = 0.f, d1D = 0.f;
        if (hB) { v0B = qwB[i]; v1B = qwB[i + 32]; d0B = h2f(__ldg(scB + (i >> 2))); d1B = h2f(__ldg(scB + ((i + 32) >> 2))); }
        if (hC) { v0C = qwC[i]; v1C = qwC[i + 32]; d0C = h2f(__ldg(scC + (i >> 2))); d1C = h2f(__ldg(scC + ((i + 32) >> 2))); }
        if (hD) { v0D = qwD[i]; v1D = qwD[i + 32]; d0D = h2f(__ldg(scD + (i >> 2))); d1D = h2f(__ldg(scD + ((i + 32) >> 2))); }
        float4 xa = __ldg((const float4*)(x + 8 * i));
        float4 xb = __ldg((const float4*)(x + 8 * i + 4));
        float4 xc = __ldg((const float4*)(x + 8 * (i + 32)));
        float4 xd = __ldg((const float4*)(x + 8 * (i + 32) + 4));
        float xv[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w };
        float yv[8] = { xc.x, xc.y, xc.z, xc.w, xd.x, xd.y, xd.z, xd.w };
        #pragma unroll
        for (int j = 0; j < 4; j++)
        {
            unsigned int b0A = (v0A >> (8 * j)) & 0xFFu;
            unsigned int b1A = (v1A >> (8 * j)) & 0xFFu;
            float lo0A = (float)(int)(b0A & 0x0F) - 8.f, hi0A = (float)(int)(b0A >> 4) - 8.f;
            float lo1A = (float)(int)(b1A & 0x0F) - 8.f, hi1A = (float)(int)(b1A >> 4) - 8.f;
            a0A += d0A * (lo0A * xv[2 * j] + hi0A * xv[2 * j + 1]);
            a1A += d1A * (lo1A * yv[2 * j] + hi1A * yv[2 * j + 1]);
            unsigned int b0B = (v0B >> (8 * j)) & 0xFFu;
            unsigned int b1B = (v1B >> (8 * j)) & 0xFFu;
            float lo0B = (float)(int)(b0B & 0x0F) - 8.f, hi0B = (float)(int)(b0B >> 4) - 8.f;
            float lo1B = (float)(int)(b1B & 0x0F) - 8.f, hi1B = (float)(int)(b1B >> 4) - 8.f;
            a0B += d0B * (lo0B * xv[2 * j] + hi0B * xv[2 * j + 1]);
            a1B += d1B * (lo1B * yv[2 * j] + hi1B * yv[2 * j + 1]);
            unsigned int b0C = (v0C >> (8 * j)) & 0xFFu;
            unsigned int b1C = (v1C >> (8 * j)) & 0xFFu;
            float lo0C = (float)(int)(b0C & 0x0F) - 8.f, hi0C = (float)(int)(b0C >> 4) - 8.f;
            float lo1C = (float)(int)(b1C & 0x0F) - 8.f, hi1C = (float)(int)(b1C >> 4) - 8.f;
            a0C += d0C * (lo0C * xv[2 * j] + hi0C * xv[2 * j + 1]);
            a1C += d1C * (lo1C * yv[2 * j] + hi1C * yv[2 * j + 1]);
            unsigned int b0D = (v0D >> (8 * j)) & 0xFFu;
            unsigned int b1D = (v1D >> (8 * j)) & 0xFFu;
            float lo0D = (float)(int)(b0D & 0x0F) - 8.f, hi0D = (float)(int)(b0D >> 4) - 8.f;
            float lo1D = (float)(int)(b1D & 0x0F) - 8.f, hi1D = (float)(int)(b1D >> 4) - 8.f;
            a0D += d0D * (lo0D * xv[2 * j] + hi0D * xv[2 * j + 1]);
            a1D += d1D * (lo1D * yv[2 * j] + hi1D * yv[2 * j + 1]);
        }
    }
    if (i < nU)
    {
        unsigned int v0A = qwA[i];
        unsigned int v0B = 0u, v0C = 0u, v0D = 0u;
        float d0A = h2f(__ldg(scA + (i >> 2)));
        float d0B = 0.f, d0C = 0.f, d0D = 0.f;
        if (hB) { v0B = qwB[i]; d0B = h2f(__ldg(scB + (i >> 2))); }
        if (hC) { v0C = qwC[i]; d0C = h2f(__ldg(scC + (i >> 2))); }
        if (hD) { v0D = qwD[i]; d0D = h2f(__ldg(scD + (i >> 2))); }
        float4 xa = __ldg((const float4*)(x + 8 * i));
        float4 xb = __ldg((const float4*)(x + 8 * i + 4));
        float xv[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w };
        #pragma unroll
        for (int j = 0; j < 4; j++)
        {
            unsigned int b0A = (v0A >> (8 * j)) & 0xFFu;
            float lo0A = (float)(int)(b0A & 0x0F) - 8.f, hi0A = (float)(int)(b0A >> 4) - 8.f;
            a0A += d0A * (lo0A * xv[2 * j] + hi0A * xv[2 * j + 1]);
            unsigned int b0B = (v0B >> (8 * j)) & 0xFFu;
            float lo0B = (float)(int)(b0B & 0x0F) - 8.f, hi0B = (float)(int)(b0B >> 4) - 8.f;
            a0B += d0B * (lo0B * xv[2 * j] + hi0B * xv[2 * j + 1]);
            unsigned int b0C = (v0C >> (8 * j)) & 0xFFu;
            float lo0C = (float)(int)(b0C & 0x0F) - 8.f, hi0C = (float)(int)(b0C >> 4) - 8.f;
            a0C += d0C * (lo0C * xv[2 * j] + hi0C * xv[2 * j + 1]);
            unsigned int b0D = (v0D >> (8 * j)) & 0xFFu;
            float lo0D = (float)(int)(b0D & 0x0F) - 8.f, hi0D = (float)(int)(b0D >> 4) - 8.f;
            a0D += d0D * (lo0D * xv[2 * j] + hi0D * xv[2 * j + 1]);
        }
    }
    float accA = warp_sum(a0A + a1A);
    if (lane == 0) y[row0] = siluF(__ldg(gate + row0)) * accA;
    if (hB) { float acc = warp_sum(a0B + a1B); if (lane == 0) y[row0 + 1] = siluF(__ldg(gate + row0 + 1)) * acc; }
    if (hC) { float acc = warp_sum(a0C + a1C); if (lane == 0) y[row0 + 2] = siluF(__ldg(gate + row0 + 2)) * acc; }
    if (hD) { float acc = warp_sum(a0D + a1D); if (lane == 0) y[row0 + 3] = siluF(__ldg(gate + row0 + 3)) * acc; }
}

extern "C" __global__ void gemv_plane_q4_1(const uint8_t* __restrict__ Q, const __half* __restrict__ SC,
                                           const float* __restrict__ x, float* __restrict__ y,
                                           int rows, int cols, long long qRowBytes)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nwarp = (int)(blockDim.x >> 5);
    const int row = blockIdx.x * nwarp + warp;
    if (row >= rows) return;
    const unsigned int* qw = (const unsigned int*)(Q + (long long)row * qRowBytes);
    const __half* scw = SC + (long long)row * ((cols >> 5) << 1);
    const int nU = cols >> 3;
    float a0 = 0.f, a1 = 0.f;
    int i = lane;
    for (; i + 32 < nU; i += 64)
    {
        unsigned int v0 = qw[i], v1 = qw[i + 32];
        int s0 = i >> 2, s1 = (i + 32) >> 2;
        float d0 = h2f(__ldg(scw + 2 * s0)), m0 = h2f(__ldg(scw + 2 * s0 + 1));
        float d1 = h2f(__ldg(scw + 2 * s1)), m1 = h2f(__ldg(scw + 2 * s1 + 1));
        float4 xa = __ldg((const float4*)(x + 8 * i));
        float4 xb = __ldg((const float4*)(x + 8 * i + 4));
        float4 xc = __ldg((const float4*)(x + 8 * (i + 32)));
        float4 xd = __ldg((const float4*)(x + 8 * (i + 32) + 4));
        float xv[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w };
        float yv[8] = { xc.x, xc.y, xc.z, xc.w, xd.x, xd.y, xd.z, xd.w };
        float dot0 = 0.f, dot1 = 0.f, sum0 = 0.f, sum1 = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; k++) { sum0 += xv[k]; sum1 += yv[k]; }
        #pragma unroll
        for (int j = 0; j < 4; j++)
        {
            unsigned int b0 = (v0 >> (8 * j)) & 0xFFu;
            unsigned int b1 = (v1 >> (8 * j)) & 0xFFu;
            dot0 += (float)(int)(b0 & 0x0F) * xv[2 * j] + (float)(int)(b0 >> 4) * xv[2 * j + 1];
            dot1 += (float)(int)(b1 & 0x0F) * yv[2 * j] + (float)(int)(b1 >> 4) * yv[2 * j + 1];
        }
        a0 += d0 * dot0 + m0 * sum0;
        a1 += d1 * dot1 + m1 * sum1;
    }
    if (i < nU)
    {
        unsigned int v0 = qw[i];
        int s0 = i >> 2;
        float d0 = h2f(__ldg(scw + 2 * s0)), m0 = h2f(__ldg(scw + 2 * s0 + 1));
        float4 xa = __ldg((const float4*)(x + 8 * i));
        float4 xb = __ldg((const float4*)(x + 8 * i + 4));
        float xv[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w };
        float dot0 = 0.f, sum0 = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; k++) sum0 += xv[k];
        #pragma unroll
        for (int j = 0; j < 4; j++)
        {
            unsigned int b0 = (v0 >> (8 * j)) & 0xFFu;
            dot0 += (float)(int)(b0 & 0x0F) * xv[2 * j] + (float)(int)(b0 >> 4) * xv[2 * j + 1];
        }
        a0 += d0 * dot0 + m0 * sum0;
    }
    float acc = warp_sum(a0 + a1);
    if (lane == 0) y[row] = acc;
}

extern "C" __global__ void gemv_plane_q5_k(const uint8_t* __restrict__ Q, const float* __restrict__ SC,
                                           const float* __restrict__ x, float* __restrict__ y,
                                           int rows, int cols, long long qRowBytes)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nwarp = (int)(blockDim.x >> 5);
    const int row = blockIdx.x * nwarp + warp;
    if (row >= rows) return;
    const uint2* qw = (const uint2*)(Q + (long long)row * qRowBytes);
    const float* scw = SC + (long long)row * ((cols >> 5) << 1);
    const int nJ = cols >> 3;
    float a0 = 0.f, a1 = 0.f;
    int j = lane;
    for (; j + 32 < nJ; j += 64)
    {
        uint2 v0 = qw[j], v1 = qw[j + 32];
        int s0 = j >> 2, s1 = (j + 32) >> 2;
        float ds0 = __ldg(scw + 2 * s0), dm0 = __ldg(scw + 2 * s0 + 1);
        float ds1 = __ldg(scw + 2 * s1), dm1 = __ldg(scw + 2 * s1 + 1);
        float4 xa = __ldg((const float4*)(x + 8 * j));
        float4 xb = __ldg((const float4*)(x + 8 * j + 4));
        float4 xc = __ldg((const float4*)(x + 8 * (j + 32)));
        float4 xd = __ldg((const float4*)(x + 8 * (j + 32) + 4));
        float xv[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w };
        float yv[8] = { xc.x, xc.y, xc.z, xc.w, xd.x, xd.y, xd.z, xd.w };
        #pragma unroll
        for (int k = 0; k < 4; k++)
        {
            float f0 = (float)(int8_t)((v0.x >> (8 * k)) & 0xFFu);
            float f1 = (float)(int8_t)((v0.y >> (8 * k)) & 0xFFu);
            float f2 = (float)(int8_t)((v1.x >> (8 * k)) & 0xFFu);
            float f3 = (float)(int8_t)((v1.y >> (8 * k)) & 0xFFu);
            a0 += (ds0 * f0 - dm0) * xv[k] + (ds0 * f1 - dm0) * xv[k + 4];
            a1 += (ds1 * f2 - dm1) * yv[k] + (ds1 * f3 - dm1) * yv[k + 4];
        }
    }
    if (j < nJ)
    {
        uint2 v0 = qw[j];
        int s0 = j >> 2;
        float ds0 = __ldg(scw + 2 * s0), dm0 = __ldg(scw + 2 * s0 + 1);
        float4 xa = __ldg((const float4*)(x + 8 * j));
        float4 xb = __ldg((const float4*)(x + 8 * j + 4));
        float xv[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w };
        #pragma unroll
        for (int k = 0; k < 4; k++)
        {
            float f0 = (float)(int8_t)((v0.x >> (8 * k)) & 0xFFu);
            float f1 = (float)(int8_t)((v0.y >> (8 * k)) & 0xFFu);
            a0 += (ds0 * f0 - dm0) * xv[k] + (ds0 * f1 - dm0) * xv[k + 4];
        }
    }
    float acc = warp_sum(a0 + a1);
    if (lane == 0) y[row] = acc;
}

extern "C" __global__ void gemv_plane_q6_k(const uint8_t* __restrict__ Q, const __half* __restrict__ SC,
                                           const float* __restrict__ x, float* __restrict__ y,
                                           int rows, int cols, long long qRowBytes)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nwarp = (int)(blockDim.x >> 5);
    const int row = blockIdx.x * nwarp + warp;
    if (row >= rows) return;
    const uint2* qw = (const uint2*)(Q + (long long)row * qRowBytes);
    const __half* scw = SC + (long long)row * (cols >> 4);
    const int nJ = cols >> 3;
    float a0 = 0.f, a1 = 0.f;
    int j = lane;
    for (; j + 32 < nJ; j += 64)
    {
        uint2 v0 = qw[j], v1 = qw[j + 32];
        float ds0 = h2f(__ldg(scw + (j >> 1))), ds1 = h2f(__ldg(scw + ((j + 32) >> 1)));
        float4 xa = __ldg((const float4*)(x + 8 * j));
        float4 xb = __ldg((const float4*)(x + 8 * j + 4));
        float4 xc = __ldg((const float4*)(x + 8 * (j + 32)));
        float4 xd = __ldg((const float4*)(x + 8 * (j + 32) + 4));
        float xv[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w };
        float yv[8] = { xc.x, xc.y, xc.z, xc.w, xd.x, xd.y, xd.z, xd.w };
        #pragma unroll
        for (int k = 0; k < 4; k++)
        {
            float f0 = (float)(int8_t)((v0.x >> (8 * k)) & 0xFFu);
            float f1 = (float)(int8_t)((v0.y >> (8 * k)) & 0xFFu);
            float f2 = (float)(int8_t)((v1.x >> (8 * k)) & 0xFFu);
            float f3 = (float)(int8_t)((v1.y >> (8 * k)) & 0xFFu);
            a0 += (ds0 * f0) * xv[k] + (ds0 * f1) * xv[k + 4];
            a1 += (ds1 * f2) * yv[k] + (ds1 * f3) * yv[k + 4];
        }
    }
    if (j < nJ)
    {
        uint2 v0 = qw[j];
        float ds0 = h2f(__ldg(scw + (j >> 1)));
        float4 xa = __ldg((const float4*)(x + 8 * j));
        float4 xb = __ldg((const float4*)(x + 8 * j + 4));
        float xv[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w };
        #pragma unroll
        for (int k = 0; k < 4; k++)
        {
            float f0 = (float)(int8_t)((v0.x >> (8 * k)) & 0xFFu);
            float f1 = (float)(int8_t)((v0.y >> (8 * k)) & 0xFFu);
            a0 += (ds0 * f0) * xv[k] + (ds0 * f1) * xv[k + 4];
        }
    }
    float acc = warp_sum(a0 + a1);
    if (lane == 0) y[row] = acc;
}
// ---- native Q5_K GEMV: warp-per-row over the ORIGINAL 176 B / 256-elem
//      super-block layout (0.6875 B/elem vs 1.25 for the int8 plane).
//      Lane l owns the 8 consecutive elements [8l, 8l+8) of every super-block:
//      they all live in one 32-elem sub-block (sub = l>>2, positions (l&3)*8..+7),
//      so qs/qh are two aligned uint32 loads each and x is two float4.
//      The 5-bit quant value is rebuilt for all 8 elements with packed-SIMD ops:
//        v = ((qs >> sh) & 0x0F0F0F0F) | (((qh >> sub) & 0x01010101) << 4)
//      where sh picks the low/high nibble (even/odd sub-block). FP shape mirrors
//      gemv_plane_q5_k: 2 accumulators, acc += (ds*v - dm)*x.
extern "C" __global__ void gemv_native_q5_k(const uint8_t* __restrict__ W, const float* __restrict__ x,
                                            float* __restrict__ y, int rows, int cols, long long rowBytes)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nwarp = (int)(blockDim.x >> 5);
    const int row = blockIdx.x * nwarp + warp;
    if (row >= rows) return;
    const uint8_t* wr = W + (long long)row * rowBytes;
    const int nsb = cols >> 8;                       // 256-elem super-blocks per row
    const int sub = lane >> 2;                      // the one sub-block this lane owns
    const int posB = (lane & 3) * 8;               // first position within that sub-block
    const int sh = (sub & 1) * 4;                  // qs nibble side: low (even) / high (odd)
    float a0 = 0.f, a1 = 0.f;

    int sb = 0;
    for (; sb + 1 < nsb; sb += 2)
    {
        #pragma unroll
        for (int u = 0; u < 2; u++)
        {
            const uint8_t* w = wr + (long long)(sb + u) * 176;
            // warp-uniform broadcast: d, dmin, and this lane's sub-block scales
            float d    = h2f(*reinterpret_cast<const __half*>(w));
            float dmin = h2f(*reinterpret_cast<const __half*>(w + 2));
            const uint8_t* scb = w + 4;
            float ds = d * (float)get_scale_min_k4(scb, sub);
            float dm = dmin * (float)get_min_k4(scb, sub);
            // lane's 8 qs bytes and 8 qh bytes (consecutive -> aligned uint32 pairs)
            unsigned int q0 = *reinterpret_cast<const unsigned int*>(w + 48 + (sub >> 1) * 32 + posB);
            unsigned int q1 = *reinterpret_cast<const unsigned int*>(w + 52 + (sub >> 1) * 32 + posB);
            unsigned int h0 = *reinterpret_cast<const unsigned int*>(w + 16 + posB);
            unsigned int h1 = *reinterpret_cast<const unsigned int*>(w + 20 + posB);
            // packed 5-bit values: qs nibble | (qh bit << 4), one per byte
            unsigned int v0 = ((q0 >> sh) & 0x0F0F0F0Fu) | (((h0 >> sub) & 0x01010101u) << 4);
            unsigned int v1 = ((q1 >> sh) & 0x0F0F0F0Fu) | (((h1 >> sub) & 0x01010101u) << 4);
            const float4* xp = (const float4*)(x + (long long)(sb + u) * 256 + lane * 8);
            float4 xa = __ldg(xp), xb = __ldg(xp + 1);
            float xv[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w };
            #pragma unroll
            for (int k = 0; k < 4; k++)
            {
                float f0 = (float)((v0 >> (8 * k)) & 0xFFu);
                float f1 = (float)((v1 >> (8 * k)) & 0xFFu);
                float t0 = ds * f0 - dm;
                float t1 = ds * f1 - dm;
                if (u == 0) a0 += t0 * xv[k] + t1 * xv[k + 4];
                else        a1 += t0 * xv[k] + t1 * xv[k + 4];
            }
        }
    }
    if (sb < nsb)                                  // tail (odd super-block count)
    {
        const uint8_t* w = wr + (long long)sb * 176;
        float d    = h2f(*reinterpret_cast<const __half*>(w));
        float dmin = h2f(*reinterpret_cast<const __half*>(w + 2));
        const uint8_t* scb = w + 4;
        float ds = d * (float)get_scale_min_k4(scb, sub);
        float dm = dmin * (float)get_min_k4(scb, sub);
        unsigned int q0 = *reinterpret_cast<const unsigned int*>(w + 48 + (sub >> 1) * 32 + posB);
        unsigned int q1 = *reinterpret_cast<const unsigned int*>(w + 52 + (sub >> 1) * 32 + posB);
        unsigned int h0 = *reinterpret_cast<const unsigned int*>(w + 16 + posB);
        unsigned int h1 = *reinterpret_cast<const unsigned int*>(w + 20 + posB);
        unsigned int v0 = ((q0 >> sh) & 0x0F0F0F0Fu) | (((h0 >> sub) & 0x01010101u) << 4);
        unsigned int v1 = ((q1 >> sh) & 0x0F0F0F0Fu) | (((h1 >> sub) & 0x01010101u) << 4);
        const float4* xp = (const float4*)(x + (long long)sb * 256 + lane * 8);
        float4 xa = __ldg(xp), xb = __ldg(xp + 1);
        float xv[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w };
        #pragma unroll
        for (int k = 0; k < 4; k++)
        {
            float f0 = (float)((v0 >> (8 * k)) & 0xFFu);
            float f1 = (float)((v1 >> (8 * k)) & 0xFFu);
            a0 += (ds * f0 - dm) * xv[k] + (ds * f1 - dm) * xv[k + 4];
        }
    }
    float acc = warp_sum(a0 + a1);
    if (lane == 0) y[row] = acc;
}

// ---- 2-rows-per-warp Q6_K plane variant (lm_head): dual uint2 q streams + shared
//      x loads. Per-row FP op order matches gemv_plane_q6_k -> bit-identical.
extern "C" __global__ void gemv_plane_q6_k_x2(const uint8_t* __restrict__ Q, const __half* __restrict__ SC,
                                              const float* __restrict__ x, float* __restrict__ y,
                                              int rows, int cols, long long qRowBytes)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nwarp = (int)(blockDim.x >> 5);
    const int row0 = (blockIdx.x * nwarp + warp) * 2;
    const int row1 = row0 + 1;
    if (row0 >= rows) return;
    const bool hasB = row1 < rows;
    const uint2* qwA = (const uint2*)(Q + (long long)row0 * qRowBytes);
    const uint2* qwB = qwA + (qRowBytes >> 3);
    const __half* scA = SC + (long long)row0 * (cols >> 4);
    const __half* scB = scA + (cols >> 4);
    const int nJ = cols >> 3;
    float a0A = 0.f, a1A = 0.f, a0B = 0.f, a1B = 0.f;
    int j = lane;
    for (; j + 32 < nJ; j += 64)
    {
        uint2 v0A = qwA[j], v1A = qwA[j + 32];
        uint2 v0B = make_uint2(0u, 0u), v1B = make_uint2(0u, 0u);
        float ds0A = h2f(__ldg(scA + (j >> 1))), ds1A = h2f(__ldg(scA + ((j + 32) >> 1)));
        float ds0B = 0.f, ds1B = 0.f;
        if (hasB)
        {
            v0B = qwB[j]; v1B = qwB[j + 32];
            ds0B = h2f(__ldg(scB + (j >> 1))); ds1B = h2f(__ldg(scB + ((j + 32) >> 1)));
        }
        float4 xa = __ldg((const float4*)(x + 8 * j));
        float4 xb = __ldg((const float4*)(x + 8 * j + 4));
        float4 xc = __ldg((const float4*)(x + 8 * (j + 32)));
        float4 xd = __ldg((const float4*)(x + 8 * (j + 32) + 4));
        float xv[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w };
        float yv[8] = { xc.x, xc.y, xc.z, xc.w, xd.x, xd.y, xd.z, xd.w };
        #pragma unroll
        for (int k = 0; k < 4; k++)
        {
            float f0A = (float)(int8_t)((v0A.x >> (8 * k)) & 0xFFu);
            float f1A = (float)(int8_t)((v0A.y >> (8 * k)) & 0xFFu);
            float f2A = (float)(int8_t)((v1A.x >> (8 * k)) & 0xFFu);
            float f3A = (float)(int8_t)((v1A.y >> (8 * k)) & 0xFFu);
            a0A += (ds0A * f0A) * xv[k] + (ds0A * f1A) * xv[k + 4];
            a1A += (ds1A * f2A) * yv[k] + (ds1A * f3A) * yv[k + 4];
            float f0B = (float)(int8_t)((v0B.x >> (8 * k)) & 0xFFu);
            float f1B = (float)(int8_t)((v0B.y >> (8 * k)) & 0xFFu);
            float f2B = (float)(int8_t)((v1B.x >> (8 * k)) & 0xFFu);
            float f3B = (float)(int8_t)((v1B.y >> (8 * k)) & 0xFFu);
            a0B += (ds0B * f0B) * xv[k] + (ds0B * f1B) * xv[k + 4];
            a1B += (ds1B * f2B) * yv[k] + (ds1B * f3B) * yv[k + 4];
        }
    }
    if (j < nJ)
    {
        uint2 v0A = qwA[j];
        uint2 v0B = make_uint2(0u, 0u);
        float ds0A = h2f(__ldg(scA + (j >> 1)));
        float ds0B = 0.f;
        if (hasB) { v0B = qwB[j]; ds0B = h2f(__ldg(scB + (j >> 1))); }
        float4 xa = __ldg((const float4*)(x + 8 * j));
        float4 xb = __ldg((const float4*)(x + 8 * j + 4));
        float xv[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w };
        #pragma unroll
        for (int k = 0; k < 4; k++)
        {
            float f0A = (float)(int8_t)((v0A.x >> (8 * k)) & 0xFFu);
            float f1A = (float)(int8_t)((v0A.y >> (8 * k)) & 0xFFu);
            a0A += (ds0A * f0A) * xv[k] + (ds0A * f1A) * xv[k + 4];
            float f0B = (float)(int8_t)((v0B.x >> (8 * k)) & 0xFFu);
            float f1B = (float)(int8_t)((v0B.y >> (8 * k)) & 0xFFu);
            a0B += (ds0B * f0B) * xv[k] + (ds0B * f1B) * xv[k + 4];
        }
    }
    float accA = warp_sum(a0A + a1A);
    if (lane == 0) y[row0] = accA;
    if (hasB)
    {
        float accB = warp_sum(a0B + a1B);
        if (lane == 0) y[row1] = accB;
    }
}

// ---- 4-rows-per-warp Q6_K plane variant (lm_head): quad uint2 q streams + shared
//      x loads. Per-row FP op order matches gemv_plane_q6_k_x2 -> bit-identical.
extern "C" __global__ void gemv_plane_q6_k_x4(const uint8_t* __restrict__ Q, const __half* __restrict__ SC,
                                              const float* __restrict__ x, float* __restrict__ y,
                                              int rows, int cols, long long qRowBytes)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nwarp = (int)(blockDim.x >> 5);
    const int row0 = (blockIdx.x * nwarp + warp) * 4;
    if (row0 >= rows) return;
    const bool hB = row0 + 1 < rows, hC = row0 + 2 < rows, hD = row0 + 3 < rows;
    const uint2* qwA = (const uint2*)(Q + (long long)row0 * qRowBytes);
    const uint2* qwB = qwA + (qRowBytes >> 3);
    const uint2* qwC = qwB + (qRowBytes >> 3);
    const uint2* qwD = qwC + (qRowBytes >> 3);
    const __half* scA = SC + (long long)row0 * (cols >> 4);
    const __half* scB = scA + (cols >> 4);
    const __half* scC = scB + (cols >> 4);
    const __half* scD = scC + (cols >> 4);
    const int nJ = cols >> 3;
    float a0A = 0.f, a1A = 0.f, a0B = 0.f, a1B = 0.f;
    float a0C = 0.f, a1C = 0.f, a0D = 0.f, a1D = 0.f;
    int j = lane;
    for (; j + 32 < nJ; j += 64)
    {
        uint2 v0A = qwA[j], v1A = qwA[j + 32];
        uint2 v0B = make_uint2(0u, 0u), v1B = make_uint2(0u, 0u);
        uint2 v0C = make_uint2(0u, 0u), v1C = make_uint2(0u, 0u);
        uint2 v0D = make_uint2(0u, 0u), v1D = make_uint2(0u, 0u);
        float ds0A = h2f(__ldg(scA + (j >> 1))), ds1A = h2f(__ldg(scA + ((j + 32) >> 1)));
        float ds0B = 0.f, ds1B = 0.f, ds0C = 0.f, ds1C = 0.f, ds0D = 0.f, ds1D = 0.f;
        if (hB) { v0B = qwB[j]; v1B = qwB[j + 32]; ds0B = h2f(__ldg(scB + (j >> 1))); ds1B = h2f(__ldg(scB + ((j + 32) >> 1))); }
        if (hC) { v0C = qwC[j]; v1C = qwC[j + 32]; ds0C = h2f(__ldg(scC + (j >> 1))); ds1C = h2f(__ldg(scC + ((j + 32) >> 1))); }
        if (hD) { v0D = qwD[j]; v1D = qwD[j + 32]; ds0D = h2f(__ldg(scD + (j >> 1))); ds1D = h2f(__ldg(scD + ((j + 32) >> 1))); }
        float4 xa = __ldg((const float4*)(x + 8 * j));
        float4 xb = __ldg((const float4*)(x + 8 * j + 4));
        float4 xc = __ldg((const float4*)(x + 8 * (j + 32)));
        float4 xd = __ldg((const float4*)(x + 8 * (j + 32) + 4));
        float xv[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w };
        float yv[8] = { xc.x, xc.y, xc.z, xc.w, xd.x, xd.y, xd.z, xd.w };
        #pragma unroll
        for (int k = 0; k < 4; k++)
        {
            float f0A = (float)(int8_t)((v0A.x >> (8 * k)) & 0xFFu);
            float f1A = (float)(int8_t)((v0A.y >> (8 * k)) & 0xFFu);
            float f2A = (float)(int8_t)((v1A.x >> (8 * k)) & 0xFFu);
            float f3A = (float)(int8_t)((v1A.y >> (8 * k)) & 0xFFu);
            a0A += (ds0A * f0A) * xv[k] + (ds0A * f1A) * xv[k + 4];
            a1A += (ds1A * f2A) * yv[k] + (ds1A * f3A) * yv[k + 4];
            float f0B = (float)(int8_t)((v0B.x >> (8 * k)) & 0xFFu);
            float f1B = (float)(int8_t)((v0B.y >> (8 * k)) & 0xFFu);
            float f2B = (float)(int8_t)((v1B.x >> (8 * k)) & 0xFFu);
            float f3B = (float)(int8_t)((v1B.y >> (8 * k)) & 0xFFu);
            a0B += (ds0B * f0B) * xv[k] + (ds0B * f1B) * xv[k + 4];
            a1B += (ds1B * f2B) * yv[k] + (ds1B * f3B) * yv[k + 4];
            float f0C = (float)(int8_t)((v0C.x >> (8 * k)) & 0xFFu);
            float f1C = (float)(int8_t)((v0C.y >> (8 * k)) & 0xFFu);
            float f2C = (float)(int8_t)((v1C.x >> (8 * k)) & 0xFFu);
            float f3C = (float)(int8_t)((v1C.y >> (8 * k)) & 0xFFu);
            a0C += (ds0C * f0C) * xv[k] + (ds0C * f1C) * xv[k + 4];
            a1C += (ds1C * f2C) * yv[k] + (ds1C * f3C) * yv[k + 4];
            float f0D = (float)(int8_t)((v0D.x >> (8 * k)) & 0xFFu);
            float f1D = (float)(int8_t)((v0D.y >> (8 * k)) & 0xFFu);
            float f2D = (float)(int8_t)((v1D.x >> (8 * k)) & 0xFFu);
            float f3D = (float)(int8_t)((v1D.y >> (8 * k)) & 0xFFu);
            a0D += (ds0D * f0D) * xv[k] + (ds0D * f1D) * xv[k + 4];
            a1D += (ds1D * f2D) * yv[k] + (ds1D * f3D) * yv[k + 4];
        }
    }
    if (j < nJ)
    {
        uint2 v0A = qwA[j];
        uint2 v0B = make_uint2(0u, 0u), v0C = make_uint2(0u, 0u), v0D = make_uint2(0u, 0u);
        float ds0A = h2f(__ldg(scA + (j >> 1)));
        float ds0B = 0.f, ds0C = 0.f, ds0D = 0.f;
        if (hB) { v0B = qwB[j]; ds0B = h2f(__ldg(scB + (j >> 1))); }
        if (hC) { v0C = qwC[j]; ds0C = h2f(__ldg(scC + (j >> 1))); }
        if (hD) { v0D = qwD[j]; ds0D = h2f(__ldg(scD + (j >> 1))); }
        float4 xa = __ldg((const float4*)(x + 8 * j));
        float4 xb = __ldg((const float4*)(x + 8 * j + 4));
        float xv[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w };
        #pragma unroll
        for (int k = 0; k < 4; k++)
        {
            float f0A = (float)(int8_t)((v0A.x >> (8 * k)) & 0xFFu);
            float f1A = (float)(int8_t)((v0A.y >> (8 * k)) & 0xFFu);
            a0A += (ds0A * f0A) * xv[k] + (ds0A * f1A) * xv[k + 4];
            float f0B = (float)(int8_t)((v0B.x >> (8 * k)) & 0xFFu);
            float f1B = (float)(int8_t)((v0B.y >> (8 * k)) & 0xFFu);
            a0B += (ds0B * f0B) * xv[k] + (ds0B * f1B) * xv[k + 4];
            float f0C = (float)(int8_t)((v0C.x >> (8 * k)) & 0xFFu);
            float f1C = (float)(int8_t)((v0C.y >> (8 * k)) & 0xFFu);
            a0C += (ds0C * f0C) * xv[k] + (ds0C * f1C) * xv[k + 4];
            float f0D = (float)(int8_t)((v0D.x >> (8 * k)) & 0xFFu);
            float f1D = (float)(int8_t)((v0D.y >> (8 * k)) & 0xFFu);
            a0D += (ds0D * f0D) * xv[k] + (ds0D * f1D) * xv[k + 4];
        }
    }
    float accA = warp_sum(a0A + a1A);
    if (lane == 0) y[row0] = accA;
    if (hB) { float acc = warp_sum(a0B + a1B); if (lane == 0) y[row0 + 1] = acc; }
    if (hC) { float acc = warp_sum(a0C + a1C); if (lane == 0) y[row0 + 2] = acc; }
    if (hD) { float acc = warp_sum(a0D + a1D); if (lane == 0) y[row0 + 3] = acc; }
}

// ---- 2-rows-per-warp native Q5_K (ssm_out): x loaded once per super-block for
//      both rows (halves x L2 traffic), dual independent row streams for ILP.
//      Per-row FP order matches gemv_native_q5_k (even sb -> a0, odd sb -> a1).
extern "C" __global__ void gemv_native_q5_k_x2(const uint8_t* __restrict__ W, const float* __restrict__ x,
                                               float* __restrict__ y, int rows, int cols, long long rowBytes)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nwarp = (int)(blockDim.x >> 5);
    const int row0 = (blockIdx.x * nwarp + warp) * 2;
    const int row1 = row0 + 1;
    if (row0 >= rows) return;
    const bool hasB = row1 < rows;
    const uint8_t* wA = W + (long long)row0 * rowBytes;
    const uint8_t* wB = wA + rowBytes;
    const int nsb = cols >> 8;
    const int sub = lane >> 2;
    const int posB = (lane & 3) * 8;
    const int sh = (sub & 1) * 4;
    float a0A = 0.f, a1A = 0.f, a0B = 0.f, a1B = 0.f;

    for (int sb = 0; sb < nsb; sb++)
    {
        const float4* xp = (const float4*)(x + (long long)sb * 256 + lane * 8);
        float4 xa = __ldg(xp), xb = __ldg(xp + 1);
        float xv[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w };
        const bool even = (sb & 1) == 0;
        {
            const uint8_t* w = wA + (long long)sb * 176;
            float d = h2f(*reinterpret_cast<const __half*>(w));
            float dmin = h2f(*reinterpret_cast<const __half*>(w + 2));
            const uint8_t* scb = w + 4;
            float ds = d * (float)get_scale_min_k4(scb, sub);
            float dm = dmin * (float)get_min_k4(scb, sub);
            unsigned int q0 = *reinterpret_cast<const unsigned int*>(w + 48 + (sub >> 1) * 32 + posB);
            unsigned int q1 = *reinterpret_cast<const unsigned int*>(w + 52 + (sub >> 1) * 32 + posB);
            unsigned int h0 = *reinterpret_cast<const unsigned int*>(w + 16 + posB);
            unsigned int h1 = *reinterpret_cast<const unsigned int*>(w + 20 + posB);
            unsigned int v0 = ((q0 >> sh) & 0x0F0F0F0Fu) | (((h0 >> sub) & 0x01010101u) << 4);
            unsigned int v1 = ((q1 >> sh) & 0x0F0F0F0Fu) | (((h1 >> sub) & 0x01010101u) << 4);
            #pragma unroll
            for (int k = 0; k < 4; k++)
            {
                float f0 = (float)((v0 >> (8 * k)) & 0xFFu);
                float f1 = (float)((v1 >> (8 * k)) & 0xFFu);
                float t0 = ds * f0 - dm;
                float t1 = ds * f1 - dm;
                if (even) a0A += t0 * xv[k] + t1 * xv[k + 4];
                else      a1A += t0 * xv[k] + t1 * xv[k + 4];
            }
        }
        if (hasB)
        {
            const uint8_t* w = wB + (long long)sb * 176;
            float d = h2f(*reinterpret_cast<const __half*>(w));
            float dmin = h2f(*reinterpret_cast<const __half*>(w + 2));
            const uint8_t* scb = w + 4;
            float ds = d * (float)get_scale_min_k4(scb, sub);
            float dm = dmin * (float)get_min_k4(scb, sub);
            unsigned int q0 = *reinterpret_cast<const unsigned int*>(w + 48 + (sub >> 1) * 32 + posB);
            unsigned int q1 = *reinterpret_cast<const unsigned int*>(w + 52 + (sub >> 1) * 32 + posB);
            unsigned int h0 = *reinterpret_cast<const unsigned int*>(w + 16 + posB);
            unsigned int h1 = *reinterpret_cast<const unsigned int*>(w + 20 + posB);
            unsigned int v0 = ((q0 >> sh) & 0x0F0F0F0Fu) | (((h0 >> sub) & 0x01010101u) << 4);
            unsigned int v1 = ((q1 >> sh) & 0x0F0F0F0Fu) | (((h1 >> sub) & 0x01010101u) << 4);
            #pragma unroll
            for (int k = 0; k < 4; k++)
            {
                float f0 = (float)((v0 >> (8 * k)) & 0xFFu);
                float f1 = (float)((v1 >> (8 * k)) & 0xFFu);
                float t0 = ds * f0 - dm;
                float t1 = ds * f1 - dm;
                if (even) a0B += t0 * xv[k] + t1 * xv[k + 4];
                else      a1B += t0 * xv[k] + t1 * xv[k + 4];
            }
        }
    }
    float accA = warp_sum(a0A + a1A);
    if (lane == 0) y[row0] = accA;
    if (hasB)
    {
        float accB = warp_sum(a0B + a1B);
        if (lane == 0) y[row1] = accB;
    }
}

// ---- two-plane Q6_K GEMV (lm_head): 0.875 B/elem vs 1.125 for the int8 plane.
//      Per 8-elem chunk: one u32 (low nibbles) + one u16 (high 2-bit fields) +
//      one shared half scale. FP shape mirrors gemv_plane_q6_k (a0/a1 accumulators,
//      (k, k+4) pairing) and dequant values are bit-identical (same 6-bit codes,
//      same premultiplied half scales).
extern "C" __global__ void gemv_plane_q6_k_2p(const uint8_t* __restrict__ Q, const __half* __restrict__ SC,
                                              const float* __restrict__ x, float* __restrict__ y,
                                              int rows, int cols, long long loRowBytes)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nwarp = (int)(blockDim.x >> 5);
    const int row = blockIdx.x * nwarp + warp;
    if (row >= rows) return;
    const unsigned int* lo = (const unsigned int*)(Q + (long long)row * loRowBytes);
    const unsigned short* hi = (const unsigned short*)(Q + (long long)rows * loRowBytes
                                                     + (long long)row * (loRowBytes >> 1));
    const __half* scw = SC + (long long)row * (cols >> 4);
    const int nJ = cols >> 3;
    float a0 = 0.f, a1 = 0.f;
    int j = lane;
    for (; j + 32 < nJ; j += 64)
    {
        unsigned int l0 = lo[j], l1 = lo[j + 32];
        unsigned int h0 = (unsigned int)hi[j], h1 = (unsigned int)hi[j + 32];
        float ds0 = h2f(__ldg(scw + (j >> 1))), ds1 = h2f(__ldg(scw + ((j + 32) >> 1)));
        float4 xa = __ldg((const float4*)(x + 8 * j));
        float4 xb = __ldg((const float4*)(x + 8 * j + 4));
        float4 xc = __ldg((const float4*)(x + 8 * (j + 32)));
        float4 xd = __ldg((const float4*)(x + 8 * (j + 32) + 4));
        float xv[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w };
        float yv[8] = { xc.x, xc.y, xc.z, xc.w, xd.x, xd.y, xd.z, xd.w };
        #pragma unroll
        for (int k = 0; k < 4; k++)
        {
            float f0 = (float)((int)(((l0 >> (4 * k)) & 0xFu) | (((h0 >> (2 * k)) & 3u) << 4))) - 32.f;
            float f1 = (float)((int)(((l0 >> (4 * k + 16)) & 0xFu) | (((h0 >> (2 * k + 8)) & 3u) << 4))) - 32.f;
            float f2 = (float)((int)(((l1 >> (4 * k)) & 0xFu) | (((h1 >> (2 * k)) & 3u) << 4))) - 32.f;
            float f3 = (float)((int)(((l1 >> (4 * k + 16)) & 0xFu) | (((h1 >> (2 * k + 8)) & 3u) << 4))) - 32.f;
            a0 += (ds0 * f0) * xv[k] + (ds0 * f1) * xv[k + 4];
            a1 += (ds1 * f2) * yv[k] + (ds1 * f3) * yv[k + 4];
        }
    }
    if (j < nJ)
    {
        unsigned int l0 = lo[j];
        unsigned int h0 = (unsigned int)hi[j];
        float ds0 = h2f(__ldg(scw + (j >> 1)));
        float4 xa = __ldg((const float4*)(x + 8 * j));
        float4 xb = __ldg((const float4*)(x + 8 * j + 4));
        float xv[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w };
        #pragma unroll
        for (int k = 0; k < 4; k++)
        {
            float f0 = (float)((int)(((l0 >> (4 * k)) & 0xFu) | (((h0 >> (2 * k)) & 3u) << 4))) - 32.f;
            float f1 = (float)((int)(((l0 >> (4 * k + 16)) & 0xFu) | (((h0 >> (2 * k + 8)) & 3u) << 4))) - 32.f;
            a0 += (ds0 * f0) * xv[k] + (ds0 * f1) * xv[k + 4];
        }
    }
    float acc = warp_sum(a0 + a1);
    if (lane == 0) y[row] = acc;
}

// ---- 2-rows-per-warp two-plane Q6_K (lm_head): dual row streams + shared x loads.
//      Per-row FP op order matches gemv_plane_q6_k_2p -> bit-identical.
extern "C" __global__ void gemv_plane_q6_k_2p_x2(const uint8_t* __restrict__ Q, const __half* __restrict__ SC,
                                                 const float* __restrict__ x, float* __restrict__ y,
                                                 int rows, int cols, long long loRowBytes)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nwarp = (int)(blockDim.x >> 5);
    const int row0 = (blockIdx.x * nwarp + warp) * 2;
    const int row1 = row0 + 1;
    if (row0 >= rows) return;
    const bool hasB = row1 < rows;
    const unsigned int* loA = (const unsigned int*)(Q + (long long)row0 * loRowBytes);
    const unsigned int* loB = loA + (loRowBytes >> 2);
    // high plane: byte arithmetic (row stride = loRowBytes/2 bytes = loRowBytes>>2 ushorts);
    // ushort* arithmetic here would double the stride (bug seen: row0 ok, rows>=1 wrong).
    const unsigned short* hiA = (const unsigned short*)(Q + (long long)rows * loRowBytes
                                                      + (long long)row0 * (loRowBytes >> 1));
    const unsigned short* hiB = (const unsigned short*)(Q + (long long)rows * loRowBytes
                                                      + (long long)row1 * (loRowBytes >> 1));
    const __half* scA = SC + (long long)row0 * (cols >> 4);
    const __half* scB = scA + (cols >> 4);
    const int nJ = cols >> 3;
    float a0A = 0.f, a1A = 0.f, a0B = 0.f, a1B = 0.f;
    int j = lane;
    for (; j + 32 < nJ; j += 64)
    {
        unsigned int l0A = loA[j], l1A = loA[j + 32];
        unsigned int h0A = (unsigned int)hiA[j], h1A = (unsigned int)hiA[j + 32];
        unsigned int l0B = 0u, l1B = 0u, h0B = 0u, h1B = 0u;
        float ds0A = h2f(__ldg(scA + (j >> 1))), ds1A = h2f(__ldg(scA + ((j + 32) >> 1)));
        float ds0B = 0.f, ds1B = 0.f;
        if (hasB)
        {
            l0B = loB[j]; l1B = loB[j + 32];
            h0B = (unsigned int)hiB[j]; h1B = (unsigned int)hiB[j + 32];
            ds0B = h2f(__ldg(scB + (j >> 1))); ds1B = h2f(__ldg(scB + ((j + 32) >> 1)));
        }
        float4 xa = __ldg((const float4*)(x + 8 * j));
        float4 xb = __ldg((const float4*)(x + 8 * j + 4));
        float4 xc = __ldg((const float4*)(x + 8 * (j + 32)));
        float4 xd = __ldg((const float4*)(x + 8 * (j + 32) + 4));
        float xv[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w };
        float yv[8] = { xc.x, xc.y, xc.z, xc.w, xd.x, xd.y, xd.z, xd.w };
        #pragma unroll
        for (int k = 0; k < 4; k++)
        {
            float f0A = (float)((int)(((l0A >> (4 * k)) & 0xFu) | (((h0A >> (2 * k)) & 3u) << 4))) - 32.f;
            float f1A = (float)((int)(((l0A >> (4 * k + 16)) & 0xFu) | (((h0A >> (2 * k + 8)) & 3u) << 4))) - 32.f;
            float f2A = (float)((int)(((l1A >> (4 * k)) & 0xFu) | (((h1A >> (2 * k)) & 3u) << 4))) - 32.f;
            float f3A = (float)((int)(((l1A >> (4 * k + 16)) & 0xFu) | (((h1A >> (2 * k + 8)) & 3u) << 4))) - 32.f;
            a0A += (ds0A * f0A) * xv[k] + (ds0A * f1A) * xv[k + 4];
            a1A += (ds1A * f2A) * yv[k] + (ds1A * f3A) * yv[k + 4];
            float f0B = (float)((int)(((l0B >> (4 * k)) & 0xFu) | (((h0B >> (2 * k)) & 3u) << 4))) - 32.f;
            float f1B = (float)((int)(((l0B >> (4 * k + 16)) & 0xFu) | (((h0B >> (2 * k + 8)) & 3u) << 4))) - 32.f;
            float f2B = (float)((int)(((l1B >> (4 * k)) & 0xFu) | (((h1B >> (2 * k)) & 3u) << 4))) - 32.f;
            float f3B = (float)((int)(((l1B >> (4 * k + 16)) & 0xFu) | (((h1B >> (2 * k + 8)) & 3u) << 4))) - 32.f;
            a0B += (ds0B * f0B) * xv[k] + (ds0B * f1B) * xv[k + 4];
            a1B += (ds1B * f2B) * yv[k] + (ds1B * f3B) * yv[k + 4];
        }
    }
    if (j < nJ)
    {
        unsigned int l0A = loA[j];
        unsigned int h0A = (unsigned int)hiA[j];
        unsigned int l0B = 0u, h0B = 0u;
        float ds0A = h2f(__ldg(scA + (j >> 1)));
        float ds0B = 0.f;
        if (hasB) { l0B = loB[j]; h0B = (unsigned int)hiB[j]; ds0B = h2f(__ldg(scB + (j >> 1))); }
        float4 xa = __ldg((const float4*)(x + 8 * j));
        float4 xb = __ldg((const float4*)(x + 8 * j + 4));
        float xv[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w };
        #pragma unroll
        for (int k = 0; k < 4; k++)
        {
            float f0A = (float)((int)(((l0A >> (4 * k)) & 0xFu) | (((h0A >> (2 * k)) & 3u) << 4))) - 32.f;
            float f1A = (float)((int)(((l0A >> (4 * k + 16)) & 0xFu) | (((h0A >> (2 * k + 8)) & 3u) << 4))) - 32.f;
            a0A += (ds0A * f0A) * xv[k] + (ds0A * f1A) * xv[k + 4];
            float f0B = (float)((int)(((l0B >> (4 * k)) & 0xFu) | (((h0B >> (2 * k)) & 3u) << 4))) - 32.f;
            float f1B = (float)((int)(((l0B >> (4 * k + 16)) & 0xFu) | (((h0B >> (2 * k + 8)) & 3u) << 4))) - 32.f;
            a0B += (ds0B * f0B) * xv[k] + (ds0B * f1B) * xv[k + 4];
        }
    }
    float accA = warp_sum(a0A + a1A);
    if (lane == 0) y[row0] = accA;
    if (hasB)
    {
        float accB = warp_sum(a0B + a1B);
        if (lane == 0) y[row1] = accB;
    }
}

// ---- plane GEMV with x staged in shared memory ----
// Warp-per-row, but each block's 8 warps share one smem copy of x, cutting the
// redundant L2 traffic for x (every warp otherwise re-reads the full row of x).
extern "C" __global__ void gemv_plane_q4_0_smemx(const uint8_t* __restrict__ Q, const __half* __restrict__ SC,
                                                 const float* __restrict__ x, float* __restrict__ y,
                                                 int rows, int cols, long long qRowBytes)
{
    extern __shared__ float sx[];
    const int n4 = cols >> 2;
    const float4* x4 = (const float4*)x;
    float4* sx4 = (float4*)sx;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) sx4[i] = x4[i];
    __syncthreads();

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nwarp = (int)(blockDim.x >> 5);
    const int row = blockIdx.x * nwarp + warp;
    if (row >= rows) return;
    const unsigned int* qw = (const unsigned int*)(Q + (long long)row * qRowBytes);
    const __half* scw = SC + (long long)row * (cols >> 5);
    const int nU = cols >> 3;
    float a0 = 0.f, a1 = 0.f;
    int i = lane;
    for (; i + 32 < nU; i += 64)
    {
        unsigned int v0 = qw[i], v1 = qw[i + 32];
        float d0 = h2f(__ldg(scw + (i >> 2))), d1 = h2f(__ldg(scw + ((i + 32) >> 2)));
        float4 xa = *(const float4*)(sx + 8 * i);
        float4 xb = *(const float4*)(sx + 8 * i + 4);
        float4 xc = *(const float4*)(sx + 8 * (i + 32));
        float4 xd = *(const float4*)(sx + 8 * (i + 32) + 4);
        float xv[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w };
        float yv[8] = { xc.x, xc.y, xc.z, xc.w, xd.x, xd.y, xd.z, xd.w };
        #pragma unroll
        for (int j = 0; j < 4; j++)
        {
            unsigned int b0 = (v0 >> (8 * j)) & 0xFFu;
            unsigned int b1 = (v1 >> (8 * j)) & 0xFFu;
            float lo0 = (float)(int)(b0 & 0x0F) - 8.f, hi0 = (float)(int)(b0 >> 4) - 8.f;
            float lo1 = (float)(int)(b1 & 0x0F) - 8.f, hi1 = (float)(int)(b1 >> 4) - 8.f;
            a0 += d0 * (lo0 * xv[2 * j] + hi0 * xv[2 * j + 1]);
            a1 += d1 * (lo1 * yv[2 * j] + hi1 * yv[2 * j + 1]);
        }
    }
    if (i < nU)
    {
        unsigned int v0 = qw[i];
        float d0 = h2f(__ldg(scw + (i >> 2)));
        float4 xa = *(const float4*)(sx + 8 * i);
        float4 xb = *(const float4*)(sx + 8 * i + 4);
        float xv[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w };
        #pragma unroll
        for (int j = 0; j < 4; j++)
        {
            unsigned int b0 = (v0 >> (8 * j)) & 0xFFu;
            float lo0 = (float)(int)(b0 & 0x0F) - 8.f, hi0 = (float)(int)(b0 >> 4) - 8.f;
            a0 += d0 * (lo0 * xv[2 * j] + hi0 * xv[2 * j + 1]);
        }
    }
    float acc = warp_sum(a0 + a1);
    if (lane == 0) y[row] = acc;
}

// =====================================================================
// Q8_1 activation quantizer + __dp4a integer dot-product GEMV suite
// Eliminates FP32 dequant + FMA ALU power throttling on Tesla T4 (70W TDP).
// =====================================================================

extern "C" __global__ void quantize_x_q8_1(const float* __restrict__ x,
                                           uint2* __restrict__ xqEo,
                                           uint2* __restrict__ xqSeq,
                                           float2* __restrict__ xmeta,
                                           int cols)
{
    __shared__ int sh[8][32];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * 8 + warp;
    if (b >= (cols >> 5)) return;

    float xv = __ldg(x + b * 32 + lane);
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
    if (lane == 0) xmeta[b] = make_float2(dx, dx * (float)qs);

    sh[warp][lane] = q;
    __syncwarp();
    if (lane < 4)
    {
        int o = lane * 8;
        unsigned int eo0 = (unsigned int)(sh[warp][o + 0] & 0xFF)
                         | ((unsigned int)(sh[warp][o + 2] & 0xFF) << 8)
                         | ((unsigned int)(sh[warp][o + 4] & 0xFF) << 16)
                         | ((unsigned int)(sh[warp][o + 6] & 0xFF) << 24);
        unsigned int eo1 = (unsigned int)(sh[warp][o + 1] & 0xFF)
                         | ((unsigned int)(sh[warp][o + 3] & 0xFF) << 8)
                         | ((unsigned int)(sh[warp][o + 5] & 0xFF) << 16)
                         | ((unsigned int)(sh[warp][o + 7] & 0xFF) << 24);
        xqEo[b * 4 + lane] = make_uint2(eo0, eo1);

        unsigned int sq0 = (unsigned int)(sh[warp][o + 0] & 0xFF)
                         | ((unsigned int)(sh[warp][o + 1] & 0xFF) << 8)
                         | ((unsigned int)(sh[warp][o + 2] & 0xFF) << 16)
                         | ((unsigned int)(sh[warp][o + 3] & 0xFF) << 24);
        unsigned int sq1 = (unsigned int)(sh[warp][o + 4] & 0xFF)
                         | ((unsigned int)(sh[warp][o + 5] & 0xFF) << 8)
                         | ((unsigned int)(sh[warp][o + 6] & 0xFF) << 16)
                         | ((unsigned int)(sh[warp][o + 7] & 0xFF) << 24);
        xqSeq[b * 4 + lane] = make_uint2(sq0, sq1);
    }
}

__device__ __forceinline__ int dp4a_q4_loaded(uint4 w, uint4 x01, uint4 x23)
{
    int sumi = __dp4a((int)(w.x & 0x0F0F0F0Fu), (int)x01.x, 0);
    sumi = __dp4a((int)((w.x >> 4) & 0x0F0F0F0Fu), (int)x01.y, sumi);
    sumi = __dp4a((int)(w.y & 0x0F0F0F0Fu), (int)x01.z, sumi);
    sumi = __dp4a((int)((w.y >> 4) & 0x0F0F0F0Fu), (int)x01.w, sumi);
    sumi = __dp4a((int)(w.z & 0x0F0F0F0Fu), (int)x23.x, sumi);
    sumi = __dp4a((int)((w.z >> 4) & 0x0F0F0F0Fu), (int)x23.y, sumi);
    sumi = __dp4a((int)(w.w & 0x0F0F0F0Fu), (int)x23.z, sumi);
    sumi = __dp4a((int)((w.w >> 4) & 0x0F0F0F0Fu), (int)x23.w, sumi);
    return sumi;
}

__device__ __forceinline__ int dp4a_q4_block(uint4 w, const uint2* xqEo, int b)
{
    const uint4* xp = reinterpret_cast<const uint4*>(xqEo + b * 4);
    uint4 x01 = __ldg(xp);
    uint4 x23 = __ldg(xp + 1);
    return dp4a_q4_loaded(w, x01, x23);
}

extern "C" __global__ void gemv_dp4a_q4_0_x2(const uint8_t* __restrict__ Q, const __half* __restrict__ SC,
                                             const uint2* __restrict__ xqEo, const float2* __restrict__ xmeta,
                                             float* __restrict__ y, int rows, int cols, long long qRowBytes)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nwarp = (int)(blockDim.x >> 5);
    const int row0 = (blockIdx.x * nwarp + warp) * 2;
    const int row1 = row0 + 1;
    if (row0 >= rows) return;
    const bool hasB = row1 < rows;
    const uint4* qwA = (const uint4*)(Q + (long long)row0 * qRowBytes);
    const uint4* qwB = qwA + (qRowBytes >> 4);
    const __half* scA = SC + (long long)row0 * (cols >> 5);
    const __half* scB = scA + (cols >> 5);
    const int nB = cols >> 5;
    float accA = 0.0f, accB = 0.0f;
    for (int b = lane; b < nB; b += 32)
    {
        uint4 wA = __ldg(qwA + b);
        float dA = h2f(__ldg(scA + b));
        float2 xm = __ldg(xmeta + b);
        const uint4* xp = reinterpret_cast<const uint4*>(xqEo + b * 4);
        uint4 x01 = __ldg(xp);
        uint4 x23 = __ldg(xp + 1);
        int sumA = dp4a_q4_loaded(wA, x01, x23);
        accA += dA * fmaf(xm.x, (float)sumA, -8.0f * xm.y);
        if (hasB)
        {
            uint4 wB = __ldg(qwB + b);
            float dB = h2f(__ldg(scB + b));
            int sumB = dp4a_q4_loaded(wB, x01, x23);
            accB += dB * fmaf(xm.x, (float)sumB, -8.0f * xm.y);
        }
    }
    accA = warp_sum(accA);
    if (lane == 0) y[row0] = accA;
    if (hasB)
    {
        accB = warp_sum(accB);
        if (lane == 0) y[row1] = accB;
    }
}

extern "C" __global__ void gemv_dp4a_q4_0_sil_x2(const uint8_t* __restrict__ Q, const __half* __restrict__ SC,
                                                 const uint2* __restrict__ xqEo, const float2* __restrict__ xmeta,
                                                 const float* __restrict__ gate, float* __restrict__ y,
                                                 int rows, int cols, long long qRowBytes)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nwarp = (int)(blockDim.x >> 5);
    const int row0 = (blockIdx.x * nwarp + warp) * 2;
    const int row1 = row0 + 1;
    if (row0 >= rows) return;
    const bool hasB = row1 < rows;
    const uint4* qwA = (const uint4*)(Q + (long long)row0 * qRowBytes);
    const uint4* qwB = qwA + (qRowBytes >> 4);
    const __half* scA = SC + (long long)row0 * (cols >> 5);
    const __half* scB = scA + (cols >> 5);
    const int nB = cols >> 5;
    float accA = 0.0f, accB = 0.0f;
    for (int b = lane; b < nB; b += 32)
    {
        uint4 wA = __ldg(qwA + b);
        float dA = h2f(__ldg(scA + b));
        float2 xm = __ldg(xmeta + b);
        const uint4* xp = reinterpret_cast<const uint4*>(xqEo + b * 4);
        uint4 x01 = __ldg(xp);
        uint4 x23 = __ldg(xp + 1);
        int sumA = dp4a_q4_loaded(wA, x01, x23);
        accA += dA * fmaf(xm.x, (float)sumA, -8.0f * xm.y);
        if (hasB)
        {
            uint4 wB = __ldg(qwB + b);
            float dB = h2f(__ldg(scB + b));
            int sumB = dp4a_q4_loaded(wB, x01, x23);
            accB += dB * fmaf(xm.x, (float)sumB, -8.0f * xm.y);
        }
    }
    accA = warp_sum(accA);
    if (lane == 0) y[row0] = siluF(__ldg(gate + row0)) * accA;
    if (hasB)
    {
        accB = warp_sum(accB);
        if (lane == 0) y[row1] = siluF(__ldg(gate + row1)) * accB;
    }
}

extern "C" __global__ void gemv_dp4a_q4_0_x4(const uint8_t* __restrict__ Q, const __half* __restrict__ SC,
                                             const uint2* __restrict__ xqEo, const float2* __restrict__ xmeta,
                                             float* __restrict__ y, int rows, int cols, long long qRowBytes)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nwarp = (int)(blockDim.x >> 5);
    const int row0 = (blockIdx.x * nwarp + warp) * 4;
    if (row0 >= rows) return;
    const bool hB = row0 + 1 < rows, hC = row0 + 2 < rows, hD = row0 + 3 < rows;
    const uint4* qwA = (const uint4*)(Q + (long long)row0 * qRowBytes);
    const uint4* qwB = qwA + (qRowBytes >> 4);
    const uint4* qwC = qwB + (qRowBytes >> 4);
    const uint4* qwD = qwC + (qRowBytes >> 4);
    const __half* scA = SC + (long long)row0 * (cols >> 5);
    const __half* scB = scA + (cols >> 5);
    const __half* scC = scB + (cols >> 5);
    const __half* scD = scC + (cols >> 5);
    const int nB = cols >> 5;
    float accA = 0.0f, accB = 0.0f, accC = 0.0f, accD = 0.0f;
    for (int b = lane; b < nB; b += 32)
    {
        float2 xm = __ldg(xmeta + b);
        const uint4* xp = reinterpret_cast<const uint4*>(xqEo + b * 4);
        uint4 x01 = __ldg(xp);
        uint4 x23 = __ldg(xp + 1);
        {
            uint4 w = __ldg(qwA + b);
            float d = h2f(__ldg(scA + b));
            accA += d * fmaf(xm.x, (float)dp4a_q4_loaded(w, x01, x23), -8.0f * xm.y);
        }
        if (hB)
        {
            uint4 w = __ldg(qwB + b);
            float d = h2f(__ldg(scB + b));
            accB += d * fmaf(xm.x, (float)dp4a_q4_loaded(w, x01, x23), -8.0f * xm.y);
        }
        if (hC)
        {
            uint4 w = __ldg(qwC + b);
            float d = h2f(__ldg(scC + b));
            accC += d * fmaf(xm.x, (float)dp4a_q4_loaded(w, x01, x23), -8.0f * xm.y);
        }
        if (hD)
        {
            uint4 w = __ldg(qwD + b);
            float d = h2f(__ldg(scD + b));
            accD += d * fmaf(xm.x, (float)dp4a_q4_loaded(w, x01, x23), -8.0f * xm.y);
        }
    }
    accA = warp_sum(accA); if (lane == 0) y[row0] = accA;
    if (hB) { accB = warp_sum(accB); if (lane == 0) y[row0 + 1] = accB; }
    if (hC) { accC = warp_sum(accC); if (lane == 0) y[row0 + 2] = accC; }
    if (hD) { accD = warp_sum(accD); if (lane == 0) y[row0 + 3] = accD; }
}

extern "C" __global__ void gemv_dp4a_q4_0_sil_x4(const uint8_t* __restrict__ Q, const __half* __restrict__ SC,
                                                 const uint2* __restrict__ xqEo, const float2* __restrict__ xmeta,
                                                 const float* __restrict__ gate, float* __restrict__ y,
                                                 int rows, int cols, long long qRowBytes)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nwarp = (int)(blockDim.x >> 5);
    const int row0 = (blockIdx.x * nwarp + warp) * 4;
    if (row0 >= rows) return;
    const bool hB = row0 + 1 < rows, hC = row0 + 2 < rows, hD = row0 + 3 < rows;
    const uint4* qwA = (const uint4*)(Q + (long long)row0 * qRowBytes);
    const uint4* qwB = qwA + (qRowBytes >> 4);
    const uint4* qwC = qwB + (qRowBytes >> 4);
    const uint4* qwD = qwC + (qRowBytes >> 4);
    const __half* scA = SC + (long long)row0 * (cols >> 5);
    const __half* scB = scA + (cols >> 5);
    const __half* scC = scB + (cols >> 5);
    const __half* scD = scC + (cols >> 5);
    const int nB = cols >> 5;
    float accA = 0.0f, accB = 0.0f, accC = 0.0f, accD = 0.0f;
    for (int b = lane; b < nB; b += 32)
    {
        float2 xm = __ldg(xmeta + b);
        const uint4* xp = reinterpret_cast<const uint4*>(xqEo + b * 4);
        uint4 x01 = __ldg(xp);
        uint4 x23 = __ldg(xp + 1);
        {
            uint4 w = __ldg(qwA + b);
            float d = h2f(__ldg(scA + b));
            accA += d * fmaf(xm.x, (float)dp4a_q4_loaded(w, x01, x23), -8.0f * xm.y);
        }
        if (hB)
        {
            uint4 w = __ldg(qwB + b);
            float d = h2f(__ldg(scB + b));
            accB += d * fmaf(xm.x, (float)dp4a_q4_loaded(w, x01, x23), -8.0f * xm.y);
        }
        if (hC)
        {
            uint4 w = __ldg(qwC + b);
            float d = h2f(__ldg(scC + b));
            accC += d * fmaf(xm.x, (float)dp4a_q4_loaded(w, x01, x23), -8.0f * xm.y);
        }
        if (hD)
        {
            uint4 w = __ldg(qwD + b);
            float d = h2f(__ldg(scD + b));
            accD += d * fmaf(xm.x, (float)dp4a_q4_loaded(w, x01, x23), -8.0f * xm.y);
        }
    }
    accA = warp_sum(accA); if (lane == 0) y[row0] = siluF(__ldg(gate + row0)) * accA;
    if (hB) { accB = warp_sum(accB); if (lane == 0) y[row0 + 1] = siluF(__ldg(gate + row0 + 1)) * accB; }
    if (hC) { accC = warp_sum(accC); if (lane == 0) y[row0 + 2] = siluF(__ldg(gate + row0 + 2)) * accC; }
    if (hD) { accD = warp_sum(accD); if (lane == 0) y[row0 + 3] = siluF(__ldg(gate + row0 + 3)) * accD; }
}

extern "C" __global__ void gemv_dp4a_q4_0_2w(const uint8_t* __restrict__ Q, const __half* __restrict__ SC,
                                             const uint2* __restrict__ xqEo, const float2* __restrict__ xmeta,
                                             float* __restrict__ y, int rows, int cols, long long qRowBytes)
{
    __shared__ float ws[8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + (warp >> 1);
    const int wInRow = warp & 1;
    if (row >= rows) return;
    const uint4* qw = (const uint4*)(Q + (long long)row * qRowBytes);
    const __half* sc = SC + (long long)row * (cols >> 5);
    const int nB = cols >> 5;
    float acc = 0.0f;
    for (int b = wInRow * 32 + lane; b < nB; b += 64)
    {
        uint4 w = __ldg(qw + b);
        float d = h2f(__ldg(sc + b));
        float2 xm = __ldg(xmeta + b);
        int sumi = dp4a_q4_block(w, xqEo, b);
        acc += d * fmaf(xm.x, (float)sumi, -8.0f * xm.y);
    }
    acc = warp_sum(acc);
    if (lane == 0) ws[warp] = acc;
    __syncthreads();
    if (wInRow == 0 && lane == 0) y[row] = ws[warp] + ws[warp + 1];
}

extern "C" __global__ void gemv_dp4a_q4_1_2w(const uint8_t* __restrict__ Q, const __half* __restrict__ SC,
                                             const uint2* __restrict__ xqEo, const float2* __restrict__ xmeta,
                                             float* __restrict__ y, int rows, int cols, long long qRowBytes)
{
    __shared__ float ws[8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + (warp >> 1);
    const int wInRow = warp & 1;
    if (row >= rows) return;
    const uint4* qw = (const uint4*)(Q + (long long)row * qRowBytes);
    const __half* sc = SC + (long long)row * ((cols >> 5) << 1);
    const int nB = cols >> 5;
    float acc = 0.0f;
    for (int b = wInRow * 32 + lane; b < nB; b += 64)
    {
        uint4 w = __ldg(qw + b);
        float d = h2f(__ldg(sc + 2 * b));
        float m = h2f(__ldg(sc + 2 * b + 1));
        float2 xm = __ldg(xmeta + b);
        int sumi = dp4a_q4_block(w, xqEo, b);
        acc += fmaf(d * xm.x, (float)sumi, m * xm.y);
    }
    acc = warp_sum(acc);
    if (lane == 0) ws[warp] = acc;
    __syncthreads();
    if (wInRow == 0 && lane == 0) y[row] = ws[warp] + ws[warp + 1];
}

extern "C" __global__ void gemv_dp4a_q5_k_2w(const uint8_t* __restrict__ W,
                                             const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta,
                                             float* __restrict__ y, int rows, int cols, long long rowBytes)
{
    __shared__ float ws[8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + (warp >> 1);
    const int wInRow = warp & 1;
    if (row >= rows) return;
    const uint8_t* wr = W + (long long)row * rowBytes;
    const int nsb = cols >> 8;
    const int sub = lane >> 2;
    const int posB = (lane & 3) * 8;
    const int sh = (sub & 1) * 4;
    float acc = 0.0f;

    for (int sb = wInRow; sb < nsb; sb += 2)
    {
        const uint8_t* w = wr + (long long)sb * 176;
        float d = h2f(*reinterpret_cast<const __half*>(w));
        float dmin = h2f(*reinterpret_cast<const __half*>(w + 2));
        const uint8_t* scb = w + 4;
        float ds = d * (float)get_scale_min_k4(scb, sub);
        float dm = dmin * (float)get_min_k4(scb, sub);
        uint2 q01 = __ldg(reinterpret_cast<const uint2*>(w + 48 + (sub >> 1) * 32 + posB));
        uint2 h01 = __ldg(reinterpret_cast<const uint2*>(w + 16 + posB));
        unsigned int v0 = ((q01.x >> sh) & 0x0F0F0F0Fu) | (((h01.x >> sub) & 0x01010101u) << 4);
        unsigned int v1 = ((q01.y >> sh) & 0x0F0F0F0Fu) | (((h01.y >> sub) & 0x01010101u) << 4);

        int b = sb * 8 + sub;
        uint2 xq = __ldg(xqSeq + b * 4 + (lane & 3));
        int sumi = __dp4a((int)v0, (int)xq.x, 0);
        sumi = __dp4a((int)v1, (int)xq.y, sumi);
        sumi += __shfl_xor_sync(0xffffffffu, sumi, 1);
        sumi += __shfl_xor_sync(0xffffffffu, sumi, 2);
        if ((lane & 3) == 0)
        {
            float2 xm = __ldg(xmeta + b);
            acc += fmaf(ds * xm.x, (float)sumi, -dm * xm.y);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) ws[warp] = acc;
    __syncthreads();
    if (wInRow == 0 && lane == 0) y[row] = ws[warp] + ws[warp + 1];
}

__device__ __forceinline__ int dp4a_q6_8(unsigned int l, unsigned int h, uint2 xq)
{
    unsigned int t0 = (l & 0x00FFu) | ((l & 0xFF00u) << 8);
    unsigned int lo03 = (t0 & 0x000F000Fu) | ((t0 & 0x00F000F0u) << 4);
    unsigned int hb0 = h & 0xFFu;
    unsigned int ht0 = (hb0 & 0x0Fu) | ((hb0 & 0xF0u) << 12);
    unsigned int hi03 = ((ht0 & 0x00030003u) << 4) | ((ht0 & 0x000C000Cu) << 10);
    unsigned int w0 = lo03 | hi03;
    unsigned int w0s = (w0 & 0x1F1F1F1Fu) | ((~w0 & 0x20202020u) * 7u);

    unsigned int lh = l >> 16;
    unsigned int t1 = (lh & 0x00FFu) | ((lh & 0xFF00u) << 8);
    unsigned int lo47 = (t1 & 0x000F000Fu) | ((t1 & 0x00F000F0u) << 4);
    unsigned int hb1 = (h >> 8) & 0xFFu;
    unsigned int ht1 = (hb1 & 0x0Fu) | ((hb1 & 0xF0u) << 12);
    unsigned int hi47 = ((ht1 & 0x00030003u) << 4) | ((ht1 & 0x000C000Cu) << 10);
    unsigned int w1 = lo47 | hi47;
    unsigned int w1s = (w1 & 0x1F1F1F1Fu) | ((~w1 & 0x20202020u) * 7u);

    int sumi = __dp4a((int)w0s, (int)xq.x, 0);
    sumi = __dp4a((int)w1s, (int)xq.y, sumi);
    return sumi;
}

extern "C" __global__ void gemv_dp4a_q6_k_2p_x2(const uint8_t* __restrict__ Q, const __half* __restrict__ SC,
                                                 const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta,
                                                 float* __restrict__ y, int rows, int cols, long long loRowBytes)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nwarp = (int)(blockDim.x >> 5);
    const int row0 = (blockIdx.x * nwarp + warp) * 2;
    const int row1 = row0 + 1;
    if (row0 >= rows) return;
    const bool hasB = row1 < rows;
    const unsigned int* loA = (const unsigned int*)(Q + (long long)row0 * loRowBytes);
    const unsigned int* loB = loA + (loRowBytes >> 2);
    const unsigned short* hiA = (const unsigned short*)(Q + (long long)rows * loRowBytes
                                                      + (long long)row0 * (loRowBytes >> 1));
    const unsigned short* hiB = (const unsigned short*)(Q + (long long)rows * loRowBytes
                                                      + (long long)row1 * (loRowBytes >> 1));
    const __half* scA = SC + (long long)row0 * (cols >> 4);
    const __half* scB = scA + (cols >> 4);
    const int nJ = cols >> 3;
    float accA = 0.0f, accB = 0.0f;
    for (int j = lane; j < nJ; j += 32)
    {
        uint2 xq = __ldg(xqSeq + j);
        float dx = __ldg(xmeta + (j >> 2)).x;
        float dsA = h2f(__ldg(scA + (j >> 1)));
        int sumA = dp4a_q6_8(__ldg(loA + j), (unsigned int)__ldg(hiA + j), xq);
        accA += dsA * dx * (float)sumA;
        if (hasB)
        {
            float dsB = h2f(__ldg(scB + (j >> 1)));
            int sumB = dp4a_q6_8(__ldg(loB + j), (unsigned int)__ldg(hiB + j), xq);
            accB += dsB * dx * (float)sumB;
        }
    }
    accA = warp_sum(accA);
    if (lane == 0) y[row0] = accA;
    if (hasB)
    {
        accB = warp_sum(accB);
        if (lane == 0) y[row1] = accB;
    }
}

extern "C" __global__ void gemv_dp4a_q6_k_2p_x4(const uint8_t* __restrict__ Q, const __half* __restrict__ SC,
                                                 const uint2* __restrict__ xqSeq, const float2* __restrict__ xmeta,
                                                 float* __restrict__ y, int rows, int cols, long long loRowBytes)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nwarp = (int)(blockDim.x >> 5);
    const int row0 = (blockIdx.x * nwarp + warp) * 4;
    if (row0 >= rows) return;
    const bool hB = row0 + 1 < rows, hC = row0 + 2 < rows, hD = row0 + 3 < rows;
    const uint2* loA = (const uint2*)(Q + (long long)row0 * loRowBytes);
    const uint2* loB = loA + (loRowBytes >> 3);
    const uint2* loC = loB + (loRowBytes >> 3);
    const uint2* loD = loC + (loRowBytes >> 3);
    const unsigned int* hiA = (const unsigned int*)(Q + (long long)rows * loRowBytes + (long long)row0 * (loRowBytes >> 1));
    const unsigned int* hiB = hiA + (loRowBytes >> 3);
    const unsigned int* hiC = hiB + (loRowBytes >> 3);
    const unsigned int* hiD = hiC + (loRowBytes >> 3);
    const __half* scA = SC + (long long)row0 * (cols >> 4);
    const __half* scB = scA + (cols >> 4);
    const __half* scC = scB + (cols >> 4);
    const __half* scD = scC + (cols >> 4);
    const int nJ2 = cols >> 4;
    const uint4* xq4 = reinterpret_cast<const uint4*>(xqSeq);
    float accA = 0.0f, accB = 0.0f, accC = 0.0f, accD = 0.0f;
    for (int j = lane; j < nJ2; j += 32)
    {
        uint4 xq = __ldg(xq4 + j);
        uint2 xq0 = make_uint2(xq.x, xq.y);
        uint2 xq1 = make_uint2(xq.z, xq.w);
        float dx = __ldg(xmeta + (j >> 1)).x;
        {
            uint2 l = __ldg(loA + j);
            unsigned int h = __ldg(hiA + j);
            float ds = h2f(__ldg(scA + j));
            int sumi = dp4a_q6_8(l.x, h & 0xFFFFu, xq0) + dp4a_q6_8(l.y, h >> 16, xq1);
            accA += ds * dx * (float)sumi;
        }
        if (hB)
        {
            uint2 l = __ldg(loB + j);
            unsigned int h = __ldg(hiB + j);
            float ds = h2f(__ldg(scB + j));
            int sumi = dp4a_q6_8(l.x, h & 0xFFFFu, xq0) + dp4a_q6_8(l.y, h >> 16, xq1);
            accB += ds * dx * (float)sumi;
        }
        if (hC)
        {
            uint2 l = __ldg(loC + j);
            unsigned int h = __ldg(hiC + j);
            float ds = h2f(__ldg(scC + j));
            int sumi = dp4a_q6_8(l.x, h & 0xFFFFu, xq0) + dp4a_q6_8(l.y, h >> 16, xq1);
            accC += ds * dx * (float)sumi;
        }
        if (hD)
        {
            uint2 l = __ldg(loD + j);
            unsigned int h = __ldg(hiD + j);
            float ds = h2f(__ldg(scD + j));
            int sumi = dp4a_q6_8(l.x, h & 0xFFFFu, xq0) + dp4a_q6_8(l.y, h >> 16, xq1);
            accD += ds * dx * (float)sumi;
        }
    }
    accA = warp_sum(accA); if (lane == 0) y[row0] = accA;
    if (hB) { accB = warp_sum(accB); if (lane == 0) y[row0 + 1] = accB; }
    if (hC) { accC = warp_sum(accC); if (lane == 0) y[row0 + 2] = accC; }
    if (hD) { accD = warp_sum(accD); if (lane == 0) y[row0 + 3] = accD; }
}
