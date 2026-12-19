// Batched-prefill GEMM support kernels (sm_75).
//
// Prefill processes a chunk of tokens at once; the per-token GEMV path would
// re-stream every weight once per token. Instead each quantized weight tensor
// is dequantized to f16 in a small reusable scratch buffer and multiplied with
// the chunk activations via cuBLAS GemmEx (f16 inputs, f32 accumulate, f32
// output — the T4 tensor-core path). These kernels provide:
//   - f32 -> f16 activation conversion (vectorized, n % 8 == 0)
//   - plane Q4_0 / Q4_1 -> f16 dequant (layouts from repack_q4_0/q4_1)
//   - native Q5_K -> f16 dequant (176 B / 256-elem super-block layout)
// Dequant math mirrors qvalue_at() in fwd.cu (llama.cpp parity-tested).
#include <cuda_fp16.h>

typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;

__constant__ int8_t c_iq4nl[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

__device__ __forceinline__ int clamp_i8(float v)
{
    int iv = __float2int_rn(v);
    if (iv > 127) iv = 127;
    if (iv < -127) iv = -127;
    return iv;
}

__device__ __forceinline__ float h2f(__half h) { return __half2float(h); }

// 6-bit scale / min extraction for the K-quant family (8 sub-blocks of 32).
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

// ---- f32 -> f16, 8 elements per thread (n % 8 == 0) ----
extern "C" __global__ void f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, long long n)
{
    long long i = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i >= n) return;
    float4 a = *reinterpret_cast<const float4*>(src + i);
    float4 b = *reinterpret_cast<const float4*>(src + i + 4);
    __half2* d = reinterpret_cast<__half2*>(dst + i);   // 16 B aligned (i % 8 == 0)
    d[0] = __floats2half2_rn(a.x, a.y);
    d[1] = __floats2half2_rn(a.z, a.w);
    d[2] = __floats2half2_rn(b.x, b.y);
    d[3] = __floats2half2_rn(b.z, b.w);
}

// ---- f32 -> f16 hi/lo split (8 elements per thread, n % 8 == 0):
// hi = f16(x), lo = f16(x - f32(hi)); hi + lo ~= x with error <= 2^-22 |x|.
// Used for attention Q and softmax probs so the tensor-core GEMM pair
// (beta=0 then beta=1 accumulate) reproduces f32-input GEMM numerics.
extern "C" __global__ void f32_to_f16_split(const float* __restrict__ src, __half* __restrict__ hi,
                                            __half* __restrict__ lo, long long n)
{
    long long i = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i >= n) return;
    float4 a = *reinterpret_cast<const float4*>(src + i);
    float4 b = *reinterpret_cast<const float4*>(src + i + 4);
    __half2* dh = reinterpret_cast<__half2*>(hi + i);   // 16 B aligned (i % 8 == 0)
    __half2* dl = reinterpret_cast<__half2*>(lo + i);
    float xs[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
    #pragma unroll
    for (int j = 0; j < 4; j++)
    {
        float x0 = xs[2 * j], x1 = xs[2 * j + 1];
        __half2 h = __floats2half2_rn(x0, x1);
        dh[j] = h;
        dl[j] = __floats2half2_rn(x0 - __half2float(h.x), x1 - __half2float(h.y));
    }
}

// ---- Q4_0 plane -> f16: value = d * (v - 8) ----
// PQ: nibble plane, u32 j holds elements 8j..8j+7 (nibble k = element k).
// SC: one __half per 32-element block.
extern "C" __global__ void deq_plane_q4_0_f16(const uint8_t* __restrict__ Q, const __half* __restrict__ SC,
                                              __half* __restrict__ out, int rows, int cols)
{
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int gpr = cols >> 3;                       // 8-element groups per row
    if (tid >= (long long)rows * gpr) return;
    long long row = tid / gpr;
    int g = (int)(tid - row * gpr);
    unsigned int v = reinterpret_cast<const unsigned int*>(Q)[tid];
    float d = h2f(SC[row * (cols >> 5) + (g >> 2)]);
    unsigned int o[4];
    #pragma unroll
    for (int j = 0; j < 4; j++)
    {
        float w0 = d * (float)((int)((v >> (8 * j)) & 0xF) - 8);
        float w1 = d * (float)((int)((v >> (8 * j + 4)) & 0xF) - 8);
        __half2 h = __floats2half2_rn(w0, w1);
        o[j] = *reinterpret_cast<unsigned int*>(&h);
    }
    reinterpret_cast<uint4*>(out + row * cols + (long long)g * 8)[0]
        = make_uint4(o[0], o[1], o[2], o[3]);
}

// ---- Q4_1 plane -> f16: value = d * v + m ----
// SC: two __half per 32-element block (d, m).
extern "C" __global__ void deq_plane_q4_1_f16(const uint8_t* __restrict__ Q, const __half* __restrict__ SC,
                                              __half* __restrict__ out, int rows, int cols)
{
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int gpr = cols >> 3;
    if (tid >= (long long)rows * gpr) return;
    long long row = tid / gpr;
    int g = (int)(tid - row * gpr);
    unsigned int v = reinterpret_cast<const unsigned int*>(Q)[tid];
    const __half* scw = SC + row * ((cols >> 5) << 1);
    int b = g >> 2;
    float d = h2f(scw[2 * b]);
    float m = h2f(scw[2 * b + 1]);
    unsigned int o[4];
    #pragma unroll
    for (int j = 0; j < 4; j++)
    {
        float w0 = d * (float)((v >> (8 * j)) & 0xF) + m;
        float w1 = d * (float)((v >> (8 * j + 4)) & 0xF) + m;
        __half2 h = __floats2half2_rn(w0, w1);
        o[j] = *reinterpret_cast<unsigned int*>(&h);
    }
    reinterpret_cast<uint4*>(out + row * cols + (long long)g * 8)[0]
        = make_uint4(o[0], o[1], o[2], o[3]);
}

// ---- native Q5_K -> f16: value = (d*sc) * v - (dmin*m) ----
// 176 B per 256-element super-block: 1 warp (32 lanes) per super-block, 8 elements per lane -> uint4 coalesced store.
extern "C" __global__ void deq_q5_k_f16(const uint8_t* __restrict__ W, __half* __restrict__ out,
                                        int rows, int cols, long long rowBytes)
{
    long long warpId = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int nsb = cols >> 8;
    if (warpId >= (long long)rows * nsb) return;
    int lane = threadIdx.x & 31;
    long long row = warpId / nsb;
    int sb = (int)(warpId - row * nsb);
    const uint8_t* w = W + row * rowBytes + (long long)sb * 176;
    int sub = lane >> 2;
    int posB = (lane & 3) * 8;
    int sh = (sub & 1) * 4;
    float d = h2f(__ldg(reinterpret_cast<const __half*>(w)));
    float dmin = h2f(__ldg(reinterpret_cast<const __half*>(w + 2)));
    const uint8_t* scb = w + 4;
    float ds = d * (float)get_scale_min_k4(scb, sub);
    float dm = dmin * (float)get_min_k4(scb, sub);
    uint2 q01 = __ldg(reinterpret_cast<const uint2*>(w + 48 + (sub >> 1) * 32 + posB));
    uint2 h01 = __ldg(reinterpret_cast<const uint2*>(w + 16 + posB));
    unsigned int v0 = ((q01.x >> sh) & 0x0F0F0F0Fu) | (((h01.x >> sub) & 0x01010101u) << 4);
    unsigned int v1 = ((q01.y >> sh) & 0x0F0F0F0Fu) | (((h01.y >> sub) & 0x01010101u) << 4);
    __half2 r[4];
    r[0] = __floats2half2_rn(ds * (float)(v0 & 0xFFu) - dm, ds * (float)((v0 >> 8) & 0xFFu) - dm);
    r[1] = __floats2half2_rn(ds * (float)((v0 >> 16) & 0xFFu) - dm, ds * (float)((v0 >> 24) & 0xFFu) - dm);
    r[2] = __floats2half2_rn(ds * (float)(v1 & 0xFFu) - dm, ds * (float)((v1 >> 8) & 0xFFu) - dm);
    r[3] = __floats2half2_rn(ds * (float)((v1 >> 16) & 0xFFu) - dm, ds * (float)((v1 >> 24) & 0xFFu) - dm);
    *reinterpret_cast<uint4*>(out + row * cols + (long long)sb * 256 + sub * 32 + posB) = *reinterpret_cast<const uint4*>(r);
}

// ---- Per-row maxAbs -> wScale[row] = maxAbs/127, wInvScale[row] = 127/maxAbs ----
// Grid = rows, Block = 256.
__device__ __forceinline__ float block_max_256(float v)
{
    __shared__ float sm[8];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sm[wid] = v;
    __syncthreads();
    if (wid == 0)
    {
        v = (lane < 8) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (lane == 0) sm[0] = v;
    }
    __syncthreads();
    return sm[0];
}

extern "C" __global__ void row_scale_q4_0(const uint8_t* __restrict__ Q, const __half* __restrict__ SC,
                                          float* __restrict__ wScale, float* __restrict__ wInvScale,
                                          int rows, int cols)
{
    int row = blockIdx.x;
    if (row >= rows) return;
    int gpr = cols >> 3;
    const unsigned int* qrow = reinterpret_cast<const unsigned int*>(Q) + (long long)row * gpr;
    const __half* srow = SC + (long long)row * (cols >> 5);
    float mx = 0.0f;
    for (int g = threadIdx.x; g < gpr; g += blockDim.x)
    {
        unsigned int v = qrow[g];
        float d = fabsf(h2f(srow[g >> 2]));
        #pragma unroll
        for (int j = 0; j < 4; j++)
        {
            int q0 = (int)((v >> (8 * j)) & 0xF) - 8;
            int q1 = (int)((v >> (8 * j + 4)) & 0xF) - 8;
            mx = fmaxf(mx, d * (float)max(abs(q0), abs(q1)));
        }
    }
    mx = block_max_256(mx);
    if (threadIdx.x == 0)
    {
        wScale[row] = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
        wInvScale[row] = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    }
}

extern "C" __global__ void row_scale_q4_1(const uint8_t* __restrict__ Q, const __half* __restrict__ SC,
                                          float* __restrict__ wScale, float* __restrict__ wInvScale,
                                          int rows, int cols)
{
    int row = blockIdx.x;
    if (row >= rows) return;
    int gpr = cols >> 3;
    const unsigned int* qrow = reinterpret_cast<const unsigned int*>(Q) + (long long)row * gpr;
    const __half* srow = SC + (long long)row * ((cols >> 5) << 1);
    float mx = 0.0f;
    for (int g = threadIdx.x; g < gpr; g += blockDim.x)
    {
        unsigned int v = qrow[g];
        int b = g >> 2;
        float d = h2f(srow[2 * b]);
        float m = h2f(srow[2 * b + 1]);
        #pragma unroll
        for (int j = 0; j < 4; j++)
        {
            float w0 = fabsf(d * (float)((v >> (8 * j)) & 0xF) + m);
            float w1 = fabsf(d * (float)((v >> (8 * j + 4)) & 0xF) + m);
            mx = fmaxf(mx, fmaxf(w0, w1));
        }
    }
    mx = block_max_256(mx);
    if (threadIdx.x == 0)
    {
        wScale[row] = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
        wInvScale[row] = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    }
}

extern "C" __global__ void row_scale_q5_k(const uint8_t* __restrict__ W,
                                          float* __restrict__ wScale, float* __restrict__ wInvScale,
                                          int rows, int cols, long long rowBytes)
{
    int row = blockIdx.x;
    if (row >= rows) return;
    int nsb = cols >> 8;
    const uint8_t* rbase = W + (long long)row * rowBytes;
    float mx = 0.0f;
    for (int sb = threadIdx.x; sb < nsb; sb += blockDim.x)
    {
        const uint8_t* w = rbase + (long long)sb * 176;
        float d = h2f(*reinterpret_cast<const __half*>(w));
        float dmin = h2f(*reinterpret_cast<const __half*>(w + 2));
        const uint8_t* scales = w + 4;
        const uint8_t* qh = w + 16;
        const uint8_t* qs = w + 48;
        #pragma unroll
        for (int sub = 0; sub < 8; sub++)
        {
            float ds = d * (float)get_scale_min_k4(scales, sub);
            float dm = dmin * (float)get_min_k4(scales, sub);
            const uint8_t* qp = qs + (sub >> 1) * 32;
            int odd = sub & 1;
            for (int p4 = 0; p4 < 8; p4++)
            {
                unsigned int b = *reinterpret_cast<const unsigned int*>(qp + p4 * 4);
                unsigned int qb = *reinterpret_cast<const unsigned int*>(qh + p4 * 4);
                #pragma unroll
                for (int idx = 0; idx < 4; idx++)
                {
                    unsigned int byte = (b >> (8 * idx)) & 0xFFu;
                    int nib = odd ? (int)(byte >> 4) : (int)(byte & 0xF);
                    int bit = (qb >> (8 * idx + sub)) & 1u;
                    float val = fabsf(ds * (float)(nib | (bit << 4)) - dm);
                    mx = fmaxf(mx, val);
                }
            }
        }
    }
    mx = block_max_256(mx);
    if (threadIdx.x == 0)
    {
        wScale[row] = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
        wInvScale[row] = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    }
}

// ---- Q4_0 / Q4_1 / Q5_K -> int8_t (half the memory writes of f16!) ----
extern "C" __global__ void deq_plane_q4_0_i8(const uint8_t* __restrict__ Q, const __half* __restrict__ SC,
                                              const float* __restrict__ wInvScale,
                                              int8_t* __restrict__ out, int rows, int cols)
{
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int gpr = cols >> 3;
    if (tid >= (long long)rows * gpr) return;
    long long row = tid / gpr;
    int g = (int)(tid - row * gpr);
    unsigned int v = reinterpret_cast<const unsigned int*>(Q)[tid];
    float d = h2f(SC[row * (cols >> 5) + (g >> 2)]) * wInvScale[row];
    unsigned int p0 = 0, p1 = 0;
    #pragma unroll
    for (int j = 0; j < 2; j++)
    {
        int i0 = clamp_i8(d * (float)((int)((v >> (8 * j)) & 0xF) - 8)) & 0xFF;
        int i1 = clamp_i8(d * (float)((int)((v >> (8 * j + 4)) & 0xF) - 8)) & 0xFF;
        p0 |= ((unsigned int)i0 << (16 * j)) | ((unsigned int)i1 << (16 * j + 8));
    }
    #pragma unroll
    for (int j = 2; j < 4; j++)
    {
        int i0 = clamp_i8(d * (float)((int)((v >> (8 * j)) & 0xF) - 8)) & 0xFF;
        int i1 = clamp_i8(d * (float)((int)((v >> (8 * j + 4)) & 0xF) - 8)) & 0xFF;
        p1 |= ((unsigned int)i0 << (16 * (j - 2))) | ((unsigned int)i1 << (16 * (j - 2) + 8));
    }
    *reinterpret_cast<uint2*>(out + row * cols + (long long)g * 8) = make_uint2(p0, p1);
}

extern "C" __global__ void deq_plane_q4_1_i8(const uint8_t* __restrict__ Q, const __half* __restrict__ SC,
                                              const float* __restrict__ wInvScale,
                                              int8_t* __restrict__ out, int rows, int cols)
{
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int gpr = cols >> 3;
    if (tid >= (long long)rows * gpr) return;
    long long row = tid / gpr;
    int g = (int)(tid - row * gpr);
    unsigned int v = reinterpret_cast<const unsigned int*>(Q)[tid];
    const __half* scw = SC + row * ((cols >> 5) << 1);
    int b = g >> 2;
    float invS = wInvScale[row];
    float d = h2f(scw[2 * b]) * invS;
    float m = h2f(scw[2 * b + 1]) * invS;
    unsigned int p0 = 0, p1 = 0;
    #pragma unroll
    for (int j = 0; j < 2; j++)
    {
        int i0 = clamp_i8(d * (float)((v >> (8 * j)) & 0xF) + m) & 0xFF;
        int i1 = clamp_i8(d * (float)((v >> (8 * j + 4)) & 0xF) + m) & 0xFF;
        p0 |= ((unsigned int)i0 << (16 * j)) | ((unsigned int)i1 << (16 * j + 8));
    }
    #pragma unroll
    for (int j = 2; j < 4; j++)
    {
        int i0 = clamp_i8(d * (float)((v >> (8 * j)) & 0xF) + m) & 0xFF;
        int i1 = clamp_i8(d * (float)((v >> (8 * j + 4)) & 0xF) + m) & 0xFF;
        p1 |= ((unsigned int)i0 << (16 * (j - 2))) | ((unsigned int)i1 << (16 * (j - 2) + 8));
    }
    *reinterpret_cast<uint2*>(out + row * cols + (long long)g * 8) = make_uint2(p0, p1);
}

extern "C" __global__ void deq_q5_k_i8(const uint8_t* __restrict__ W, const float* __restrict__ wInvScale,
                                        int8_t* __restrict__ out, int rows, int cols, long long rowBytes)
{
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int nsb = cols >> 8;
    if (tid >= (long long)rows * nsb) return;
    long long row = tid / nsb;
    int sb = (int)(tid - row * nsb);
    float invS = wInvScale[row];
    const uint8_t* w = W + row * rowBytes + (long long)sb * 176;
    float d = h2f(*reinterpret_cast<const __half*>(w)) * invS;
    float dmin = h2f(*reinterpret_cast<const __half*>(w + 2)) * invS;
    const uint8_t* scales = w + 4;
    const uint8_t* qh = w + 16;
    const uint8_t* qs = w + 48;
    float dsc[8], dmn[8];
    #pragma unroll
    for (int s = 0; s < 8; s++)
    {
        dsc[s] = d * (float)get_scale_min_k4(scales, s);
        dmn[s] = dmin * (float)get_min_k4(scales, s);
    }
    int8_t* o = out + row * cols + (long long)sb * 256;
    #pragma unroll
    for (int sub = 0; sub < 8; sub++)
    {
        int pair = sub >> 1;
        const uint8_t* qp = qs + pair * 32;
        float ds = dsc[sub], dm = dmn[sub];
        int odd = sub & 1;
        int8_t* op = o + sub * 32;
        #pragma unroll
        for (int p4 = 0; p4 < 8; p4++)
        {
            unsigned int b = *reinterpret_cast<const unsigned int*>(qp + p4 * 4);
            unsigned int qb = *reinterpret_cast<const unsigned int*>(qh + p4 * 4);
            unsigned int pk = 0;
            #pragma unroll
            for (int idx = 0; idx < 4; idx++)
            {
                unsigned int byte = (b >> (8 * idx)) & 0xFFu;
                int nib = odd ? (int)(byte >> 4) : (int)(byte & 0xF);
                int bit = (qb >> (8 * idx + sub)) & 1u;
                int qv = clamp_i8(ds * (float)(nib | (bit << 4)) - dm) & 0xFF;
                pk |= ((unsigned int)qv << (8 * idx));
            }
            *reinterpret_cast<unsigned int*>(op + p4 * 4) = pk;
        }
    }
}

// ---- Per-row quantize f16[m, cols] -> int8[m, cols] + xScale[m] (cols % 8 == 0) ----
// Grid = m, Block = 256.
extern "C" __global__ void f16_to_i8_row(const __half* __restrict__ src, int8_t* __restrict__ dst,
                                         float* __restrict__ xScale, int m, int cols)
{
    int row = blockIdx.x;
    if (row >= m) return;
    const __half2* sr = reinterpret_cast<const __half2*>(src + (long long)row * cols);
    int n2 = cols >> 1;
    float mx = 0.0f;
    for (int i = threadIdx.x; i < n2; i += blockDim.x)
    {
        float2 v = __half22float2(sr[i]);
        mx = fmaxf(mx, fmaxf(fabsf(v.x), fabsf(v.y)));
    }
    mx = block_max_256(mx);
    float invS = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    if (threadIdx.x == 0) xScale[row] = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;

    int n8 = cols >> 3;
    const uint4* s4 = reinterpret_cast<const uint4*>(src + (long long)row * cols);
    uint2* d2 = reinterpret_cast<uint2*>(dst + (long long)row * cols);
    for (int i = threadIdx.x; i < n8; i += blockDim.x)
    {
        uint4 u = s4[i];
        const __half2* h = reinterpret_cast<const __half2*>(&u);
        unsigned int p0 = 0, p1 = 0;
        #pragma unroll
        for (int j = 0; j < 2; j++)
        {
            float2 v = __half22float2(h[j]);
            p0 |= ((unsigned int)(clamp_i8(v.x * invS) & 0xFF) << (16 * j))
                | ((unsigned int)(clamp_i8(v.y * invS) & 0xFF) << (16 * j + 8));
        }
        #pragma unroll
        for (int j = 2; j < 4; j++)
        {
            float2 v = __half22float2(h[j]);
            p1 |= ((unsigned int)(clamp_i8(v.x * invS) & 0xFF) << (16 * (j - 2)))
                | ((unsigned int)(clamp_i8(v.y * invS) & 0xFF) << (16 * (j - 2) + 8));
        }
        d2[i] = make_uint2(p0, p1);
    }
}

// ---- Q6_K 2-plane (mode 5) -> f16: 1 thread per 8-element group ----
extern "C" __global__ void deq_plane_q6_k_2p_f16(const uint8_t* __restrict__ Q, const __half* __restrict__ SC,
                                                 __half* __restrict__ out, int rows, int cols)
{
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int gpr = cols >> 3;
    if (tid >= (long long)rows * gpr) return;
    long long row = tid / gpr;
    int g = (int)(tid - row * gpr);
    unsigned int lw = reinterpret_cast<const unsigned int*>(Q)[tid];
    unsigned int hw = (unsigned int)reinterpret_cast<const unsigned short*>(Q + (long long)rows * (cols >> 1))[tid];
    float ds = h2f(SC[row * (cols >> 4) + (g >> 1)]);
    unsigned int o[4];
    #pragma unroll
    for (int j = 0; j < 4; j++)
    {
        int q0 = (int)(((lw >> (8 * j)) & 0xFu) | (((hw >> (4 * j)) & 3u) << 4)) - 32;
        int q1 = (int)(((lw >> (8 * j + 4)) & 0xFu) | (((hw >> (4 * j + 2)) & 3u) << 4)) - 32;
        __half2 h = __floats2half2_rn(ds * (float)q0, ds * (float)q1);
        o[j] = *reinterpret_cast<unsigned int*>(&h);
    }
    reinterpret_cast<uint4*>(out + row * cols + (long long)g * 8)[0] = make_uint4(o[0], o[1], o[2], o[3]);
}

// ---- native Q8_0 -> f16: 4 threads per 32-element block (8 elements/thread -> uint4 store) ----
extern "C" __global__ void deq_q8_0_f16(const uint8_t* __restrict__ W, __half* __restrict__ out,
                                        int rows, int cols, long long rowBytes)
{
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int gpr = cols >> 3;
    if (tid >= (long long)rows * gpr) return;
    long long row = tid / gpr;
    int g = (int)(tid - row * gpr);
    int b = g >> 2;
    int part = g & 3;
    const uint8_t* blk = W + row * rowBytes + (long long)b * 34;
    float d = h2f(__ldg(reinterpret_cast<const __half*>(blk)));
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(blk + 2 + part * 8);
    __half2 r[4];
    #pragma unroll
    for (int j = 0; j < 4; j++)
    {
        uint16_t u = __ldg(p16 + j);
        int8_t q0 = (int8_t)(u & 0xFF);
        int8_t q1 = (int8_t)(u >> 8);
        r[j] = __floats2half2_rn(d * (float)q0, d * (float)q1);
    }
    *reinterpret_cast<uint4*>(out + row * cols + (long long)g * 8) = *reinterpret_cast<const uint4*>(r);
}

// ---- native Q4_K -> f16: 1 thread per 256-element super-block (144 B) ----
extern "C" __global__ void deq_q4_k_f16(const uint8_t* __restrict__ W, __half* __restrict__ out,
                                        int rows, int cols, long long rowBytes)
{
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int nsb = cols >> 8;
    if (tid >= (long long)rows * nsb) return;
    long long row = tid / nsb;
    int sb = (int)(tid - row * nsb);
    const uint8_t* w = W + row * rowBytes + (long long)sb * 144;
    float d = h2f(*reinterpret_cast<const __half*>(w));
    float dmin = h2f(*reinterpret_cast<const __half*>(w + 2));
    const uint8_t* scales = w + 4;
    const uint8_t* qs = w + 16;
    __half2* o = reinterpret_cast<__half2*>(out + row * cols + (long long)sb * 256);
    #pragma unroll
    for (int pair = 0; pair < 4; pair++)
    {
        float d0 = d * (float)get_scale_min_k4(scales, pair * 2);
        float m0 = dmin * (float)get_min_k4(scales, pair * 2);
        float d1 = d * (float)get_scale_min_k4(scales, pair * 2 + 1);
        float m1 = dmin * (float)get_min_k4(scales, pair * 2 + 1);
        const uint8_t* qp = qs + pair * 32;
        __half2* o0 = o + pair * 32;
        __half2* o1 = o0 + 16;
        #pragma unroll
        for (int j = 0; j < 16; j++)
        {
            uint8_t p0 = qp[2 * j], p1 = qp[2 * j + 1];
            o0[j] = __floats2half2_rn(d0 * (float)(p0 & 0xF) - m0, d0 * (float)(p1 & 0xF) - m0);
            o1[j] = __floats2half2_rn(d1 * (float)(p0 >> 4) - m1, d1 * (float)(p1 >> 4) - m1);
        }
    }
}

// ---- native IQ4_XS -> f16: 1 thread per 256-element super-block (136 B) ----
extern "C" __global__ void deq_iq4_xs_f16(const uint8_t* __restrict__ W, __half* __restrict__ out,
                                          int rows, int cols, long long rowBytes)
{
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int nsb = cols >> 8;
    if (tid >= (long long)rows * nsb) return;
    long long row = tid / nsb;
    int sb = (int)(tid - row * nsb);
    const uint8_t* w = W + row * rowBytes + (long long)sb * 136;
    float d = h2f(*reinterpret_cast<const __half*>(w));
    uint16_t scales_h = *reinterpret_cast<const uint16_t*>(w + 2);
    __half2* o = reinterpret_cast<__half2*>(out + row * cols + (long long)sb * 256);
    #pragma unroll
    for (int ib = 0; ib < 8; ib++)
    {
        int ls = ((w[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0x0F) | (((scales_h >> (2 * ib)) & 3) << 4);
        float dl = d * (float)(ls - 32);
        const uint8_t* qp = w + 8 + ib * 16;
        __half2* o0 = o + ib * 16;
        __half2* o1 = o0 + 8;
        #pragma unroll
        for (int j = 0; j < 8; j++)
        {
            uint8_t p0 = qp[2 * j], p1 = qp[2 * j + 1];
            o0[j] = __floats2half2_rn(dl * (float)c_iq4nl[p0 & 0xF], dl * (float)c_iq4nl[p1 & 0xF]);
            o1[j] = __floats2half2_rn(dl * (float)c_iq4nl[p0 >> 4], dl * (float)c_iq4nl[p1 >> 4]);
        }
    }
}

// ---- BF16 -> f16: 1 thread per 8 elements (cols % 8 == 0) ----
extern "C" __global__ void deq_bf16_f16(const uint16_t* __restrict__ W, __half* __restrict__ out,
                                        int rows, int cols, long long rowBytes)
{
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int gpr = cols >> 3;
    if (tid >= (long long)rows * gpr) return;
    long long row = tid / gpr;
    int g = (int)(tid - row * gpr);
    const uint16_t* src = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(W) + row * rowBytes) + (long long)g * 8;
    uint4 u = *reinterpret_cast<const uint4*>(src);
    const uint16_t* p = reinterpret_cast<const uint16_t*>(&u);
    __half2* d = reinterpret_cast<__half2*>(out + row * cols + (long long)g * 8);
    #pragma unroll
    for (int j = 0; j < 4; j++)
    {
        float f0 = __int_as_float(((int)p[2 * j]) << 16);
        float f1 = __int_as_float(((int)p[2 * j + 1]) << 16);
        d[j] = __floats2half2_rn(f0, f1);
    }
}