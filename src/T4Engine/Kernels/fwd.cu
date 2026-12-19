// Forward-pass kernels for Qwen3.5-4B (GDN hybrid) on sm_75.
// All math mirrors TensorSharp's Qwen35 reference (f32 accumulate):
//   docs/qwen35_ref_spec.md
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

// NVRTC has no math.h INFINITY here; +inf via bit pattern.
#define INF_F (__int_as_float(0x7f800000))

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

// Exact mirror of gemv.cu qvalue_at (llama.cpp-parity-tested).
__device__ float qvalue_at(const uint8_t* row, int type, int col)
{
    if (type == QT_F32)
        return ((const float*)row)[col];
    if (type == QT_F16)
        return h2f(((const __half*)row)[col]);

    if (type == QT_Q4_0)
    {
        const uint8_t* block = row + (col / 32) * 18;
        float d = h2f(*reinterpret_cast<const __half*>(block));
        int lane = col & 31;
        uint8_t packed = block[2 + (lane & 15)];
        int v = lane < 16 ? (packed & 0x0F) : (packed >> 4);
        return d * (float)(v - 8);
    }

    if (type == QT_Q4_1)
    {
        const uint8_t* block = row + (col / 32) * 20;
        float d = h2f(*reinterpret_cast<const __half*>(block));
        float m = h2f(*reinterpret_cast<const __half*>(block + 2));
        int lane = col & 31;
        uint8_t packed = block[4 + (lane & 15)];
        int v = lane < 16 ? (packed & 0x0F) : (packed >> 4);
        return d * (float)v + m;
    }

    if (type == QT_Q5_0)
    {
        const uint8_t* block = row + (col / 32) * 22;
        float d = h2f(*reinterpret_cast<const __half*>(block));
        unsigned int qh = rd32(block + 2);
        int lane = col & 31;
        uint8_t packed = block[6 + (lane & 15)];
        int qhbit = (qh >> lane) & 1;
        int v = (lane < 16 ? (packed & 0x0F) : (packed >> 4)) | (qhbit << 4);
        return d * (float)(v - 16);
    }

    if (type == QT_Q5_1)
    {
        const uint8_t* block = row + (col / 32) * 24;
        float d = h2f(*reinterpret_cast<const __half*>(block));
        float m = h2f(*reinterpret_cast<const __half*>(block + 2));
        unsigned int qh = rd32(block + 4);
        int lane = col & 31;
        uint8_t packed = block[8 + (lane & 15)];
        int qhbit = (qh >> lane) & 1;
        int v = (lane < 16 ? (packed & 0x0F) : (packed >> 4)) | (qhbit << 4);
        return d * (float)v + m;
    }

    if (type == QT_Q8_0)
    {
        const uint8_t* block = row + (col / 32) * 34;
        float d = h2f(*reinterpret_cast<const __half*>(block));
        const int8_t* qs = reinterpret_cast<const int8_t*>(block + 2);
        return d * (float)qs[col & 31];
    }

    if (type == QT_Q4_K)
    {
        const uint8_t* block = row + (col / 256) * 144;
        int t = col & 255;
        float d = h2f(*reinterpret_cast<const __half*>(block));
        float dmin = h2f(*reinterpret_cast<const __half*>(block + 2));
        const uint8_t* scales = block + 4;
        const uint8_t* qs = block + 16;
        int pair = t / 64;
        int pos = t & 63;
        int is_odd = pos / 32;
        int j = pos & 31;
        int sub = pair * 2 + is_odd;
        int sc = get_scale_min_k4(scales, sub);
        int m = get_min_k4(scales, sub);
        uint8_t packed = qs[pair * 32 + j];
        int v = is_odd ? (packed >> 4) : (packed & 0x0F);
        return d * (float)sc * (float)v - dmin * (float)m;
    }

    if (type == QT_Q5_K)
    {
        const uint8_t* block = row + (col / 256) * 176;
        int t = col & 255;
        float d = h2f(*reinterpret_cast<const __half*>(block));
        float dmin = h2f(*reinterpret_cast<const __half*>(block + 2));
        const uint8_t* scales = block + 4;
        const uint8_t* qh = block + 16;
        const uint8_t* qs = block + 48;
        int sub = t / 32;
        int pos = t & 31;
        int pair = sub / 2;
        int sc = get_scale_min_k4(scales, sub);
        int m = get_min_k4(scales, sub);
        uint8_t packed = qs[pair * 32 + pos];
        int bit = (qh[pos] >> sub) & 1;
        int v = ((sub & 1) ? (packed >> 4) : (packed & 0x0F)) | (bit << 4);
        return d * (float)sc * (float)v - dmin * (float)m;
    }

    if (type == QT_Q6_K)
    {
        const uint8_t* block = row + (col / 256) * 210;
        int t = col & 255;
        const uint8_t* ql = block;
        const uint8_t* qh = block + 128;
        const int8_t* scales = reinterpret_cast<const int8_t*>(block + 192);
        float d = h2f(*reinterpret_cast<const __half*>(block + 208));
        int half_idx = t / 128;
        int pos = t & 127;
        const uint8_t* ql_half = ql + half_idx * 64;
        const uint8_t* qh_half = qh + half_idx * 32;
        const int8_t* sc_half = scales + half_idx * 8;
        int group = pos / 32;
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
        int isc = l / 16;
        return d * (float)sc_half[isc + group * 2] * (float)q;
    }

    return 0.0f;
}

// ---- scalar helpers (exact mirrors of TensorComputePrimitives) ----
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

// Block-wide sum reduce. NW = number of warps in the block. `red` needs NW floats.
template<int NW>
__device__ __forceinline__ float blockReduceSum(float v, float* red)
{
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) red[wid] = v;
    __syncthreads();
    if (wid == 0)
    {
        v = (lane < NW) ? red[lane] : 0.0f;
        #pragma unroll
        for (int o = NW >> 1; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (lane == 0) red[0] = v;
    }
    __syncthreads();
    return red[0];
}

template<int NW>
__device__ __forceinline__ float blockReduceMax(float v, float* red)
{
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) red[wid] = v;
    __syncthreads();
    if (wid == 0)
    {
        v = (lane < NW) ? red[lane] : 0.0f;
        #pragma unroll
        for (int o = NW >> 1; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (lane == 0) red[0] = v;
    }
    __syncthreads();
    return red[0];
}

__device__ __forceinline__ int clamp_i8_fwd(float v)
{
    int iv = __float2int_rn(v);
    if (iv > 127) iv = 127;
    if (iv < -127) iv = -127;
    return iv;
}

// Two-value variant: halves the __syncthreads count (4 -> 2 per pair) while
// keeping each value's reduction tree identical to two blockReduceSum calls
// (the values travel through disjoint smem slots, so their shuffle orders are
// independent and bit-identical). red needs 2*NW floats.
template<int NW>
__device__ __forceinline__ void blockReduceSum2(float v1, float v2, float* red, float* o1, float* o2)
{
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
    {
        v1 += __shfl_down_sync(0xffffffffu, v1, o);
        v2 += __shfl_down_sync(0xffffffffu, v2, o);
    }
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) { red[wid] = v1; red[NW + wid] = v2; }
    __syncthreads();
    if (wid == 0)
    {
        v1 = (lane < NW) ? red[lane] : 0.0f;
        v2 = (lane < NW) ? red[NW + lane] : 0.0f;
        #pragma unroll
        for (int o = NW >> 1; o > 0; o >>= 1)
        {
            v1 += __shfl_down_sync(0xffffffffu, v1, o);
            v2 += __shfl_down_sync(0xffffffffu, v2, o);
        }
        if (lane == 0) { red[0] = v1; red[NW] = v2; }
    }
    __syncthreads();
    *o1 = red[0]; *o2 = red[NW];
}

// ---- RMSNorm: out[row,:] = x[row,:] * rsqrt(mean(x^2)+eps) * w  (rows independent) ----
// Optional out16 (f16, RN) written from the same f32 result — bit-identical to a
// separate f32->f16 pass, so the batched-prefill path fuses the GEMM-input cast here.
extern "C" __global__ void rmsnorm(const float* __restrict__ x, const float* __restrict__ w,
                                   float* __restrict__ out, __half* __restrict__ out16,
                                   int rows, int n, float eps)
{
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = x + (long)row * n;
    float* orow = out + (long)row * n;
    __half* o16 = out16 ? out16 + (long)row * n : nullptr;
    __shared__ float red[8];
    float acc = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { float v = xr[i]; acc += v * v; }
    acc = blockReduceSum<8>(acc, red);
    float inv = 1.0f / sqrtf(acc / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x)
    {
        float v = xr[i] * inv * w[i];
        orow[i] = v;
        if (o16) o16[i] = __float2half_rn(v);
    }
}

// ---- fused residual add + RMSNorm: s = x + y; x = s; out = rmsnorm(s) * w ----
// One block per row (decode rows = 1); the summed row is cached in shared memory
// so the normalize pass never re-reads x from global. Replaces the add_inplace +
// rmsnorm pair at every residual site. float4-vectorized passes over a
// 1024-thread block: this tiny latency-bound op was 16.6 us with 256 scalar
// threads; the wide block maximizes memory-level parallelism (n must be %4).
// `out` (f32) may be null (skip); `out16` (f16, RN) may be null (skip). The
// batched-prefill post-norm writes only out16 (the f32 row is never re-read),
// bit-identical to the prior add_rmsnorm + f32_to_f16 pair.
extern "C" __global__ void add_rmsnorm(float* __restrict__ x, const float* __restrict__ y,
                                       const float* __restrict__ w, float* __restrict__ out,
                                       __half* __restrict__ out16,
                                       int rows, int n, float eps)
{
    int row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float red[32];
    extern __shared__ float sx[];
    float* xr = x + (long)row * n;
    const float* yr = y + (long)row * n;
    float* orow = out ? out + (long)row * n : nullptr;
    __half* o16 = out16 ? out16 + (long)row * n : nullptr;
    float acc = 0.0f;
    const int n4 = n >> 2;
    float4* x4 = (float4*)xr;
    const float4* y4 = (const float4*)yr;
    float4* s4 = (float4*)sx;
    for (int i = threadIdx.x; i < n4; i += blockDim.x)
    {
        float4 a = x4[i], b = y4[i];
        float4 s; s.x = a.x + b.x; s.y = a.y + b.y; s.z = a.z + b.z; s.w = a.w + b.w;
        s4[i] = s;
        x4[i] = s;
        acc += s.x * s.x + s.y * s.y + s.z * s.z + s.w * s.w;
    }
    float inv = 1.0f / sqrtf(blockReduceSum<32>(acc, red) / (float)n + eps);
    const float4* w4 = (const float4*)w;
    float4* o4 = (float4*)orow;
    __half2* d2 = (__half2*)o16;   // row*n*2 B offset, n%4==0 -> 4 B aligned
    for (int i = threadIdx.x; i < n4; i += blockDim.x)
    {
        float4 s = s4[i], wv = w4[i];
        float4 o; o.x = s.x * inv * wv.x; o.y = s.y * inv * wv.y;
        o.z = s.z * inv * wv.z; o.w = s.w * inv * wv.w;
        if (o4) o4[i] = o;
        if (d2) { d2[2 * i] = __floats2half2_rn(o.x, o.y); d2[2 * i + 1] = __floats2half2_rn(o.z, o.w); }
    }
}

extern "C" __global__ void rmsnorm_q8(const float* __restrict__ x, const float* __restrict__ w,
                                      float* __restrict__ out,
                                      uint2* __restrict__ xqEo, uint2* __restrict__ xqSeq,
                                      float2* __restrict__ xmeta, int n, float eps)
{
    __shared__ float red[8];
    __shared__ int qsh[8][32];
    extern __shared__ float sx[];
    float acc = 0.0f;
    const int n4 = n >> 2;
    const float4* x4 = (const float4*)x;
    float4* s4 = (float4*)sx;
    for (int i = threadIdx.x; i < n4; i += blockDim.x)
    {
        float4 v = x4[i];
        s4[i] = v;
        acc += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    float inv = 1.0f / sqrtf(blockReduceSum<8>(acc, red) / (float)n + eps);
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nB = n >> 5;
    for (int b = wid; b < nB; b += 8)
    {
        int idx = b * 32 + lane;
        float v = sx[idx] * inv * w[idx];
        if (out) out[idx] = v;
        float mx = fabsf(v);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        float dx = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
        float invq = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
        int q = __float2int_rn(v * invq);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        int qs = q;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) qs += __shfl_xor_sync(0xffffffffu, qs, o);
        if (lane == 0) xmeta[b] = make_float2(dx, dx * (float)qs);
        qsh[wid][lane] = q;
        __syncwarp();
        if (lane < 4)
        {
            int o = lane * 8;
            if (xqEo)
            {
                unsigned int eo0 = (unsigned int)(qsh[wid][o + 0] & 0xFF)
                                 | ((unsigned int)(qsh[wid][o + 2] & 0xFF) << 8)
                                 | ((unsigned int)(qsh[wid][o + 4] & 0xFF) << 16)
                                 | ((unsigned int)(qsh[wid][o + 6] & 0xFF) << 24);
                unsigned int eo1 = (unsigned int)(qsh[wid][o + 1] & 0xFF)
                                 | ((unsigned int)(qsh[wid][o + 3] & 0xFF) << 8)
                                 | ((unsigned int)(qsh[wid][o + 5] & 0xFF) << 16)
                                 | ((unsigned int)(qsh[wid][o + 7] & 0xFF) << 24);
                xqEo[b * 4 + lane] = make_uint2(eo0, eo1);
            }
            if (xqSeq)
            {
                unsigned int sq0 = (unsigned int)(qsh[wid][o + 0] & 0xFF)
                                 | ((unsigned int)(qsh[wid][o + 1] & 0xFF) << 8)
                                 | ((unsigned int)(qsh[wid][o + 2] & 0xFF) << 16)
                                 | ((unsigned int)(qsh[wid][o + 3] & 0xFF) << 24);
                unsigned int sq1 = (unsigned int)(qsh[wid][o + 4] & 0xFF)
                                 | ((unsigned int)(qsh[wid][o + 5] & 0xFF) << 8)
                                 | ((unsigned int)(qsh[wid][o + 6] & 0xFF) << 16)
                                 | ((unsigned int)(qsh[wid][o + 7] & 0xFF) << 24);
                xqSeq[b * 4 + lane] = make_uint2(sq0, sq1);
            }
        }
    }
}

extern "C" __global__ void add_rmsnorm_q8(float* __restrict__ x, const float* __restrict__ y,
                                          const float* __restrict__ w, float* __restrict__ out,
                                          uint2* __restrict__ xqEo, uint2* __restrict__ xqSeq,
                                          float2* __restrict__ xmeta, int n, float eps)
{
    __shared__ float red[32];
    __shared__ int qsh[32][32];
    extern __shared__ float sx[];
    float acc = 0.0f;
    const int n4 = n >> 2;
    float4* x4 = (float4*)x;
    const float4* y4 = (const float4*)y;
    float4* s4 = (float4*)sx;
    for (int i = threadIdx.x; i < n4; i += blockDim.x)
    {
        float4 a = x4[i], b = y4[i];
        float4 s; s.x = a.x + b.x; s.y = a.y + b.y; s.z = a.z + b.z; s.w = a.w + b.w;
        s4[i] = s;
        x4[i] = s;
        acc += s.x * s.x + s.y * s.y + s.z * s.z + s.w * s.w;
    }
    float inv = 1.0f / sqrtf(blockReduceSum<32>(acc, red) / (float)n + eps);
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nB = n >> 5;
    for (int b = wid; b < nB; b += 32)
    {
        int idx = b * 32 + lane;
        float v = sx[idx] * inv * w[idx];
        if (out) out[idx] = v;
        float mx = fabsf(v);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        float dx = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
        float invq = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
        int q = __float2int_rn(v * invq);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        int qs = q;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) qs += __shfl_xor_sync(0xffffffffu, qs, o);
        if (lane == 0) xmeta[b] = make_float2(dx, dx * (float)qs);
        qsh[wid][lane] = q;
        __syncwarp();
        if (lane < 4)
        {
            int o = lane * 8;
            if (xqEo)
            {
                unsigned int eo0 = (unsigned int)(qsh[wid][o + 0] & 0xFF)
                                 | ((unsigned int)(qsh[wid][o + 2] & 0xFF) << 8)
                                 | ((unsigned int)(qsh[wid][o + 4] & 0xFF) << 16)
                                 | ((unsigned int)(qsh[wid][o + 6] & 0xFF) << 24);
                unsigned int eo1 = (unsigned int)(qsh[wid][o + 1] & 0xFF)
                                 | ((unsigned int)(qsh[wid][o + 3] & 0xFF) << 8)
                                 | ((unsigned int)(qsh[wid][o + 5] & 0xFF) << 16)
                                 | ((unsigned int)(qsh[wid][o + 7] & 0xFF) << 24);
                xqEo[b * 4 + lane] = make_uint2(eo0, eo1);
            }
            if (xqSeq)
            {
                unsigned int sq0 = (unsigned int)(qsh[wid][o + 0] & 0xFF)
                                 | ((unsigned int)(qsh[wid][o + 1] & 0xFF) << 8)
                                 | ((unsigned int)(qsh[wid][o + 2] & 0xFF) << 16)
                                 | ((unsigned int)(qsh[wid][o + 3] & 0xFF) << 24);
                unsigned int sq1 = (unsigned int)(qsh[wid][o + 4] & 0xFF)
                                 | ((unsigned int)(qsh[wid][o + 5] & 0xFF) << 8)
                                 | ((unsigned int)(qsh[wid][o + 6] & 0xFF) << 16)
                                 | ((unsigned int)(qsh[wid][o + 7] & 0xFF) << 24);
                xqSeq[b * 4 + lane] = make_uint2(sq0, sq1);
            }
        }
    }
}

// ---- embedding lookup: out[t,:] = dequant(emb[ids[t],:]) (Q6_K) ----
extern "C" __global__ void embed(const int* __restrict__ ids, const uint8_t* __restrict__ emb,
                                 long long rowBytes, float* __restrict__ out, int cols, int rows, int vocabOffset)
{
    int t = blockIdx.x;
    int id = ids[t] - vocabOffset;
    float* orow = out + (long)t * cols;
    if (id < 0 || id >= rows)
    {
        for (int c = threadIdx.x; c < cols; c += blockDim.x) orow[c] = 0.0f;
        return;
    }
    const uint8_t* w = emb + (long long)id * rowBytes;
    for (int c = threadIdx.x; c < cols; c += blockDim.x)
        orow[c] = qvalue_at(w, QT_Q6_K, c);
}

// ---- embedding lookup from int8 plane: out[t,:] = ds[c>>4] * q[ids[t],c] ----
extern "C" __global__ void embed_plane(const int* __restrict__ ids, const uint8_t* __restrict__ q,
                                       const __half* __restrict__ sc, float* __restrict__ out, int cols, int rows, int vocabOffset)
{
    int t = blockIdx.x;
    int id = ids[t] - vocabOffset;
    float* orow = out + (long)t * cols;
    if (id < 0 || id >= rows)
    {
        for (int c = threadIdx.x; c < cols; c += blockDim.x) orow[c] = 0.0f;
        return;
    }
    const uint8_t* w = q + (long long)id * cols;
    const __half* s = sc + (long long)id * (cols >> 4);
    for (int c = threadIdx.x; c < cols; c += blockDim.x)
        orow[c] = h2f(s[c >> 4]) * (float)(int8_t)w[c];
}

// ---- embedding lookup from two-plane Q6_K: out[t,:] = ds[c>>4] * ((lo|hi<<4)-32) ----
// PQ = [low 4-bit plane (rows*cols/2 B)][high 2-bit plane (rows*cols/4 B)]; bit-identical
// to embed_plane on the int8 plane (same 6-bit codes, same premultiplied half scales).
extern "C" __global__ void embed_plane_2p(const int* __restrict__ ids, const uint8_t* __restrict__ q,
                                          const __half* __restrict__ sc, float* __restrict__ out, int cols, int rows, int vocabOffset)
{
    int t = blockIdx.x;
    int id = ids[t] - vocabOffset;
    float* orow = out + (long)t * cols;
    if (id < 0 || id >= rows)
    {
        for (int c = threadIdx.x; c < cols; c += blockDim.x) orow[c] = 0.0f;
        return;
    }
    long long loRow = cols >> 1;
    const unsigned int* lo = (const unsigned int*)(q + (long long)id * loRow);
    const unsigned short* hi = (const unsigned short*)(q + (long long)rows * loRow
                                                     + (long long)id * (loRow >> 1));
    const __half* s = sc + (long long)id * (cols >> 4);
    for (int c = threadIdx.x; c < cols; c += blockDim.x)
    {
        unsigned int u = (lo[c >> 3] >> ((c & 7) * 4)) & 0xFu;
        unsigned int h = ((hi[c >> 3] >> ((c & 7) * 2)) & 3u) << 4;
        orow[c] = h2f(s[c >> 4]) * (float)((int)(u | h) - 32);
    }
}

// ---- conv1d weight transpose: src[c*taps+k] -> dst[k*channels+c] ----
extern "C" __global__ void conv_transpose(const float* __restrict__ src, float* __restrict__ dst,
                                          int channels, int taps)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= channels * taps) return;
    int c = i / taps, k = i % taps;
    dst[(long)k * channels + c] = src[i];
}

// ---- causal conv1d step over `chunkLen` tokens (ring state, SiLU, raw-qkv writeback) ----
// qkv: [chunkLen*qkvDim], WT: [4*qkvDim] (tap-major), ring: [3*qkvDim], convOut: [chunkLen*qkvDim]
// The 3-tap history lives in registers as a rolling (h0,h1,h2) view of ring slots
// (w, w+1, w+2): in the global form, token t's read of slot w hits the value
// written at t-1, exposing an L2 round-trip on every one of the chunkLen serial
// iterations. The register form computes the same values in the same order
// (hand-traced), reads the ring once at entry and writes the identical final
// state once at exit — multi-chunk prefill and decode continuation unaffected.
// The 32x-unrolled main loop pipelines the qkv loads (pure scheduling, values unchanged).
extern "C" __global__ void conv_step(const float* __restrict__ qkv, const float* __restrict__ WT,
                                     float* __restrict__ ring, float* __restrict__ convOut,
                                     int chunkLen, const int* __restrict__ d_pos, int writeIdx0, int qkvDim)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= qkvDim) return;
    int w0 = d_pos ? (*d_pos % 3) : writeIdx0;
    float wt0 = WT[c], wt1 = WT[qkvDim + c], wt2 = WT[2 * qkvDim + c], wt3 = WT[3 * qkvDim + c];
    int w1 = w0 + 1; if (w1 == 3) w1 = 0;
    int w2 = w1 + 1; if (w2 == 3) w2 = 0;
    float h0 = ring[(long)w0 * qkvDim + c];
    float h1 = ring[(long)w1 * qkvDim + c];
    float h2 = ring[(long)w2 * qkvDim + c];
    const float* qrow = qkv + c;
    float* orow = convOut + c;
    // 32x unroll, loads in a separate (fully unrolled) loop so all 32 LDGs are
    // issued before any use: `#pragma unroll` on a single fused loop left ptxas
    // scheduling load-use-load-use, exposing full DRAM latency per token. Each
    // token's acc expression (and the h-roll) is unchanged, so the values are
    // bit-identical — only the load issue order differs.
    int t = 0;
    for (; t + 32 <= chunkLen; t += 32)
    {
        float cv[32];
        #pragma unroll
        for (int i = 0; i < 32; i++) cv[i] = qrow[(long)(t + i) * qkvDim];
        #pragma unroll
        for (int i = 0; i < 32; i++)
        {
            float acc = h0 * wt0 + h1 * wt1 + h2 * wt2 + cv[i] * wt3;
            orow[(long)(t + i) * qkvDim] = siluF(acc);
            h0 = h1; h1 = h2; h2 = cv[i];
        }
    }
    for (; t < chunkLen; t++)
    {
        float cur = qrow[(long)t * qkvDim];
        float acc = h0 * wt0 + h1 * wt1 + h2 * wt2 + cur * wt3;
        orow[(long)t * qkvDim] = siluF(acc);
        h0 = h1; h1 = h2; h2 = cur;
    }
    // Final ring state: at w = (writeIdx0 + chunkLen) % 3 the slots (w, w+1, w+2)
    // hold (h0, h1, h2) — exactly what the per-token ring writes would have left.
    int w = (w0 + chunkLen) % 3;
    ring[(long)w * qkvDim + c] = h0;
    int wa = w + 1; if (wa == 3) wa = 0;
    ring[(long)wa * qkvDim + c] = h1;
    int wb = wa + 1; if (wb == 3) wb = 0;
    ring[(long)wb * qkvDim + c] = h2;
}

// ---- gated delta net recurrence (one block per v-head, 128 threads = rows) ----
// state layout per head: transposed, st[c*headVDim + r] == S[r][c] so that every
// thread's reads/writes stay coalesced and ownership is thread-local.
//
// FAST PATH (headKDim == headVDim == 128, hidden == 2560 — the Qwen3.5-4B config):
// the 64 KB per-head state lives in REGISTERS for the whole chunk: loaded once,
// written back once (1R+1W per element instead of 3R+2W for the streaming version;
// between tokens the ~100 MB/layer weight stream fully evicts L2, so every extra
// state pass was pure DRAM traffic — 240 MB/token across 24 GDN layers). The
// per-head alpha/beta projections (Q8_0 32x2560) are fused in too, removing two
// launch-bound GEMV launches per layer. Thread r handles Q8_0 element r+128k,
// i.e. block (r>>5)+4k of the row; lane l reads element (r&31) of that block.
template<int HKD, int HVD>
__device__ __forceinline__ void gdn_step_fast(
    const float* __restrict__ convOut, const float* __restrict__ z,
    const float* __restrict__ ssmA, const float* __restrict__ dtBias,
    const float* __restrict__ ssmNorm,
    const uint8_t* __restrict__ alphaW, const uint8_t* __restrict__ betaW,
    long long alphaRowBytes, const float* __restrict__ n1, int hidden,
    float* __restrict__ state, float* __restrict__ gated,
    int chunkLen, int qkDim, int vDim, int zDim,
    int numHeads, int numKHeads, float eps)
{
    const int h = blockIdx.x;
    const int r = threadIdx.x;              // row 0..HVD-1
    const int srcHead = h % numKHeads;

    __shared__ float qh[HVD], kh[HVD], scal[4], red[8];
    const float qs = 1.0f / sqrtf((float)HVD);
    float* st = state + (long long)h * (HKD * HVD);

    // Load the state row into registers once (thread r owns row r).
    float stReg[HKD];
    #pragma unroll
    for (int c = 0; c < HKD; c++) stReg[c] = st[c * HVD + r];

    for (int t = 0; t < chunkLen; t++)
    {
        const float* co = convOut + (long long)t * (2 * qkDim + vDim);
        float qv = co[srcHead * HKD + r];
        float kv = co[qkDim + srcHead * HKD + r];
        float vv = co[2 * qkDim + h * HVD + r];

        // L2-normalize q head (eps inside sqrt), then scale by 1/sqrt(HVD)
        float sq = blockReduceSum<4>(qv * qv, red);
        float invQ = 1.0f / sqrtf(sq + eps);
        qh[r] = qv * invQ * qs;

        float sk = blockReduceSum<4>(kv * kv, red);
        float invK = 1.0f / sqrtf(sk + eps);
        kh[r] = kv * invK;

        // Fused per-head alpha/beta projections (Q8_0). hidden == 2560 is
        // guaranteed by the dispatcher -> exactly 20 rounds of 128 elements.
        float accA = 0.0f, accB = 0.0f;
        const float* n1t = n1 + (long long)t * hidden;
        const uint8_t* aw = alphaW + (long long)h * alphaRowBytes;
        const uint8_t* bw = betaW + (long long)h * alphaRowBytes;
        #pragma unroll
        for (int k = 0; k < 20; k++)
        {
            int b = (r >> 5) + (k << 2);
            float xv = n1t[r + (k << 7)];
            float dA = h2f(*reinterpret_cast<const __half*>(aw + b * 34));
            float dB = h2f(*reinterpret_cast<const __half*>(bw + b * 34));
            accA += dA * (float)(int8_t)aw[b * 34 + 2 + (r & 31)] * xv;
            accB += dB * (float)(int8_t)bw[b * 34 + 2 + (r & 31)] * xv;
        }
        float aSum = blockReduceSum<4>(accA, red);
        float bSum = blockReduceSum<4>(accB, red + 4);   // separate slots: no red[0] race

        if (r == 0)
        {
            scal[0] = expf(softplusF(aSum + dtBias[h]) * ssmA[h]);   // decay
            scal[1] = sigmoidF(bSum);                                 // beta gate
        }
        __syncthreads();
        float decay = scal[0], betaH = scal[1];

        // Fused decay + k-dot: single read-modify-write of the state row.
        float kvMem = 0.0f;
        #pragma unroll
        for (int c = 0; c < HKD; c++)
        {
            float s = stReg[c] * decay;
            stReg[c] = s;
            kvMem += s * kh[c];
        }
        float delta = (vv - kvMem) * betaH;

        // S_row += k * delta_row ; core_row = dot(S_row, q)
        float coreVal = 0.0f;
        #pragma unroll
        for (int c = 0; c < HKD; c++)
        {
            float s = stReg[c] + kh[c] * delta;
            stReg[c] = s;
            coreVal += s * qh[c];
        }

        // RMS over the 128 core values, then gate by ssmNorm * SiLU(z)
        float css = blockReduceSum<4>(coreVal * coreVal, red);
        float rmsInv = 1.0f / sqrtf(css / (float)HVD + eps);
        float zv = z[(long long)t * zDim + h * HVD + r];
        gated[(long long)t * zDim + h * HVD + r] = coreVal * rmsInv * ssmNorm[r] * siluF(zv);
        __syncthreads();
    }

    // Write the state back once.
    #pragma unroll
    for (int c = 0; c < HKD; c++) st[c * HVD + r] = stReg[c];
}

// Generic fallback for configs outside the fast path's specialization: streaming
// state (original algorithm), alpha/beta computed inline. Correct, not optimal.
__device__ __forceinline__ void gdn_step_generic(
    const float* __restrict__ convOut, const float* __restrict__ z,
    const float* __restrict__ ssmA, const float* __restrict__ dtBias,
    const float* __restrict__ ssmNorm,
    const uint8_t* __restrict__ alphaW, const uint8_t* __restrict__ betaW,
    long long alphaRowBytes, const float* __restrict__ n1, int hidden,
    float* __restrict__ state, float* __restrict__ gated,
    int chunkLen, int qkDim, int vDim, int zDim,
    int numHeads, int numKHeads, int headKDim, int headVDim, float eps)
{
    int h = blockIdx.x;
    int r = threadIdx.x;
    int srcHead = h % numKHeads;

    __shared__ float qh[128], kh[128], scal[4], red[8];
    const float qs = 1.0f / sqrtf((float)headVDim);
    const int stateLen = headKDim * headVDim;

    for (int t = 0; t < chunkLen; t++)
    {
        const float* co = convOut + (long)t * (2 * qkDim + vDim);
        float qv = co[srcHead * headKDim + r];
        float kv = co[qkDim + srcHead * headKDim + r];
        float vv = co[2 * qkDim + h * headVDim + r];

        float sq = blockReduceSum<4>(qv * qv, red);
        float invQ = 1.0f / sqrtf(sq + eps);
        qh[r] = qv * invQ * qs;

        float sk = blockReduceSum<4>(kv * kv, red);
        float invK = 1.0f / sqrtf(sk + eps);
        kh[r] = kv * invK;

        // Inline per-head alpha/beta projections (Q8_0).
        float accA = 0.0f, accB = 0.0f;
        const float* n1t = n1 + (long)t * hidden;
        for (int c = r; c < hidden; c += 128)
        {
            int b = c >> 5;
            const uint8_t* ab = alphaW + (long)h * alphaRowBytes + (long)b * 34;
            const uint8_t* bb = betaW + (long)h * alphaRowBytes + (long)b * 34;
            accA += h2f(*reinterpret_cast<const __half*>(ab)) * (float)(int8_t)ab[2 + (c & 31)] * n1t[c];
            accB += h2f(*reinterpret_cast<const __half*>(bb)) * (float)(int8_t)bb[2 + (c & 31)] * n1t[c];
        }
        float aSum = blockReduceSum<4>(accA, red);
        float bSum = blockReduceSum<4>(accB, red + 4);

        if (r == 0)
        {
            scal[0] = expf(softplusF(aSum + dtBias[h]) * ssmA[h]);
            scal[1] = sigmoidF(bSum);
        }
        __syncthreads();
        float decay = scal[0], betaH = scal[1];

        float* st = state + (long)h * stateLen;
        for (int i = r; i < stateLen; i += headVDim) st[i] *= decay;

        float kvMem = 0.0f;
        #pragma unroll 8
        for (int c = 0; c < headKDim; c++) kvMem += st[c * headVDim + r] * kh[c];
        float delta = (vv - kvMem) * betaH;

        float coreVal = 0.0f;
        #pragma unroll 8
        for (int c = 0; c < headKDim; c++)
        {
            float s = st[c * headVDim + r] + kh[c] * delta;
            st[c * headVDim + r] = s;
            coreVal += s * qh[c];
        }

        float css = blockReduceSum<4>(coreVal * coreVal, red);
        float rmsInv = 1.0f / sqrtf(css / (float)headVDim + eps);
        float zv = z[(long)t * zDim + h * headVDim + r];
        gated[(long)t * zDim + h * headVDim + r] = coreVal * rmsInv * ssmNorm[r] * siluF(zv);
        __syncthreads();
    }
}

extern "C" __global__ void gdn_step(
    const float* __restrict__ convOut,   // [chunkLen * (2*qkDim + vDim)]
    const float* __restrict__ z,         // [chunkLen * zDim]
    const float* __restrict__ ssmA,      // [numHeads]
    const float* __restrict__ dtBias,    // [numHeads]
    const float* __restrict__ ssmNorm,   // [headVDim]
    const uint8_t* __restrict__ alphaW,  // [numHeads * hidden] Q8_0
    const uint8_t* __restrict__ betaW,   // [numHeads * hidden] Q8_0
    long long alphaRowBytes,
    const float* __restrict__ n1,        // [chunkLen * hidden] (rmsnorm output)
    int hidden,
    float* __restrict__ state,           // [numHeads * headKDim*headVDim]
    float* __restrict__ gated,           // [chunkLen * zDim]
    int chunkLen, int qkDim, int vDim, int zDim,
    int numHeads, int numKHeads, int headKDim, int headVDim, float eps)
{
    if (headKDim == 128 && headVDim == 128 && hidden == 2560)
        gdn_step_fast<128, 128>(convOut, z, ssmA, dtBias, ssmNorm, alphaW, betaW,
                                alphaRowBytes, n1, hidden, state, gated, chunkLen,
                                qkDim, vDim, zDim, numHeads, numKHeads, eps);
    else
        gdn_step_generic(convOut, z, ssmA, dtBias, ssmNorm, alphaW, betaW, alphaRowBytes,
                         n1, hidden, state, gated, chunkLen, qkDim, vDim, zDim,
                         numHeads, numKHeads, headKDim, headVDim, eps);
}

// ---- chunked GDN prep (batched prefill only) ----
//
// gdn_step_fast recomputes the q/k L2 norms and the per-head alpha/beta Q8_0
// projections inside the sequential per-token recurrence, but those parts are
// token-independent. The batched path precomputes them in two chunk-parallel
// kernels and runs a slimmed recurrence (one block reduce per token instead of
// five, no per-token weight re-reads). Every expression below replicates
// gdn_step_fast instruction-for-instruction, so results are bit-identical.

// qkN: [chunkLen][2][numKHeads][128] f32 — (which=0) q scaled by 1/sqrt(128),
// (which=1) k. One block per (token, k-head), 128 threads (matches the fast
// path's reduction width). 128/2560 configs only (wrapper-guarded).
extern "C" __global__ void gdn_norm(const float* __restrict__ convOut,
                                    float* __restrict__ qkN,
                                    int chunkLen, int qkDim, int vDim,
                                    int numKHeads, float eps)
{
    int t = blockIdx.x / numKHeads;
    int kh = blockIdx.x - t * numKHeads;
    int r = threadIdx.x;
    const float* co = convOut + (long)t * (2 * qkDim + vDim);
    __shared__ float red[8];

    float qv = co[kh * 128 + r];
    float sq = blockReduceSum<4>(qv * qv, red);
    float invQ = 1.0f / sqrtf(sq + eps);
    const float qs = 1.0f / sqrtf(128.0f);
    float* outQ = qkN + ((long)t * 2 * numKHeads + kh) * 128;
    outQ[r] = qv * invQ * qs;

    float kv = co[qkDim + kh * 128 + r];
    float sk = blockReduceSum<4>(kv * kv, red);
    float invK = 1.0f / sqrtf(sk + eps);
    float* outK = outQ + (long)numKHeads * 128;
    outK[r] = kv * invK;
}

// Pre-dequant the per-head Q8_0 alpha/beta projections to f32:
// wA/wB[h*hidden + c] = h2f(scale) * (float)(int8_t)q — one FMUL per element,
// the same single rounding gdn_ab's inline form performs, so the downstream
// dot products are bit-identical. Runs once per layer (n = numHeads*hidden).
extern "C" __global__ void gdn_wdeq(const uint8_t* __restrict__ alphaW,
                                    const uint8_t* __restrict__ betaW,
                                    long long alphaRowBytes,
                                    float* __restrict__ wA,
                                    float* __restrict__ wB,
                                    int n, int hidden)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int h = i / hidden;
    int c = i - h * hidden;
    int b = c >> 5;
    const uint8_t* aw = alphaW + (long)h * alphaRowBytes + (long)b * 34;
    const uint8_t* bw = betaW + (long)h * alphaRowBytes + (long)b * 34;
    wA[i] = h2f(*reinterpret_cast<const __half*>(aw)) * (float)(int8_t)aw[2 + (c & 31)];
    wB[i] = h2f(*reinterpret_cast<const __half*>(bw)) * (float)(int8_t)bw[2 + (c & 31)];
}

// decayOut/betaOut: [chunkLen][numHeads] f32. One block per (token, v-head),
// 128 threads; reads the pre-dequantized f32 projections (gdn_wdeq) instead of
// dequantizing Q8_0 inline — same per-element products (one FMUL each), same
// accumulation order, same reduction tree via blockReduceSum2 (bit-identical),
// but ~2x fewer instructions and loads per element.
extern "C" __global__ void gdn_ab(const float* __restrict__ wA,
                                  const float* __restrict__ wB,
                                  const float* __restrict__ n1,
                                  const float* __restrict__ ssmA,
                                  const float* __restrict__ dtBias,
                                  float* __restrict__ decayOut,
                                  float* __restrict__ betaOut,
                                  int chunkLen, int hidden, int numHeads)
{
    int t = blockIdx.x / numHeads;
    int h = blockIdx.x - t * numHeads;
    int r = threadIdx.x;
    __shared__ float red[8];

    float accA = 0.0f, accB = 0.0f;
    const float* n1t = n1 + (long)t * hidden;
    const float* aw = wA + (long)h * hidden;
    const float* bw = wB + (long)h * hidden;
    #pragma unroll
    for (int k = 0; k < 20; k++)
    {
        int c = r + (k << 7);
        float xv = n1t[c];
        accA += aw[c] * xv;
        accB += bw[c] * xv;
    }
    float aSum, bSum;
    blockReduceSum2<4>(accA, accB, red, &aSum, &bSum);
    if (r == 0)
    {
        decayOut[(long)t * numHeads + h] = expf(softplusF(aSum + dtBias[h]) * ssmA[h]);
        betaOut[(long)t * numHeads + h] = sigmoidF(bSum);
    }
}

// gdn_ab4: traffic-optimized variant of gdn_ab (hidden == 2560, numHeads % 4 == 0).
// One block = (4-token tile x 4-head group), 512 threads = 4 groups of 128; each
// group owns one v-head over the 4 tokens. The tile's n1 rows (40 KB) are staged
// into shared memory once per block instead of being re-read from L2 by every
// head, and each head's weight row is read once for all 4 tokens — cutting L2
// traffic ~4x (the per-(token,head) gdn_ab form re-reads each n1 row 32x and
// each weight row 1640x, ~1.6 GB/launch, at the throttled-L2 roofline).
// Bit-identical to gdn_ab: per (token,head) the k=0..19 accumulation order is
// unchanged, and the 8-value batched reduce below applies the exact
// blockReduceSum<4> tree to each value independently (warp shuffles o=16..1,
// then the 4 warp partials through o=2,1 — same shape as blockReduceSum2).
extern "C" __global__ void gdn_ab4(const float* __restrict__ wA,
                                   const float* __restrict__ wB,
                                   const float* __restrict__ n1,
                                   const float* __restrict__ ssmA,
                                   const float* __restrict__ dtBias,
                                   float* __restrict__ decayOut,
                                   float* __restrict__ betaOut,
                                   int chunkLen, int hidden, int numHeads)
{
    __shared__ float sN1[4 * 2560];      // n1 tile (invalid tail rows -> 0)
    __shared__ float red[4 * 4 * 8];     // [group][warp-in-group][value]

    // Grid is (head-groups, tiles) — NOT (tiles, head-groups): CUDA linearizes
    // x-fastest, so consecutive blocks are the 8 head-groups of the SAME tile.
    // They run concurrently and share the 40 KB n1 tile through L2 (it is read
    // from DRAM once per tile instead of once per tile per group: 17 MB vs
    // 134 MB per launch; the 4 MB L2 cannot hold n1 across a group's sweep).
    int t0 = blockIdx.y * 4;
    int g = threadIdx.x >> 7;            // head-group within block (0..3)
    int r = threadIdx.x & 127;           // thread within group (owns col r+128k)
    int h = blockIdx.x * 4 + g;          // v-head this group owns
    int lane = r & 31, wid = r >> 5;     // warp within group

    // Stage the tile: 2560 cols = 5 * 512, so no column guard is needed.
    #pragma unroll
    for (int j = 0; j < 5; j++)
    {
        int col = threadIdx.x + 512 * j;
        #pragma unroll
        for (int tg = 0; tg < 4; tg++)
        {
            int t = t0 + tg;
            sN1[tg * 2560 + col] = (t < chunkLen) ? n1[(long)t * 2560 + col] : 0.0f;
        }
    }
    __syncthreads();

    const float* aw = wA + (long)h * 2560;
    const float* bw = wB + (long)h * 2560;
    float accA[4] = {0.0f, 0.0f, 0.0f, 0.0f}, accB[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int k = 0; k < 20; k++)
    {
        int c = r + (k << 7);
        float wa = aw[c], wb = bw[c];
        #pragma unroll
        for (int tg = 0; tg < 4; tg++)
        {
            float xv = sN1[tg * 2560 + c];
            accA[tg] += wa * xv;
            accB[tg] += wb * xv;
        }
    }

    // 8-value batched reduce (values 0..3 = accA, 4..7 = accB), one sync.
    float x[8];
    #pragma unroll
    for (int v = 0; v < 4; v++) { x[v] = accA[v]; x[4 + v] = accB[v]; }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        #pragma unroll
        for (int v = 0; v < 8; v++)
            x[v] += __shfl_down_sync(0xffffffffu, x[v], o);
    if (lane == 0)
        #pragma unroll
        for (int v = 0; v < 8; v++) red[g * 32 + wid * 8 + v] = x[v];
    __syncthreads();
    if (wid == 0)
    {
        // lane = v*4 + wq holds warp-wq's partial of value v; the o=2,1 tree
        // leaves value v's sum on lane v*4 (identical shape to blockReduceSum<4>).
        float s = red[g * 32 + (lane & 3) * 8 + (lane >> 2)];
        #pragma unroll
        for (int o = 2; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        float sA[4], sB[4];
        #pragma unroll
        for (int v = 0; v < 4; v++)
        {
            sA[v] = __shfl_sync(0xffffffffu, s, v << 2);
            sB[v] = __shfl_sync(0xffffffffu, s, 16 + (v << 2));
        }
        if (lane == 0)
        {
            float db = dtBias[h], sa = ssmA[h];
            #pragma unroll
            for (int tg = 0; tg < 4; tg++)
            {
                int t = t0 + tg;
                if (t < chunkLen)
                {
                    decayOut[(long)t * numHeads + h] = expf(softplusF(sA[tg] + db) * sa);
                    betaOut[(long)t * numHeads + h] = sigmoidF(sB[tg]);
                }
            }
        }
    }
}

// gdn_ab4p: persistent variant of gdn_ab4 for large chunks (hidden == 2560,
// numHeads % 4 == 0, chunkLen >= 128). Grid = (numHeads/4) * 5 blocks of 512
// threads: block p owns head-group bg = p%8 (heads bg*4..bg*4+3, one per
// 128-thread group) and tile substream sub = p/8, streaming 4-token tiles
// T = sub, sub+5, sub+10, .... The 8 blocks with the same sub (p = 8*sub+0..7,
// consecutive ids -> concurrent) stage the same tile T at nearly the same time
// and share it through L2, while each block's weight rows (4 heads x 2 x 2560
// f32 = 80 KB) are loaded into registers ONCE (40 floats/thread) instead of
// being re-read from L2 by every tile: weight L2 traffic drops ~262 MB -> 3 MB
// per launch. Bit-identical to gdn_ab4/gdn_ab: per (token,head) the k=0..19
// accumulation order and the 8-value reduce tree are unchanged.
extern "C" __global__ void gdn_ab4p(const float* __restrict__ wA,
                                    const float* __restrict__ wB,
                                    const float* __restrict__ n1,
                                    const float* __restrict__ ssmA,
                                    const float* __restrict__ dtBias,
                                    float* __restrict__ decayOut,
                                    float* __restrict__ betaOut,
                                    int chunkLen, int hidden, int numHeads)
{
    __shared__ float sN1[4 * 2560];      // n1 tile (invalid tail rows -> 0)
    __shared__ float red[4 * 4 * 8];     // [group][warp-in-group][value]

    int bg = blockIdx.x & 7;             // head-group (4 v-heads)
    int sub = blockIdx.x >> 3;           // tile substream (0..4)
    int g = threadIdx.x >> 7;            // head-group within block (0..3)
    int r = threadIdx.x & 127;           // thread within group (owns col r+128k)
    int h = bg * 4 + g;                  // v-head this group owns
    int lane = r & 31, wid = r >> 5;     // warp within group

    // This thread's weight slice, loaded once for all tiles.
    const float* aw = wA + (long)h * 2560;
    const float* bw = wB + (long)h * 2560;
    float wa[20], wb[20];
    #pragma unroll
    for (int k = 0; k < 20; k++)
    {
        int c = r + (k << 7);
        wa[k] = aw[c];
        wb[k] = bw[c];
    }

    int numTiles = (chunkLen + 3) >> 2;
    for (int T = sub; T < numTiles; T += 5)
    {
        int t0 = T * 4;
        // Stage the tile: 2560 cols = 5 * 512, so no column guard is needed.
        #pragma unroll
        for (int j = 0; j < 5; j++)
        {
            int col = threadIdx.x + 512 * j;
            #pragma unroll
            for (int tg = 0; tg < 4; tg++)
            {
                int t = t0 + tg;
                sN1[tg * 2560 + col] = (t < chunkLen) ? n1[(long)t * 2560 + col] : 0.0f;
            }
        }
        __syncthreads();

        float accA[4] = {0.0f, 0.0f, 0.0f, 0.0f}, accB[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int k = 0; k < 20; k++)
        {
            int c = r + (k << 7);
            float wva = wa[k], wvb = wb[k];
            #pragma unroll
            for (int tg = 0; tg < 4; tg++)
            {
                float xv = sN1[tg * 2560 + c];
                accA[tg] += wva * xv;
                accB[tg] += wvb * xv;
            }
        }

        // 8-value batched reduce (values 0..3 = accA, 4..7 = accB), one sync.
        float x[8];
        #pragma unroll
        for (int v = 0; v < 4; v++) { x[v] = accA[v]; x[4 + v] = accB[v]; }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            #pragma unroll
            for (int v = 0; v < 8; v++)
                x[v] += __shfl_down_sync(0xffffffffu, x[v], o);
        if (lane == 0)
            #pragma unroll
            for (int v = 0; v < 8; v++) red[g * 32 + wid * 8 + v] = x[v];
        __syncthreads();
        if (wid == 0)
        {
            // lane = v*4 + wq holds warp-wq's partial of value v; the o=2,1 tree
            // leaves value v's sum on lane v*4 (identical shape to blockReduceSum<4>).
            float s = red[g * 32 + (lane & 3) * 8 + (lane >> 2)];
            #pragma unroll
            for (int o = 2; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
            float sA[4], sB[4];
            #pragma unroll
            for (int v = 0; v < 4; v++)
            {
                sA[v] = __shfl_sync(0xffffffffu, s, v << 2);
                sB[v] = __shfl_sync(0xffffffffu, s, 16 + (v << 2));
            }
            if (lane == 0)
            {
                float db = dtBias[h], sa = ssmA[h];
                #pragma unroll
                for (int tg = 0; tg < 4; tg++)
                {
                    int t = t0 + tg;
                    if (t < chunkLen)
                    {
                        decayOut[(long)t * numHeads + h] = expf(softplusF(sA[tg] + db) * sa);
                        betaOut[(long)t * numHeads + h] = sigmoidF(sB[tg]);
                    }
                }
            }
        }
        // Third sync: the epilogue's red reads must finish before the next
        // tile's red writes (and before sN1 is restaged).
        __syncthreads();
    }
}

// Slim recurrence: state update only, reading the precomputed q/k norms and
// decay/beta. One block per v-head, 128 threads (thread r owns state row r).
// `gated` is f16 (RN): the batched-prefill path feeds the SSM-out GEMM directly,
// so the f32 gated row + a separate f32->f16 pass are skipped (bit-identical).
template<int HKD, int HVD>
__device__ __forceinline__ void gdn_step2_fast(
    const float* __restrict__ qkN, const float* __restrict__ decayBuf,
    const float* __restrict__ betaBuf, const float* __restrict__ convOut,
    const float* __restrict__ z, const float* __restrict__ ssmNorm,
    float* __restrict__ state, __half* __restrict__ gated,
    int chunkLen, int qkDim, int vDim, int zDim,
    int numHeads, int numKHeads, float eps)
{
    const int h = blockIdx.x;
    const int r = threadIdx.x;
    const int srcHead = h % numKHeads;
    __shared__ float qh[HVD], kh[HVD], red[8];
    float* st = state + (long long)h * (HKD * HVD);

    float stReg[HKD];
    #pragma unroll
    for (int c = 0; c < HKD; c++) stReg[c] = st[c * HVD + r];

    const long long qkRow = (long long)numKHeads * HKD;
    const long long convRow = 2 * qkDim + vDim;
    // Token 0's per-thread scalars, then one-token-ahead prefetch (clamped index,
    // block-uniform select): their global-load latency hides under the ~2x128-FMA
    // chains. Pure load-timing change — values and order are identical.
    float vv = convOut[2 * qkDim + h * HVD + r];
    float decay = decayBuf[h];
    float betaH = betaBuf[h];
    float zv = z[h * HVD + r];
    for (int t = 0; t < chunkLen; t++)
    {
        const float* qrow = qkN + (long long)t * 2 * qkRow;
        qh[r] = qrow[srcHead * HKD + r];
        kh[r] = qrow[qkRow + srcHead * HKD + r];
        const int t1 = (t + 1 < chunkLen) ? (t + 1) : t;
        const float pv = convOut[(long long)t1 * convRow + 2 * qkDim + h * HVD + r];
        const float pd = decayBuf[(long long)t1 * numHeads + h];
        const float pb = betaBuf[(long long)t1 * numHeads + h];
        const float pz = z[(long long)t1 * zDim + h * HVD + r];
        __syncthreads();

        // Fused decay + k-dot: single read-modify-write of the state row.
        float kvMem = 0.0f;
        #pragma unroll
        for (int c = 0; c < HKD; c++)
        {
            float s = stReg[c] * decay;
            stReg[c] = s;
            kvMem += s * kh[c];
        }
        float delta = (vv - kvMem) * betaH;

        // S_row += k * delta_row ; core_row = dot(S_row, q)
        float coreVal = 0.0f;
        #pragma unroll
        for (int c = 0; c < HKD; c++)
        {
            float s = stReg[c] + kh[c] * delta;
            stReg[c] = s;
            coreVal += s * qh[c];
        }

        // RMS over the 128 core values, then gate by ssmNorm * SiLU(z)
        float css = blockReduceSum<4>(coreVal * coreVal, red);
        float rmsInv = 1.0f / sqrtf(css / (float)HVD + eps);
        gated[(long long)t * zDim + h * HVD + r] = coreVal * rmsInv * ssmNorm[r] * siluF(zv);
        __syncthreads();
        vv = pv; decay = pd; betaH = pb; zv = pz;
    }

    // Write the state back once.
    #pragma unroll
    for (int c = 0; c < HKD; c++) st[c * HVD + r] = stReg[c];
}

extern "C" __global__ void gdn_step2(
    const float* __restrict__ qkN, const float* __restrict__ decayBuf,
    const float* __restrict__ betaBuf, const float* __restrict__ convOut,
    const float* __restrict__ z, const float* __restrict__ ssmNorm,
    float* __restrict__ state, __half* __restrict__ gated,
    int chunkLen, int qkDim, int vDim, int zDim,
    int numHeads, int numKHeads, int headKDim, int headVDim, float eps)
{
    // 128/128 fast path only; the wrapper falls back to fused gdn_step otherwise.
    gdn_step2_fast<128, 128>(qkN, decayBuf, betaBuf, convOut, z, ssmNorm, state, gated,
                             chunkLen, qkDim, vDim, zDim, numHeads, numKHeads, eps);
}

// ---- deinterleave fused Q+gate: qf[t, h*512+d | h*512+256+d] -> q/gate[t, h*256+d] ----
extern "C" __global__ void deint(const float* __restrict__ qf, float* __restrict__ q,
                                 float* __restrict__ gate, int chunkLen, int heads, int headDim)
{
    int total = chunkLen * heads * headDim;
    int stride = heads * 2 * headDim;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x)
    {
        int t = i / (heads * headDim);
        int rem = i % (heads * headDim);
        int h = rem / headDim, d = rem % headDim;
        q[i] = qf[(long)t * stride + h * 2 * headDim + d];
        gate[i] = qf[(long)t * stride + h * 2 * headDim + headDim + d];
    }
}

// ---- per-head RMSNorm + NeoX partial RoPE (in-place), pos = posBase + t ----
// x: [chunkLen*heads*headDim], block = headDim threads, one block per (token, head).
extern "C" __global__ void qknorm_rope(float* __restrict__ x, const float* __restrict__ normW,
                                       const float* __restrict__ freqs,
                                       int posBase, int chunkLen, int heads,
                                       int headDim, int ropeHalf, float eps)
{
    int row = blockIdx.x;                 // t*heads + h
    int t = row / heads;
    int d = threadIdx.x;
    __shared__ float sh[256 + 8];
    float* red = sh + 256;

    float xv = x[(long)row * headDim + d];
    float ss = blockReduceSum<8>(xv * xv, red);
    float inv = 1.0f / sqrtf(ss / (float)headDim + eps);
    sh[d] = xv * inv * normW[d];
    __syncthreads();
    if (d < ropeHalf)
    {
        float a = sh[d], b = sh[d + ropeHalf];
        float theta = (float)(posBase + t) * freqs[d];
        float c = cosf(theta), s = sinf(theta);
        sh[d] = a * c - b * s;
        sh[d + ropeHalf] = a * s + b * c;
    }
    __syncthreads();
    x[(long)row * headDim + d] = sh[d];
}

// ---- KV cache append (f16), layout [kvHeads][maxSeq][headDim] ----
extern "C" __global__ void kv_append(const float* __restrict__ k, const float* __restrict__ v,
                                     __half* __restrict__ cacheK, __half* __restrict__ cacheV,
                                     int posBase, int chunkLen, int kvHeads, int headDim, long maxSeq)
{
    long total = (long)chunkLen * kvHeads * headDim;
    long stride = (long)gridDim.x * blockDim.x;
    for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < total; i += stride)
    {
        int t = (int)(i / ((long)kvHeads * headDim));
        int rem = (int)(i % ((long)kvHeads * headDim));
        int kvh = rem / headDim;
        int d = rem % headDim;
        long dst = ((long)kvh * maxSeq + posBase + t) * headDim + d;
        cacheK[dst] = __float2half(k[(long)t * kvHeads * headDim + rem]);
        cacheV[dst] = __float2half(v[(long)t * kvHeads * headDim + rem]);
    }
}

// ---- causal GQA attention (+ sigmoid output gate fused) ----
// grid = chunkLen*heads blocks (blockIdx = t*heads + h), 128 threads (4 warps).
// Dynamic shared: qh[headDim] + scores[maxSeq] + accw[4*headDim] + red[4].
// Causal GQA attention with fused sigmoid output gate. One block per (token,
// head), 256 threads (8 warps). K/V live in the cache as f16; each lane owns 8
// contiguous f16 elements per position (one uint4 load), so headDim must be 256.
extern "C" __global__ void attn_fwd(const float* __restrict__ q, const float* __restrict__ gate,
                                    const __half* __restrict__ cacheK, const __half* __restrict__ cacheV,
                                    float* __restrict__ out,
                                    int startPos, int chunkLen, long maxSeq,
                                    int heads, int kvHeads, int headDim, float scale)
{
    int bh = blockIdx.x;
    int t = bh / heads;
    int h = bh % heads;
    int groupSize = heads / kvHeads;
    int kvh = h / groupSize;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int NW = 8;                              // warps per block (blockDim.x == 256)

    extern __shared__ float sh[];
    float* qh = sh;                               // headDim
    float* scores = sh + headDim;                // maxSeq
    float* accw = scores + maxSeq;               // NW * headDim
    float* red = accw + NW * headDim;            // NW

    for (int d = threadIdx.x; d < headDim; d += blockDim.x)
        qh[d] = q[((long)t * heads + h) * headDim + d];
    __syncthreads();

    int n = startPos + t + 1;
    const __half* kBase = cacheK + (long)kvh * maxSeq * headDim;
    const __half* vBase = cacheV + (long)kvh * maxSeq * headDim;

    // Pass 1: scores = scale * dot(q, K[p]) — one warp per position; lane l owns
    // elements 8l..8l+7 (one uint4 of f16 per position).
    for (int p = warp; p < n; p += NW)
    {
        const __half* kp = kBase + (long)p * headDim + lane * 8;
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < headDim / 256; j++)
        {
            uint4 k4 = *reinterpret_cast<const uint4*>(kp + j * 256);
            const __half2* k2 = reinterpret_cast<const __half2*>(&k4);
            const float* qf = qh + j * 256 + lane * 8;
            #pragma unroll
            for (int e = 0; e < 4; e++)
            {
                float2 kf = __half22float2(k2[e]);
                acc += qf[2 * e] * kf.x + qf[2 * e + 1] * kf.y;
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
        if (lane == 0) scores[p] = acc * scale;
    }
    __syncthreads();

    // Max reduce
    float mval = -INF_F;
    for (int p = threadIdx.x; p < n; p += blockDim.x) mval = fmaxf(mval, scores[p]);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mval = fmaxf(mval, __shfl_down_sync(0xffffffffu, mval, o));
    if (lane == 0) red[warp] = mval;
    __syncthreads();
    if (warp == 0)
    {
        mval = (lane < NW) ? red[lane] : -INF_F;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) mval = fmaxf(mval, __shfl_down_sync(0xffffffffu, mval, o));
        if (lane == 0) red[0] = mval;
    }
    __syncthreads();
    mval = red[0];

    // Exp + sum
    float lsum = 0.0f;
    for (int p = threadIdx.x; p < n; p += blockDim.x) { float e = expf(scores[p] - mval); scores[p] = e; lsum += e; }
    lsum = blockReduceSum<NW>(lsum, red);
    float invSum = 1.0f / lsum;

    // Pass 2: weighted V sum — per-warp private accumulators (8 dims/lane in registers).
    float av[8];
    #pragma unroll
    for (int j = 0; j < 8; j++) av[j] = 0.0f;
    for (int p = warp; p < n; p += NW)
    {
        float wgt = scores[p];
        const __half* vp = vBase + (long)p * headDim + lane * 8;
        #pragma unroll
        for (int j = 0; j < headDim / 256; j++)
        {
            uint4 v4 = *reinterpret_cast<const uint4*>(vp + j * 256);
            const __half2* v2 = reinterpret_cast<const __half2*>(&v4);
            #pragma unroll
            for (int e = 0; e < 4; e++)
            {
                float2 vf = __half22float2(v2[e]);
                av[2 * e] += wgt * vf.x;
                av[2 * e + 1] += wgt * vf.y;
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; j++)
        accw[warp * headDim + lane * 8 + j] = av[j];
    __syncthreads();

    for (int d = threadIdx.x; d < headDim; d += blockDim.x)
    {
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < NW; w++) s += accw[w * headDim + d];
        long gi = ((long)t * heads + h) * headDim + d;
        out[gi] = s * invSum * sigmoidF(gate[gi]);
    }
}

// ---- batched-prefill tensor-core attention helpers ----
//
// The batched path computes attention as GEMMs instead of this file's SIMT
// attn_fwd: scores = Q_f16 @ K_cache_f16^T and out = P_f16 @ V_cache_f16 via
// strided-batched cuBLAS (one batch = the 4 query heads sharing a KV head).
// These two kernels do the causal-softmax in between and the fused output
// gate after, so the whole attention block stays on tensor cores.

// Causal softmax over QK scores. scores: [heads * m, nCols] f32 row-major
// (row = head * m + t); probs split into an f16 hi/lo pair (p = hi + lo with
// |lo| <= 2^-11 |p|) so the PV GEMM pair reproduces f32 probs on tensor
// cores. Columns p > pos + t are masked to zero (they are still read by the
// PV GEMM). Requires nCols <= 16 * blockDim.x (MaxSeq 4096, blockDim 256).
extern "C" __global__ void attn_softmax_mask(const float* __restrict__ scores,
                                             __half* __restrict__ probsHi,
                                             __half* __restrict__ probsLo,
                                             int m, int nCols, int pos, long long ldp)
{
    int row = blockIdx.x;                 // h * m + t
    int t = row % m;
    int limit = pos + t;                  // last valid column for this token
    const float* srow = scores + (long long)row * ldp;
    __half* prow = probsHi + (long long)row * ldp;

    float mval = -INF_F;
    for (int p = threadIdx.x; p <= limit; p += blockDim.x)
        mval = fmaxf(mval, srow[p]);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mval = fmaxf(mval, __shfl_down_sync(0xffffffffu, mval, o));
    __shared__ float red[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) red[warp] = mval;
    __syncthreads();
    if (warp == 0)
    {
        mval = (lane < 8) ? red[lane] : -INF_F;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) mval = fmaxf(mval, __shfl_down_sync(0xffffffffu, mval, o));
        if (lane == 0) red[0] = mval;
    }
    __syncthreads();
    mval = red[0];

    float ev[16];                         // exp values (<= nCols/256 = 16 per thread)
    int cnt = 0;
    float lsum = 0.0f;
    for (int p = threadIdx.x; p <= limit; p += blockDim.x)
    {
        float e = expf(srow[p] - mval);
        ev[cnt++] = e;
        lsum += e;
    }
    __half* plo = probsLo + (long long)row * ldp;
    for (int p = limit + 1 + threadIdx.x; p < nCols; p += blockDim.x)
    {
        prow[p] = __float2half(0.0f);
        plo[p] = __float2half(0.0f);
    }
    lsum = blockReduceSum<8>(lsum, red);
    float inv = 1.0f / lsum;
    cnt = 0;
    for (int p = threadIdx.x; p <= limit; p += blockDim.x)
    {
        float pv = ev[cnt++] * inv;
        __half hi = __float2half(pv);
        prow[p] = hi;
        plo[p] = __float2half(pv - __half2float(hi));   // f16 residual (hi + lo ~= p)
    }
}

// Fused output gate + f16 cast for the PV result: dst[i] = f16(out[i] *
// sigmoid(gate[i])), 8 elements per thread (n % 8 == 0).
extern "C" __global__ void gate_mul_f16(const float* __restrict__ out, const float* __restrict__ gate,
                                        __half* __restrict__ dst, long long n)
{
    long long i = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i >= n) return;
    float4 a = *reinterpret_cast<const float4*>(out + i);
    float4 b = *reinterpret_cast<const float4*>(out + i + 4);
    float4 g0 = *reinterpret_cast<const float4*>(gate + i);
    float4 g1 = *reinterpret_cast<const float4*>(gate + i + 4);
    __half2* d = reinterpret_cast<__half2*>(dst + i);   // 16 B aligned (i % 8 == 0)
    d[0] = __floats2half2_rn(a.x * sigmoidF(g0.x), a.y * sigmoidF(g0.y));
    d[1] = __floats2half2_rn(a.z * sigmoidF(g0.z), a.w * sigmoidF(g0.w));
    d[2] = __floats2half2_rn(b.x * sigmoidF(g1.x), b.y * sigmoidF(g1.y));
    d[3] = __floats2half2_rn(b.z * sigmoidF(g1.z), b.w * sigmoidF(g1.w));
}

// ---- paged KV cache + FlashAttention-2 (sm_75 TC) + FlashDecoding (Split-K) ----
// KV_PAGE = 256 tokens per page; each page holds [kvHeads][256][headDim] f16.
// Supports arbitrary context lengths (300K+) with zero O(maxSeq) smem/scores buffers.
#define KV_PAGE 256
#define FD_SPLITS 16

extern "C" __global__ void qknorm_rope_strided(float* __restrict__ x, const float* __restrict__ normW,
                                               const float* __restrict__ freqs,
                                               const int* __restrict__ d_pos, int posBase,
                                               int chunkLen, int heads, int headDim, int headStride,
                                               int ropeHalf, float eps)
{
    int row = blockIdx.x;                 // t*heads + h
    int t = row / heads;
    int d = threadIdx.x;
    int pBase = d_pos ? *d_pos : posBase;
    __shared__ float sh[256 + 8];
    float* red = sh + 256;

    float xv = x[(long long)row * headStride + d];
    float ss = blockReduceSum<8>(xv * xv, red);
    float inv = 1.0f / sqrtf(ss / (float)headDim + eps);
    sh[d] = xv * inv * normW[d];
    __syncthreads();
    if (d < ropeHalf)
    {
        float a = sh[d], b = sh[d + ropeHalf];
        float theta = (float)(pBase + t) * freqs[d];
        float c = cosf(theta), s = sinf(theta);
        sh[d] = a * c - b * s;
        sh[d + ropeHalf] = a * s + b * c;
    }
    __syncthreads();
    x[(long long)row * headStride + d] = sh[d];
}

extern "C" __global__ void kv_append_paged(const float* __restrict__ k, const float* __restrict__ v,
                                           __half* const* __restrict__ pagesK, __half* const* __restrict__ pagesV,
                                           const int* __restrict__ d_pos, int posBase,
                                           int chunkLen, int kvHeads, int headDim)
{
    int pBase = d_pos ? *d_pos : posBase;
    long long total = (long long)chunkLen * kvHeads * headDim;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += stride)
    {
        int t = (int)(i / ((long long)kvHeads * headDim));
        int rem = (int)(i % ((long long)kvHeads * headDim));
        int kvh = rem / headDim;
        int d = rem % headDim;
        int p = pBase + t;
        int pageIdx = p >> 8;
        int inPage = p & 255;
        long long dst = ((long long)kvh * KV_PAGE + inPage) * headDim + d;
        pagesK[pageIdx][dst] = __float2half_rn(k[(long long)t * kvHeads * headDim + rem]);
        pagesV[pageIdx][dst] = __float2half_rn(v[(long long)t * kvHeads * headDim + rem]);
    }
}

// FlashDecoding Stage 1: grid = (FD_SPLITS, heads), block = 256 (8 warps).
// qStride = 512 when reading directly from interleaved qf ([q(256)|gate(256)]), else 256.
// partial: [heads][FD_SPLITS][headDim + 2] floats (last 2 = m_split, l_split).
extern "C" __global__ void flash_decode_split(const float* __restrict__ q, int qStride,
                                              const __half* const* __restrict__ pagesK,
                                              const __half* const* __restrict__ pagesV,
                                              float* __restrict__ partial,
                                              const int* __restrict__ d_pos, int startPos,
                                              int heads, int kvHeads, float scale)
{
    const int split = blockIdx.x;
    const int h = blockIdx.y;
    const int kvh = h / (heads / kvHeads);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = (d_pos ? *d_pos : startPos) + 1;

    int splitSize = ((n + FD_SPLITS - 1) / FD_SPLITS + 31) & ~31;
    if (splitSize < 32) splitSize = 32;
    int s0 = split * splitSize;
    int s1 = s0 + splitSize;
    if (s1 > n) s1 = n;

    float* pout = partial + ((long long)h * FD_SPLITS + split) * 258;
    if (s0 >= n)
    {
        if (threadIdx.x == 0) { pout[256] = -INF_F; pout[257] = 0.0f; }
        return;
    }

    __shared__ float qh[256];
    __shared__ float accw[8 * 256];
    __shared__ float sm_m[8];
    __shared__ float sm_l[8];

    qh[threadIdx.x] = q[(long long)h * qStride + threadIdx.x] * scale;
    __syncthreads();

    float qLocal[8];
    #pragma unroll
    for (int j = 0; j < 8; j++) qLocal[j] = qh[lane * 8 + j];

    float m_w = -INF_F;
    float l_w = 0.0f;
    float av[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int p = s0 + warp; p < s1; p += 8)
    {
        int pg = p >> 8;
        int off = ((kvh * KV_PAGE + (p & 255)) * 256) + lane * 8;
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
            alpha = (m_w == -INF_F) ? 0.0f : expf(m_w - score);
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

    if (lane == 0) { sm_m[warp] = m_w; sm_l[warp] = l_w; }
    #pragma unroll
    for (int j = 0; j < 8; j++) accw[warp * 256 + lane * 8 + j] = av[j];
    __syncthreads();

    float m_tot = -INF_F;
    #pragma unroll
    for (int w = 0; w < 8; w++) if (sm_l[w] > 0.0f) m_tot = fmaxf(m_tot, sm_m[w]);

    float acc_d = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; w++)
    {
        if (sm_l[w] > 0.0f)
            acc_d += accw[w * 256 + threadIdx.x] * expf(sm_m[w] - m_tot);
    }
    pout[threadIdx.x] = acc_d;
    if (threadIdx.x == 0)
    {
        float l_tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; w++)
            if (sm_l[w] > 0.0f) l_tot += sm_l[w] * expf(sm_m[w] - m_tot);
        pout[256] = m_tot;
        pout[257] = l_tot;
    }
}

// FlashDecoding Stage 2: grid = heads, block = 256.
// Fuses sigmoid(gate) read from gateBase + h*gateStride + d (pass qf + 256 with gateStride = 512!).
extern "C" __global__ void flash_decode_reduce(const float* __restrict__ partial,
                                               const float* __restrict__ gateBase, int gateStride,
                                               float* __restrict__ out,
                                               int heads)
{
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    const float* pBase = partial + (long long)h * FD_SPLITS * 258;

    float m_tot = -INF_F;
    #pragma unroll
    for (int s = 0; s < FD_SPLITS; s++)
    {
        float ls = pBase[s * 258 + 257];
        if (ls > 0.0f) m_tot = fmaxf(m_tot, pBase[s * 258 + 256]);
    }

    float l_tot = 0.0f;
    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < FD_SPLITS; s++)
    {
        float ls = pBase[s * 258 + 257];
        if (ls > 0.0f)
        {
            float e = expf(pBase[s * 258 + 256] - m_tot);
            l_tot += ls * e;
            acc += pBase[s * 258 + d] * e;
        }
    }
    float gv = gateBase[(long long)h * gateStride + d];
    out[(long long)h * 256 + d] = (acc / l_tot) * sigmoidF(gv);
}

// FlashAttention-2 Prefill (sm_75 Tensor Core mma.sync.aligned.m16n8k8, Paged KV).
// Reads Q & gate directly from interleaved qf ([m, heads, 512]), writes f16 out16 ([m, heads, 256]).
// Grid = ((m + 31) / 32, heads), Block = 128 (4 warps: 2 row-groups x 2 D-halves).
// Zero global scores/probs allocation, works up to 300K+ context.
extern "C" __global__ void flash_attn_prefill(const float* __restrict__ qf,
                                              const __half* const* __restrict__ pagesK,
                                              const __half* const* __restrict__ pagesV,
                                              __half* __restrict__ out16,
                                              int pos, int m, int heads, int kvHeads, float scale)
{
    const int t0 = blockIdx.x * 32;
    const int h = blockIdx.y;
    const int kvh = h / (heads / kvHeads);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int rowGrp = warp >> 1;      // 0: tokens t0+0..15, 1: tokens t0+16..31
    const int colGrp = warp & 1;       // 0: dims 0..127, 1: dims 128..255
    const int groupID = lane >> 2;     // 0..7
    const int tid = lane & 3;          // 0..3

    __shared__ __half sKV[32 * 264];   // padded stride 264 -> bank-conflict-free ldmatrix
    __shared__ float sS[2 * 32 * 32];  // [colGrp][row=0..31][col=0..31]

    // Load Q into A-fragment registers (scaled once by `scale`)
    unsigned int qReg[16][2];
    const int r0 = t0 + rowGrp * 16 + groupID;
    const int r1 = r0 + 8;
    #pragma unroll
    for (int ks = 0; ks < 16; ks++)
    {
        int d = colGrp * 128 + ks * 8 + tid * 2;
        if (r0 < m)
        {
            float2 f0 = *reinterpret_cast<const float2*>(qf + ((long long)r0 * heads + h) * 512 + d);
            __half2 h0 = __floats2half2_rn(f0.x * scale, f0.y * scale);
            qReg[ks][0] = *reinterpret_cast<unsigned int*>(&h0);
        }
        else qReg[ks][0] = 0u;
        if (r1 < m)
        {
            float2 f1 = *reinterpret_cast<const float2*>(qf + ((long long)r1 * heads + h) * 512 + d);
            __half2 h1 = __floats2half2_rn(f1.x * scale, f1.y * scale);
            qReg[ks][1] = *reinterpret_cast<unsigned int*>(&h1);
        }
        else qReg[ks][1] = 0u;
    }

    float oReg[16][4];
    #pragma unroll
    for (int nd = 0; nd < 16; nd++)
        oReg[nd][0] = oReg[nd][1] = oReg[nd][2] = oReg[nd][3] = 0.0f;

    float m0 = -INF_F, l0 = 0.0f;
    float m1 = -INF_F, l1 = 0.0f;

    const int nCols = pos + m;
    int maxKV = pos + t0 + 31;
    if (maxKV >= nCols) maxKV = nCols - 1;
    const int lim0 = pos + r0;
    const int lim1 = pos + r1;

    for (int kvStart = 0; kvStart <= maxKV; kvStart += 32)
    {
        const int pageIdx = kvStart >> 8;
        const int pageOff = kvStart & 255;
        const __half* pK = pagesK[pageIdx] + ((long long)kvh * KV_PAGE + pageOff) * 256;
        const __half* pV = pagesV[pageIdx] + ((long long)kvh * KV_PAGE + pageOff) * 256;
        const int kvValid = min(32, nCols - kvStart);

        // 1. Load K_tile[32, 256] into sKV
        #pragma unroll
        for (int u = 0; u < 8; u++)
        {
            int idx = u * 128 + threadIdx.x;
            int kr = idx >> 5;
            int kc8 = (idx & 31) * 8;
            *reinterpret_cast<uint4*>(&sKV[kr * 264 + kc8]) =
                (kr < kvValid) ? *reinterpret_cast<const uint4*>(pK + kr * 256 + kc8) : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        // 2. S_partial = Q @ K^T (16 x 32 per warp, split across 2 D-halves)
        #pragma unroll
        for (int ns = 0; ns < 4; ns++)
        {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 16; ks++)
            {
                int kr = ns * 8 + (lane & 7);
                int kc = colGrp * 128 + ks * 8;
                unsigned int addr = (unsigned int)__cvta_generic_to_shared(&sKV[kr * 264 + kc]);
                unsigned int b0;
                asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];\n" : "=r"(b0) : "r"(addr));
                asm volatile(
                    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
                    : "+f"(s0), "+f"(s1), "+f"(s2), "+f"(s3)
                    : "r"(qReg[ks][0]), "r"(qReg[ks][1]), "r"(b0));
            }
            int sBase0 = colGrp * 1024 + (rowGrp * 16 + groupID) * 32 + ns * 8 + tid * 2;
            int sBase1 = sBase0 + 8 * 32;
            sS[sBase0]     = s0; sS[sBase0 + 1] = s1;
            sS[sBase1]     = s2; sS[sBase1 + 1] = s3;
        }
        __syncthreads();

        // 3. Issue V_tile[32, 256] loads into sKV while computing online softmax from sS
        uint4 vPrefetch[8];
        #pragma unroll
        for (int u = 0; u < 8; u++)
        {
            int idx = u * 128 + threadIdx.x;
            int vr = idx >> 5;
            int vc8 = (idx & 31) * 8;
            vPrefetch[u] = (vr < kvValid) ? *reinterpret_cast<const uint4*>(pV + vr * 256 + vc8) : make_uint4(0, 0, 0, 0);
        }

        float sv0[4], sv1[4], sv2[4], sv3[4];
        float tm0 = -INF_F, tm1 = -INF_F;
        const bool needMask = (kvStart + 31 > pos + t0 + rowGrp * 16) || (kvStart + 31 >= nCols);
        #pragma unroll
        for (int ns = 0; ns < 4; ns++)
        {
            int off0 = (rowGrp * 16 + groupID) * 32 + ns * 8 + tid * 2;
            int off1 = off0 + 8 * 32;
            float a0 = sS[off0] + sS[1024 + off0];
            float a1 = sS[off0 + 1] + sS[1024 + off0 + 1];
            float a2 = sS[off1] + sS[1024 + off1];
            float a3 = sS[off1 + 1] + sS[1024 + off1 + 1];
            if (needMask)
            {
                int c0 = kvStart + ns * 8 + tid * 2;
                int c1 = c0 + 1;
                if (c0 > lim0 || c0 >= nCols) a0 = -INF_F;
                if (c1 > lim0 || c1 >= nCols) a1 = -INF_F;
                if (c0 > lim1 || c0 >= nCols) a2 = -INF_F;
                if (c1 > lim1 || c1 >= nCols) a3 = -INF_F;
            }
            sv0[ns] = a0; sv1[ns] = a1; sv2[ns] = a2; sv3[ns] = a3;
            tm0 = fmaxf(tm0, fmaxf(a0, a1));
            tm1 = fmaxf(tm1, fmaxf(a2, a3));
        }

        // Row max across the 4 threads (tid = 0..3) owning the 32 columns
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

        float nm0 = fmaxf(m0, tm0);
        float nm1 = fmaxf(m1, tm1);
        float alpha0 = (m0 > -1e30f) ? expf(m0 - nm0) : 0.0f;
        float alpha1 = (m1 > -1e30f) ? expf(m1 - nm1) : 0.0f;

        float tl0 = 0.0f, tl1 = 0.0f;
        unsigned int pReg[4][2];
        #pragma unroll
        for (int ns = 0; ns < 4; ns++)
        {
            float p0 = (sv0[ns] > -1e30f) ? expf(sv0[ns] - nm0) : 0.0f;
            float p1 = (sv1[ns] > -1e30f) ? expf(sv1[ns] - nm0) : 0.0f;
            float p2 = (sv2[ns] > -1e30f) ? expf(sv2[ns] - nm1) : 0.0f;
            float p3 = (sv3[ns] > -1e30f) ? expf(sv3[ns] - nm1) : 0.0f;
            tl0 += p0 + p1;
            tl1 += p2 + p3;
            __half2 hp0 = __floats2half2_rn(p0, p1);
            __half2 hp1 = __floats2half2_rn(p2, p3);
            pReg[ns][0] = *reinterpret_cast<unsigned int*>(&hp0);
            pReg[ns][1] = *reinterpret_cast<unsigned int*>(&hp1);
        }

        tl0 += __shfl_xor_sync(0xffffffffu, tl0, 1);
        tl0 += __shfl_xor_sync(0xffffffffu, tl0, 2);
        tl1 += __shfl_xor_sync(0xffffffffu, tl1, 1);
        tl1 += __shfl_xor_sync(0xffffffffu, tl1, 2);

        l0 = l0 * alpha0 + tl0; m0 = nm0;
        l1 = l1 * alpha1 + tl1; m1 = nm1;

        #pragma unroll
        for (int nd = 0; nd < 16; nd++)
        {
            oReg[nd][0] *= alpha0; oReg[nd][1] *= alpha0;
            oReg[nd][2] *= alpha1; oReg[nd][3] *= alpha1;
        }

        // Write prefetched V_tile to sKV and sync
        #pragma unroll
        for (int u = 0; u < 8; u++)
        {
            int idx = u * 128 + threadIdx.x;
            int vr = idx >> 5;
            int vc8 = (idx & 31) * 8;
            *reinterpret_cast<uint4*>(&sKV[vr * 264 + vc8]) = vPrefetch[u];
        }
        __syncthreads();

        // 4. O += P @ V
        #pragma unroll
        for (int nd = 0; nd < 16; nd++)
        {
            #pragma unroll
            for (int ks = 0; ks < 4; ks++)
            {
                int vr = ks * 8 + (lane & 7);
                int vc = colGrp * 128 + nd * 8;
                unsigned int addr = (unsigned int)__cvta_generic_to_shared(&sKV[vr * 264 + vc]);
                unsigned int b0;
                asm volatile("ldmatrix.sync.aligned.m8n8.x1.trans.shared.b16 {%0}, [%1];\n" : "=r"(b0) : "r"(addr));
                asm volatile(
                    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
                    : "+f"(oReg[nd][0]), "+f"(oReg[nd][1]), "+f"(oReg[nd][2]), "+f"(oReg[nd][3])
                    : "r"(pReg[ks][0]), "r"(pReg[ks][1]), "r"(b0));
            }
        }
        __syncthreads();
    }

    // 5. Epilogue: O / l * sigmoid(gate) -> out16
    const float invL0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float invL1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    #pragma unroll
    for (int nd = 0; nd < 16; nd++)
    {
        int d = colGrp * 128 + nd * 8 + tid * 2;
        if (r0 < m)
        {
            long long gi = ((long long)r0 * heads + h) * 512 + 256 + d;
            float2 g0 = *reinterpret_cast<const float2*>(qf + gi);
            __half2 ho = __floats2half2_rn(oReg[nd][0] * invL0 * sigmoidF(g0.x),
                                           oReg[nd][1] * invL0 * sigmoidF(g0.y));
            *reinterpret_cast<__half2*>(out16 + ((long long)r0 * heads + h) * 256 + d) = ho;
        }
        if (r1 < m)
        {
            long long gi = ((long long)r1 * heads + h) * 512 + 256 + d;
            float2 g1 = *reinterpret_cast<const float2*>(qf + gi);
            __half2 ho = __floats2half2_rn(oReg[nd][2] * invL1 * sigmoidF(g1.x),
                                           oReg[nd][3] * invL1 * sigmoidF(g1.y));
            *reinterpret_cast<__half2*>(out16 + ((long long)r1 * heads + h) * 256 + d) = ho;
        }
    }
}

// ---- SwiGLU hidden: out = silu(g) * u (float4 vectorized when aligned) ----
extern "C" __global__ void silu_mul(const float* __restrict__ g, const float* __restrict__ u,
                                    float* __restrict__ out, __half* __restrict__ out16, long n)
{
    if ((n & 7) == 0 && out == nullptr && out16 != nullptr)
    {
        long long n8 = n >> 3;
        long long stride = (long long)gridDim.x * blockDim.x;
        for (long long i8 = (long long)blockIdx.x * blockDim.x + threadIdx.x; i8 < n8; i8 += stride)
        {
            long long i = i8 << 3;
            float4 g0 = *reinterpret_cast<const float4*>(g + i);
            float4 g1 = *reinterpret_cast<const float4*>(g + i + 4);
            float4 u0 = *reinterpret_cast<const float4*>(u + i);
            float4 u1 = *reinterpret_cast<const float4*>(u + i + 4);
            __half2 d[4];
            d[0] = __floats2half2_rn(siluF(g0.x) * u0.x, siluF(g0.y) * u0.y);
            d[1] = __floats2half2_rn(siluF(g0.z) * u0.z, siluF(g0.w) * u0.w);
            d[2] = __floats2half2_rn(siluF(g1.x) * u1.x, siluF(g1.y) * u1.y);
            d[3] = __floats2half2_rn(siluF(g1.z) * u1.z, siluF(g1.w) * u1.w);
            *reinterpret_cast<uint4*>(out16 + i) = *reinterpret_cast<const uint4*>(d);
        }
        return;
    }
    long stride = (long)gridDim.x * blockDim.x;
    for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < n; i += stride)
    {
        float v = siluF(g[i]) * u[i];
        if (out) out[i] = v;
        if (out16) out16[i] = __float2half_rn(v);
    }
}

// ---- W8A8 INT8 Prefill kernels (rescale int32 GEMM outputs + quantize int8 inputs inline) ----
extern "C" __global__ void rmsnorm_i8(const float* __restrict__ x, const float* __restrict__ w,
                                       float* __restrict__ out, __half* __restrict__ out16,
                                       int8_t* __restrict__ out8, float* __restrict__ xScale,
                                       int rows, int n, float eps)
{
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = x + (long long)row * n;
    float* orow = out ? out + (long long)row * n : nullptr;
    __half* o16 = out16 ? out16 + (long long)row * n : nullptr;
    int8_t* o8 = out8 + (long long)row * n;
    __shared__ float red[8];
    float acc = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { float v = xr[i]; acc += v * v; }
    acc = blockReduceSum<8>(acc, red);
    float inv = 1.0f / sqrtf(acc / (float)n + eps);
    float mx = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
    {
        float v = xr[i] * inv * w[i];
        if (orow) orow[i] = v;
        if (o16) o16[i] = __float2half_rn(v);
        mx = fmaxf(mx, fabsf(v));
    }
    mx = blockReduceMax<8>(mx, red);
    float invS = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    if (threadIdx.x == 0) xScale[row] = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        o8[i] = (int8_t)clamp_i8_fwd((xr[i] * inv * w[i]) * invS);
}

extern "C" __global__ void add_rmsnorm_i32_i8(float* __restrict__ x, const int* __restrict__ yI32,
                                            const float* __restrict__ yXScale, const float* __restrict__ yWScale,
                                            const float* __restrict__ w, float* __restrict__ out,
                                            __half* __restrict__ out16, int8_t* __restrict__ out8,
                                            float* __restrict__ xScale, int rows, int n, float eps)
{
    int row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float red[32];
    extern __shared__ float sx[];
    float* xr = x + (long long)row * n;
    const int* yr = yI32 + (long long)row * n;
    float* orow = out ? out + (long long)row * n : nullptr;
    __half* o16 = out16 ? out16 + (long long)row * n : nullptr;
    int8_t* o8 = out8 ? out8 + (long long)row * n : nullptr;
    float ys = yXScale[row];
    float acc = 0.0f;
    const int n4 = n >> 2;
    float4* x4 = (float4*)xr;
    const int4* y4 = (const int4*)yr;
    const float4* ws4 = (const float4*)yWScale;
    float4* s4 = (float4*)sx;
    for (int i = threadIdx.x; i < n4; i += blockDim.x)
    {
        float4 a = x4[i];
        int4 b = y4[i];
        float4 ws = ws4[i];
        float4 s;
        s.x = a.x + (float)b.x * ys * ws.x;
        s.y = a.y + (float)b.y * ys * ws.y;
        s.z = a.z + (float)b.z * ys * ws.z;
        s.w = a.w + (float)b.w * ys * ws.w;
        s4[i] = s;
        x4[i] = s;
        acc += s.x * s.x + s.y * s.y + s.z * s.z + s.w * s.w;
    }
    float inv = 1.0f / sqrtf(blockReduceSum<32>(acc, red) / (float)n + eps);
    const float4* w4 = (const float4*)w;
    float4* o4 = (float4*)orow;
    __half2* d2 = (__half2*)o16;
    float mx = 0.0f;
    for (int i = threadIdx.x; i < n4; i += blockDim.x)
    {
        float4 s = s4[i], wv = w4[i];
        float4 o;
        o.x = s.x * inv * wv.x; o.y = s.y * inv * wv.y;
        o.z = s.z * inv * wv.z; o.w = s.w * inv * wv.w;
        s4[i] = o;
        if (o4) o4[i] = o;
        if (d2) { d2[2 * i] = __floats2half2_rn(o.x, o.y); d2[2 * i + 1] = __floats2half2_rn(o.z, o.w); }
        if (o8) mx = fmaxf(mx, fmaxf(fmaxf(fabsf(o.x), fabsf(o.y)), fmaxf(fabsf(o.z), fabsf(o.w))));
    }
    if (o8)
    {
        mx = blockReduceMax<32>(mx, red);
        float invS = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
        if (threadIdx.x == 0) xScale[row] = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
        unsigned int* o8u = (unsigned int*)o8;
        for (int i = threadIdx.x; i < n4; i += blockDim.x)
        {
            float4 o = s4[i];
            unsigned int pk = (unsigned int)(clamp_i8_fwd(o.x * invS) & 0xFF)
                            | ((unsigned int)(clamp_i8_fwd(o.y * invS) & 0xFF) << 8)
                            | ((unsigned int)(clamp_i8_fwd(o.z * invS) & 0xFF) << 16)
                            | ((unsigned int)(clamp_i8_fwd(o.w * invS) & 0xFF) << 24);
            o8u[i] = pk;
        }
    }
}

extern "C" __global__ void silu_mul_i32_i8(const int* __restrict__ gI32, const int* __restrict__ uI32,
                                           const float* __restrict__ xScale,
                                           const float* __restrict__ wScaleG, const float* __restrict__ wScaleU,
                                           int8_t* __restrict__ out8, float* __restrict__ outScale,
                                           int m, int cols)
{
    int row = blockIdx.x;
    if (row >= m) return;
    __shared__ float red[8];
    extern __shared__ float sh[];
    float xs = xScale[row];
    const int4* g4 = reinterpret_cast<const int4*>(gI32 + (long long)row * cols);
    const int4* u4 = reinterpret_cast<const int4*>(uI32 + (long long)row * cols);
    const float4* wg4 = reinterpret_cast<const float4*>(wScaleG);
    const float4* wu4 = reinterpret_cast<const float4*>(wScaleU);
    float4* sh4 = reinterpret_cast<float4*>(sh);
    int n4 = cols >> 2;
    float mx = 0.0f;
    for (int i = threadIdx.x; i < n4; i += blockDim.x)
    {
        int4 gi = g4[i], ui = u4[i];
        float4 wg = wg4[i], wu = wu4[i];
        float4 v;
        v.x = siluF((float)gi.x * xs * wg.x) * ((float)ui.x * xs * wu.x);
        v.y = siluF((float)gi.y * xs * wg.y) * ((float)ui.y * xs * wu.y);
        v.z = siluF((float)gi.z * xs * wg.z) * ((float)ui.z * xs * wu.z);
        v.w = siluF((float)gi.w * xs * wg.w) * ((float)ui.w * xs * wu.w);
        sh4[i] = v;
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    mx = blockReduceMax<8>(mx, red);
    float invS = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    if (threadIdx.x == 0) outScale[row] = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
    unsigned int* d4 = reinterpret_cast<unsigned int*>(out8 + (long long)row * cols);
    for (int i = threadIdx.x; i < n4; i += blockDim.x)
    {
        float4 v = sh4[i];
        d4[i] = (unsigned int)(clamp_i8_fwd(v.x * invS) & 0xFF)
              | ((unsigned int)(clamp_i8_fwd(v.y * invS) & 0xFF) << 8)
              | ((unsigned int)(clamp_i8_fwd(v.z * invS) & 0xFF) << 16)
              | ((unsigned int)(clamp_i8_fwd(v.w * invS) & 0xFF) << 24);
    }
}

extern "C" __global__ void conv_step_i32(const int* __restrict__ qkvI32,
                                         const float* __restrict__ xScale, const float* __restrict__ wScale,
                                         const float* __restrict__ WT, float* __restrict__ ring,
                                         float* __restrict__ convOut, int chunkLen, int writeIdx0, int qkvDim)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= qkvDim) return;
    float ws = wScale[c];
    float wt0 = WT[c], wt1 = WT[qkvDim + c], wt2 = WT[2 * qkvDim + c], wt3 = WT[3 * qkvDim + c];
    int w1 = writeIdx0 + 1; if (w1 == 3) w1 = 0;
    int w2 = w1 + 1; if (w2 == 3) w2 = 0;
    float h0 = ring[(long long)writeIdx0 * qkvDim + c];
    float h1 = ring[(long long)w1 * qkvDim + c];
    float h2 = ring[(long long)w2 * qkvDim + c];
    const int* qrow = qkvI32 + c;
    float* orow = convOut + c;
    int t = 0;
    for (; t + 32 <= chunkLen; t += 32)
    {
        float cv[32];
        #pragma unroll
        for (int i = 0; i < 32; i++) cv[i] = (float)qrow[(long long)(t + i) * qkvDim] * (xScale[t + i] * ws);
        #pragma unroll
        for (int i = 0; i < 32; i++)
        {
            float acc = h0 * wt0 + h1 * wt1 + h2 * wt2 + cv[i] * wt3;
            orow[(long long)(t + i) * qkvDim] = siluF(acc);
            h0 = h1; h1 = h2; h2 = cv[i];
        }
    }
    for (; t < chunkLen; t++)
    {
        float cur = (float)qrow[(long long)t * qkvDim] * (xScale[t] * ws);
        float acc = h0 * wt0 + h1 * wt1 + h2 * wt2 + cur * wt3;
        orow[(long long)t * qkvDim] = siluF(acc);
        h0 = h1; h1 = h2; h2 = cur;
    }
    int w = (writeIdx0 + chunkLen) % 3;
    ring[(long long)w * qkvDim + c] = h0;
    int wa = w + 1; if (wa == 3) wa = 0;
    ring[(long long)wa * qkvDim + c] = h1;
    int wb = wa + 1; if (wb == 3) wb = 0;
    ring[(long long)wb * qkvDim + c] = h2;
}

extern "C" __global__ void qknorm_rope_strided_i32(const int* __restrict__ xI32,
                                                   const float* __restrict__ xScale, const float* __restrict__ wScale,
                                                   float* __restrict__ xOut, const float* __restrict__ normW,
                                                   const float* __restrict__ freqs, int posBase,
                                                   int chunkLen, int heads, int headDim, int headStride,
                                                   int ropeHalf, float eps)
{
    int row = blockIdx.x;
    int t = row / heads;
    int h = row - t * heads;
    int d = threadIdx.x;
    __shared__ float sh[256 + 8];
    float* red = sh + 256;

    float xs = xScale[t];
    long long idx = (long long)row * headStride + d;
    float xv = (float)xI32[idx] * xs * wScale[(long long)h * headStride + d];
    float ss = blockReduceSum<8>(xv * xv, red);
    float inv = 1.0f / sqrtf(ss / (float)headDim + eps);
    sh[d] = xv * inv * normW[d];
    __syncthreads();
    if (d < ropeHalf)
    {
        float a = sh[d], b = sh[d + ropeHalf];
        float theta = (float)(posBase + t) * freqs[d];
        float c = cosf(theta), s = sinf(theta);
        sh[d] = a * c - b * s;
        sh[d + ropeHalf] = a * s + b * c;
    }
    __syncthreads();
    xOut[idx] = sh[d];
    if (headStride == 2 * headDim)
    {
        long long gIdx = idx + headDim;
        xOut[gIdx] = (float)xI32[gIdx] * xs * wScale[(long long)h * headStride + headDim + d];
    }
}

extern "C" __global__ void kv_append_paged_i32(const float* __restrict__ k, const int* __restrict__ vI32,
                                               const float* __restrict__ xScale, const float* __restrict__ vWScale,
                                               __half* const* __restrict__ pagesK, __half* const* __restrict__ pagesV,
                                               int posBase, int chunkLen, int kvHeads, int headDim)
{
    long long total = (long long)chunkLen * kvHeads * headDim;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += stride)
    {
        int t = (int)(i / ((long long)kvHeads * headDim));
        int rem = (int)(i % ((long long)kvHeads * headDim));
        int kvh = rem / headDim;
        int d = rem % headDim;
        int p = posBase + t;
        int pageIdx = p >> 8;
        int inPage = p & 255;
        long long dst = ((long long)kvh * KV_PAGE + inPage) * headDim + d;
        long long src = (long long)t * kvHeads * headDim + rem;
        pagesK[pageIdx][dst] = __float2half_rn(k[src]);
        pagesV[pageIdx][dst] = __float2half_rn((float)vI32[src] * xScale[t] * vWScale[rem]);
    }
}

// ---- residual add: x += y ----
extern "C" __global__ void add_inplace(float* __restrict__ x, const float* __restrict__ y, long n)
{
    long stride = (long)gridDim.x * blockDim.x;
    for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < n; i += stride)
        x[i] += y[i];
}

// ---- greedy argmax (first max wins on ties) ----
extern "C" __global__ void argmax(const float* __restrict__ logits, int n, int* __restrict__ outIdx,
                                  float* __restrict__ outVal)
{
    __shared__ float sv[32];
    __shared__ int si[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    float bv = -INF_F; int bi = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        if (logits[i] > bv) { bv = logits[i]; bi = i; }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
    {
        float ov = __shfl_down_sync(0xffffffffu, bv, o);
        int oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
    __syncthreads();
    if (wid == 0)
    {
        int nw = (int)(blockDim.x >> 5);
        bv = (lane < nw) ? sv[lane] : -INF_F;
        bi = (lane < nw) ? si[lane] : 0x7fffffff;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1)
        {
            float ov = __shfl_down_sync(0xffffffffu, bv, o);
            int oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { *outVal = bv; *outIdx = bi; }
    }
}

// ============================================================================
// Dual-GPU Tensor Parallelism (TP=2) AllReduce + Fused Norm Kernels
// ============================================================================

__device__ __forceinline__ float4 ld_cv_f4(const float4* p)
{
    float4 r;
    asm volatile("ld.relaxed.sys.global.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
    return r;
}

__device__ __forceinline__ void tp2_barrier(volatile int* mySeq, const int* peerSeq, int target)
{
    __threadfence_system();
    asm volatile("st.release.sys.global.s32 [%0], %1;\n" :: "l"(mySeq), "r"(target));
    int v = 0;
    do {
        asm volatile("ld.acquire.sys.global.s32 %0, [%1];\n" : "=r"(v) : "l"(peerSeq));
    } while (v < target);
}

// Decode: AllReduce(_x) + RmsNormQ8 (slot 0 after sharded Embed)
extern "C" __global__ void tp2_allreduce_rmsnorm_q8(
    float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out,
    uint2* __restrict__ xqEo, uint2* __restrict__ xqSeq, float2* __restrict__ xmeta,
    float* __restrict__ hostBuf0, float* __restrict__ hostBuf1,
    volatile int* __restrict__ seq0, volatile int* __restrict__ seq1,
    const int* __restrict__ dEpoch, int rank, int slot, int n, float eps)
{
    __shared__ float red[8];
    __shared__ int qsh[8][32];
    extern __shared__ float sx[];
    const int n4 = n >> 2;
    float4* x4 = (float4*)x;
    float4* my4 = (float4*)((rank == 0 ? hostBuf0 : hostBuf1) + (long)slot * n);
    const float4* peer4 = (const float4*)((rank == 0 ? hostBuf1 : hostBuf0) + (long)slot * n);
    volatile int* mySeq = (rank == 0 ? seq0 : seq1) + (long)slot * 64;
    const int* peerSeq = (const int*)((rank == 0 ? seq1 : seq0) + (long)slot * 64);

    for (int i = threadIdx.x; i < n4; i += blockDim.x)
        my4[i] = x4[i];
    __syncthreads();
    if (threadIdx.x == 0)
        tp2_barrier(mySeq, peerSeq, *dEpoch);
    __syncthreads();

    float acc = 0.0f;
    float4* s4 = (float4*)sx;
    for (int i = threadIdx.x; i < n4; i += blockDim.x)
    {
        float4 a = x4[i], b = ld_cv_f4(peer4 + i);
        float4 s; s.x = a.x + b.x; s.y = a.y + b.y; s.z = a.z + b.z; s.w = a.w + b.w;
        x4[i] = s;
        s4[i] = s;
        acc += s.x * s.x + s.y * s.y + s.z * s.z + s.w * s.w;
    }
    float inv = 1.0f / sqrtf(blockReduceSum<8>(acc, red) / (float)n + eps);
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nB = n >> 5;
    for (int b = wid; b < nB; b += 8)
    {
        int idx = b * 32 + lane;
        float v = sx[idx] * inv * w[idx];
        if (out) out[idx] = v;
        float mx = fabsf(v);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        float dx = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
        float invq = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
        int q = __float2int_rn(v * invq);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        int qs = q;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) qs += __shfl_xor_sync(0xffffffffu, qs, o);
        if (lane == 0) xmeta[b] = make_float2(dx, dx * (float)qs);
        qsh[wid][lane] = q;
        __syncwarp();
        if (lane < 4)
        {
            int o = lane * 8;
            if (xqEo)
            {
                unsigned int eo0 = (unsigned int)(qsh[wid][o + 0] & 0xFF)
                                 | ((unsigned int)(qsh[wid][o + 2] & 0xFF) << 8)
                                 | ((unsigned int)(qsh[wid][o + 4] & 0xFF) << 16)
                                 | ((unsigned int)(qsh[wid][o + 6] & 0xFF) << 24);
                unsigned int eo1 = (unsigned int)(qsh[wid][o + 1] & 0xFF)
                                 | ((unsigned int)(qsh[wid][o + 3] & 0xFF) << 8)
                                 | ((unsigned int)(qsh[wid][o + 5] & 0xFF) << 16)
                                 | ((unsigned int)(qsh[wid][o + 7] & 0xFF) << 24);
                xqEo[b * 4 + lane] = make_uint2(eo0, eo1);
            }
            if (xqSeq)
            {
                unsigned int sq0 = (unsigned int)(qsh[wid][o + 0] & 0xFF)
                                 | ((unsigned int)(qsh[wid][o + 1] & 0xFF) << 8)
                                 | ((unsigned int)(qsh[wid][o + 2] & 0xFF) << 16)
                                 | ((unsigned int)(qsh[wid][o + 3] & 0xFF) << 24);
                unsigned int sq1 = (unsigned int)(qsh[wid][o + 4] & 0xFF)
                                 | ((unsigned int)(qsh[wid][o + 5] & 0xFF) << 8)
                                 | ((unsigned int)(qsh[wid][o + 6] & 0xFF) << 16)
                                 | ((unsigned int)(qsh[wid][o + 7] & 0xFF) << 24);
                xqSeq[b * 4 + lane] = make_uint2(sq0, sq1);
            }
        }
    }
}

extern "C" __global__ void tp2_allreduce_rmsnorm(
    float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out, __half* __restrict__ dOut,
    float* __restrict__ hostBuf0, float* __restrict__ hostBuf1,
    volatile int* __restrict__ seq0, volatile int* __restrict__ seq1,
    const int* __restrict__ dEpoch, int rank, int slot, int n, float eps)
{
    __shared__ float red[8];
    extern __shared__ float sx[];
    const int n4 = n >> 2;
    float4* x4 = (float4*)x;
    float4* my4 = (float4*)((rank == 0 ? hostBuf0 : hostBuf1) + (long)slot * n);
    const float4* peer4 = (const float4*)((rank == 0 ? hostBuf1 : hostBuf0) + (long)slot * n);
    volatile int* mySeq = (rank == 0 ? seq0 : seq1) + (long)slot * 64;
    const int* peerSeq = (const int*)((rank == 0 ? seq1 : seq0) + (long)slot * 64);

    for (int i = threadIdx.x; i < n4; i += blockDim.x)
        my4[i] = x4[i];
    __syncthreads();
    if (threadIdx.x == 0)
        tp2_barrier(mySeq, peerSeq, *dEpoch);
    __syncthreads();

    float acc = 0.0f;
    float4* s4 = (float4*)sx;
    for (int i = threadIdx.x; i < n4; i += blockDim.x)
    {
        float4 a = x4[i], b = ld_cv_f4(peer4 + i);
        float4 s; s.x = a.x + b.x; s.y = a.y + b.y; s.z = a.z + b.z; s.w = a.w + b.w;
        x4[i] = s;
        s4[i] = s;
        acc += s.x * s.x + s.y * s.y + s.z * s.z + s.w * s.w;
    }
    float inv = 1.0f / sqrtf(blockReduceSum<8>(acc, red) / (float)n + eps);
    const float4* w4 = (const float4*)w;
    float4* o4 = (float4*)out;
    __half2* d2 = (__half2*)dOut;
    for (int i = threadIdx.x; i < n4; i += blockDim.x)
    {
        float4 s = s4[i], wv = w4[i];
        float4 o; o.x = s.x * inv * wv.x; o.y = s.y * inv * wv.y; o.z = s.z * inv * wv.z; o.w = s.w * inv * wv.w;
        if (o4) o4[i] = o;
        if (d2) { d2[2 * i] = __floats2half2_rn(o.x, o.y); d2[2 * i + 1] = __floats2half2_rn(o.z, o.w); }
    }
}

// Decode: AllReduce(y) + Add(_x, y0+y1) + RmsNormQ8 (64 slots per token)
extern "C" __global__ void tp2_add_rmsnorm_q8(
    float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ w, float* __restrict__ out,
    uint2* __restrict__ xqEo, uint2* __restrict__ xqSeq, float2* __restrict__ xmeta,
    float* __restrict__ hostBuf0, float* __restrict__ hostBuf1,
    volatile int* __restrict__ seq0, volatile int* __restrict__ seq1,
    const int* __restrict__ dEpoch, int rank, int slot, int n, float eps)
{
    __shared__ float red[8];
    __shared__ int qsh[8][32];
    extern __shared__ float sx[];
    const int n4 = n >> 2;
    float4* x4 = (float4*)x;
    const float4* y4 = (const float4*)y;
    float4* my4 = (float4*)((rank == 0 ? hostBuf0 : hostBuf1) + (long)slot * n);
    const float4* peer4 = (const float4*)((rank == 0 ? hostBuf1 : hostBuf0) + (long)slot * n);
    volatile int* mySeq = (rank == 0 ? seq0 : seq1) + (long)slot * 64;
    const int* peerSeq = (const int*)((rank == 0 ? seq1 : seq0) + (long)slot * 64);

    for (int i = threadIdx.x; i < n4; i += blockDim.x)
        my4[i] = y4[i];
    __syncthreads();
    if (threadIdx.x == 0)
        tp2_barrier(mySeq, peerSeq, *dEpoch);
    __syncthreads();

    float acc = 0.0f;
    float4* s4 = (float4*)sx;
    for (int i = threadIdx.x; i < n4; i += blockDim.x)
    {
        float4 a = x4[i], b = y4[i], p = ld_cv_f4(peer4 + i);
        float4 s; s.x = a.x + b.x + p.x; s.y = a.y + b.y + p.y; s.z = a.z + b.z + p.z; s.w = a.w + b.w + p.w;
        s4[i] = s;
        x4[i] = s;
        acc += s.x * s.x + s.y * s.y + s.z * s.z + s.w * s.w;
    }
    float inv = 1.0f / sqrtf(blockReduceSum<8>(acc, red) / (float)n + eps);
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nB = n >> 5;
    for (int b = wid; b < nB; b += 8)
    {
        int idx = b * 32 + lane;
        float v = sx[idx] * inv * w[idx];
        if (out) out[idx] = v;
        float mx = fabsf(v);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        float dx = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
        float invq = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
        int q = __float2int_rn(v * invq);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        int qs = q;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) qs += __shfl_xor_sync(0xffffffffu, qs, o);
        if (lane == 0) xmeta[b] = make_float2(dx, dx * (float)qs);
        qsh[wid][lane] = q;
        __syncwarp();
        if (lane < 4)
        {
            int o = lane * 8;
            if (xqEo)
            {
                unsigned int eo0 = (unsigned int)(qsh[wid][o + 0] & 0xFF)
                                 | ((unsigned int)(qsh[wid][o + 2] & 0xFF) << 8)
                                 | ((unsigned int)(qsh[wid][o + 4] & 0xFF) << 16)
                                 | ((unsigned int)(qsh[wid][o + 6] & 0xFF) << 24);
                unsigned int eo1 = (unsigned int)(qsh[wid][o + 1] & 0xFF)
                                 | ((unsigned int)(qsh[wid][o + 3] & 0xFF) << 8)
                                 | ((unsigned int)(qsh[wid][o + 5] & 0xFF) << 16)
                                 | ((unsigned int)(qsh[wid][o + 7] & 0xFF) << 24);
                xqEo[b * 4 + lane] = make_uint2(eo0, eo1);
            }
            if (xqSeq)
            {
                unsigned int sq0 = (unsigned int)(qsh[wid][o + 0] & 0xFF)
                                 | ((unsigned int)(qsh[wid][o + 1] & 0xFF) << 8)
                                 | ((unsigned int)(qsh[wid][o + 2] & 0xFF) << 16)
                                 | ((unsigned int)(qsh[wid][o + 3] & 0xFF) << 24);
                unsigned int sq1 = (unsigned int)(qsh[wid][o + 4] & 0xFF)
                                 | ((unsigned int)(qsh[wid][o + 5] & 0xFF) << 8)
                                 | ((unsigned int)(qsh[wid][o + 6] & 0xFF) << 16)
                                 | ((unsigned int)(qsh[wid][o + 7] & 0xFF) << 24);
                xqSeq[b * 4 + lane] = make_uint2(sq0, sq1);
            }
        }
    }
}

extern "C" __global__ void tp2_add_rmsnorm(
    float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ w,
    float* __restrict__ out, __half* __restrict__ dOut,
    float* __restrict__ hostBuf0, float* __restrict__ hostBuf1,
    volatile int* __restrict__ seq0, volatile int* __restrict__ seq1,
    const int* __restrict__ dEpoch, int rank, int slot, int n, float eps)
{
    __shared__ float red[8];
    extern __shared__ float sx[];
    const int n4 = n >> 2;
    float4* x4 = (float4*)x;
    const float4* y4 = (const float4*)y;
    float4* my4 = (float4*)((rank == 0 ? hostBuf0 : hostBuf1) + (long)slot * n);
    const float4* peer4 = (const float4*)((rank == 0 ? hostBuf1 : hostBuf0) + (long)slot * n);
    volatile int* mySeq = (rank == 0 ? seq0 : seq1) + (long)slot * 64;
    const int* peerSeq = (const int*)((rank == 0 ? seq1 : seq0) + (long)slot * 64);

    for (int i = threadIdx.x; i < n4; i += blockDim.x)
        my4[i] = y4[i];
    __syncthreads();
    if (threadIdx.x == 0)
        tp2_barrier(mySeq, peerSeq, *dEpoch);
    __syncthreads();

    float acc = 0.0f;
    float4* s4 = (float4*)sx;
    for (int i = threadIdx.x; i < n4; i += blockDim.x)
    {
        float4 a = x4[i], b = y4[i], p = ld_cv_f4(peer4 + i);
        float4 s; s.x = a.x + b.x + p.x; s.y = a.y + b.y + p.y; s.z = a.z + b.z + p.z; s.w = a.w + b.w + p.w;
        s4[i] = s;
        x4[i] = s;
        acc += s.x * s.x + s.y * s.y + s.z * s.z + s.w * s.w;
    }
    float inv = 1.0f / sqrtf(blockReduceSum<8>(acc, red) / (float)n + eps);
    const float4* w4 = (const float4*)w;
    float4* o4 = (float4*)out;
    __half2* d2 = (__half2*)dOut;
    for (int i = threadIdx.x; i < n4; i += blockDim.x)
    {
        float4 s = s4[i], wv = w4[i];
        float4 o; o.x = s.x * inv * wv.x; o.y = s.y * inv * wv.y; o.z = s.z * inv * wv.z; o.w = s.w * inv * wv.w;
        if (o4) o4[i] = o;
        if (d2) { d2[2 * i] = __floats2half2_rn(o.x, o.y); d2[2 * i + 1] = __floats2half2_rn(o.z, o.w); }
    }
}

// Prefill TP=2 helpers
extern "C" __global__ void deq_i32_to_f16(const int* __restrict__ yI32,
                                          const float* __restrict__ yXScale,
                                          const float* __restrict__ yWScale,
                                          __half* __restrict__ out16, int rows, int n)
{
    int row = blockIdx.x;
    if (row >= rows) return;
    float ys = yXScale[row];
    const int4* y4 = (const int4*)(yI32 + (long long)row * n);
    const float4* ws4 = (const float4*)yWScale;
    __half2* o2 = (__half2*)(out16 + (long long)row * n);
    int n4 = n >> 2;
    for (int i = threadIdx.x; i < n4; i += blockDim.x)
    {
        int4 b = y4[i];
        float4 ws = ws4[i];
        o2[2 * i]     = __floats2half2_rn((float)b.x * ys * ws.x, (float)b.y * ys * ws.y);
        o2[2 * i + 1] = __floats2half2_rn((float)b.z * ys * ws.z, (float)b.w * ys * ws.w);
    }
}

extern "C" __global__ void tp2_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, long n)
{
    long n4 = n >> 2;
    const float4* s4 = (const float4*)src;
    uint2* d2 = (uint2*)dst;
    long stride = (long)gridDim.x * blockDim.x;
    for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < n4; i += stride)
    {
        float4 v = s4[i];
        __half2 h0 = __floats2half2_rn(v.x, v.y);
        __half2 h1 = __floats2half2_rn(v.z, v.w);
        d2[i] = make_uint2(*reinterpret_cast<unsigned int*>(&h0), *reinterpret_cast<unsigned int*>(&h1));
    }
}

extern "C" __global__ void tp2_pf_embed_add(float* __restrict__ x, const __half* __restrict__ peer16, long n)
{
    long n4 = n >> 2;
    float4* x4 = (float4*)x;
    const uint2* p2 = (const uint2*)peer16;
    long stride = (long)gridDim.x * blockDim.x;
    for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < n4; i += stride)
    {
        float4 a = x4[i];
        uint2 pv = p2[i];
        float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&pv.x));
        float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&pv.y));
        a.x += p0.x; a.y += p0.y; a.z += p1.x; a.w += p1.y;
        x4[i] = a;
    }
}

extern "C" __global__ void tp2_add_f16_rmsnorm_i8(
    float* __restrict__ x, const __half* __restrict__ yLocal16, const __half* __restrict__ yPeer16,
    const float* __restrict__ w, float* __restrict__ out, __half* __restrict__ out16,
    int8_t* __restrict__ out8, float* __restrict__ xScale, int rows, int n, float eps)
{
    int row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float red[32];
    extern __shared__ float sx[];
    float* xr = x + (long long)row * n;
    const uint2* yl = (const uint2*)(yLocal16 + (long long)row * n);
    const uint2* yp = (const uint2*)(yPeer16 + (long long)row * n);
    float* orow = out ? out + (long long)row * n : nullptr;
    __half* o16 = out16 ? out16 + (long long)row * n : nullptr;
    int8_t* o8 = out8 ? out8 + (long long)row * n : nullptr;
    float acc = 0.0f;
    const int n4 = n >> 2;
    float4* x4 = (float4*)xr;
    float4* s4 = (float4*)sx;
    for (int i = threadIdx.x; i < n4; i += blockDim.x)
    {
        float4 a = x4[i];
        uint2 l2 = yl[i], p2 = yp[i];
        float2 l0 = __half22float2(*reinterpret_cast<const __half2*>(&l2.x));
        float2 l1 = __half22float2(*reinterpret_cast<const __half2*>(&l2.y));
        float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&p2.x));
        float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&p2.y));
        float4 s;
        s.x = a.x + l0.x + p0.x;
        s.y = a.y + l0.y + p0.y;
        s.z = a.z + l1.x + p1.x;
        s.w = a.w + l1.y + p1.y;
        s4[i] = s;
        x4[i] = s;
        acc += s.x * s.x + s.y * s.y + s.z * s.z + s.w * s.w;
    }
    float inv = 1.0f / sqrtf(blockReduceSum<32>(acc, red) / (float)n + eps);
    const float4* w4 = (const float4*)w;
    float4* o4 = (float4*)orow;
    __half2* d2 = (__half2*)o16;
    float mx = 0.0f;
    for (int i = threadIdx.x; i < n4; i += blockDim.x)
    {
        float4 s = s4[i], wv = w4[i];
        float4 o;
        o.x = s.x * inv * wv.x; o.y = s.y * inv * wv.y;
        o.z = s.z * inv * wv.z; o.w = s.w * inv * wv.w;
        s4[i] = o;
        if (o4) o4[i] = o;
        if (d2) { d2[2 * i] = __floats2half2_rn(o.x, o.y); d2[2 * i + 1] = __floats2half2_rn(o.z, o.w); }
        if (o8) mx = fmaxf(mx, fmaxf(fmaxf(fabsf(o.x), fabsf(o.y)), fmaxf(fabsf(o.z), fabsf(o.w))));
    }
    if (o8)
    {
        mx = blockReduceMax<32>(mx, red);
        float invS = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
        if (threadIdx.x == 0) xScale[row] = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
        unsigned int* o8u = (unsigned int*)o8;
        for (int i = threadIdx.x; i < n4; i += blockDim.x)
        {
            float4 o = s4[i];
            unsigned int pk = (unsigned int)(clamp_i8_fwd(o.x * invS) & 0xFF)
                            | ((unsigned int)(clamp_i8_fwd(o.y * invS) & 0xFF) << 8)
                            | ((unsigned int)(clamp_i8_fwd(o.z * invS) & 0xFF) << 16)
                            | ((unsigned int)(clamp_i8_fwd(o.w * invS) & 0xFF) << 24);
            o8u[i] = pk;
        }
    }
}