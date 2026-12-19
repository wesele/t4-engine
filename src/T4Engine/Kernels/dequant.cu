// Dequantization kernels: ggml quant layouts -> f32 / f16.
// Layouts mirror ggml as implemented (and llama.cpp-parity-tested) in the
// TensorSharp CUDA + Metal backends (tensorsharp_kernels.cu qvalue_at,
// MlxNative.cs tensorsharp_dequant_q4k/q5k/q6k).
#include <cuda_fp16.h>

typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;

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
#define QT_IQ4_NL 20
#define QT_IQ4_XS 23
#define QT_BF16   30

__constant__ int8_t c_iq4nl[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

__device__ __forceinline__ unsigned int rd32(const uint8_t* p)
{
    return (unsigned int)p[0] | ((unsigned int)p[1] << 8) | ((unsigned int)p[2] << 16) | ((unsigned int)p[3] << 24);
}

__device__ __forceinline__ float h2f(__half h) { return __half2float(h); }
__device__ __forceinline__ float bf16_to_f(uint16_t u) { return __int_as_float(((int)u) << 16); }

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

// Dequantize a single element. `row` points at the start of the quantized row
// (packed, row-major); `col` is the element index within the row.
__device__ float qvalue_at(const uint8_t* row, int type, int col)
{
    if (type == QT_F32)
        return ((const float*)row)[col];
    if (type == QT_F16)
        return h2f(((const __half*)row)[col]);
    if (type == QT_BF16)
        return bf16_to_f(((const uint16_t*)row)[col]);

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

    if (type == QT_IQ4_NL)
    {
        const uint8_t* block = row + (col / 32) * 18;
        float d = h2f(*reinterpret_cast<const __half*>(block));
        int lane = col & 31;
        uint8_t packed = block[2 + (lane & 15)];
        int idx = lane < 16 ? (packed & 0x0F) : (packed >> 4);
        return d * (float)c_iq4nl[idx];
    }

    if (type == QT_IQ4_XS)
    {
        const uint8_t* block = row + (col / 256) * 136;
        int t = col & 255;
        float d = h2f(*reinterpret_cast<const __half*>(block));
        uint16_t scales_h = *reinterpret_cast<const uint16_t*>(block + 2);
        int ib = t >> 5;
        int lane = t & 31;
        int ls = ((block[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0x0F) | (((scales_h >> (2 * ib)) & 3) << 4);
        float dl = d * (float)(ls - 32);
        uint8_t packed = block[8 + ib * 16 + (lane & 15)];
        int idx = lane < 16 ? (packed & 0x0F) : (packed >> 4);
        return dl * (float)c_iq4nl[idx];
    }

    return 0.0f; // unsupported type
}

// Dequantize a packed [rows x cols] matrix (quantized or f32/f16) into f32.
extern "C" __global__ void dequant_f32(const uint8_t* __restrict__ src, float* __restrict__ dst,
                                       int type, int rows, int cols, long long rowBytes)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)rows * cols) return;
    int r = (int)(i / cols);
    int c = (int)(i - (long long)r * cols);
    dst[i] = qvalue_at(src + (long long)r * rowBytes, type, c);
}

// Same, into f16 (for prefill scratch feeding cuBLAS HGEMM).
extern "C" __global__ void dequant_f16(const uint8_t* __restrict__ src, __half* __restrict__ dst,
                                       int type, int rows, int cols, long long rowBytes)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)rows * cols) return;
    int r = (int)(i / cols);
    int c = (int)(i - (long long)r * cols);
    dst[i] = __float2half(qvalue_at(src + (long long)r * rowBytes, type, c));
}