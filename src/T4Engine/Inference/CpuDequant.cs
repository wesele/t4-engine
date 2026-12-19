using T4Engine.GGUF;
using T4Engine.Native;

namespace T4Engine.Inference;

/// <summary>
/// CPU reference dequantization — exact mirror of Kernels/dequant.cu qvalue_at
/// (ggml layouts, llama.cpp parity via TensorSharp CUDA + Metal backends).
/// Used to validate GPU dequant/GEMV kernels and as the host-side oracle.
/// </summary>
public static class CpuDequant
{
    public static long RowBytes(GgmlType type, int cols)
    {
        var (block, bytes) = GgmlTypeInfo.Of(type);
        return (long)cols / block * bytes;
    }

    public static readonly sbyte[] KValuesIq4Nl =
    {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };

    private static float U16(byte[] b, long off) => Native.Half.ToFloat((ushort)(b[off] | (b[off + 1] << 8)));
    private static float Bf16(byte[] b, long off) => BitConverter.Int32BitsToSingle(((int)(ushort)(b[off] | (b[off + 1] << 8))) << 16);

    /// <summary>Dequantize element `col` of the row starting at `rowStart` in the packed blob.</summary>
    public static float ValueAt(GgmlType type, byte[] blob, long rowStart, int col)
    {
        switch (type)
        {
            case GgmlType.F32:
                return BitConverter.ToSingle(blob, (int)(rowStart + (long)col * 4));
            case GgmlType.F16:
                return U16(blob, rowStart + (long)col * 2);
            case GgmlType.BF16:
                return Bf16(blob, rowStart + (long)col * 2);
            case GgmlType.Q4_0:
            {
                long b = rowStart + (long)(col / 32) * 18;
                float d = U16(blob, b);
                int lane = col & 31;
                byte packed = blob[b + 2 + (lane & 15)];
                int v = lane < 16 ? (packed & 0x0F) : (packed >> 4);
                return d * (v - 8);
            }
            case GgmlType.Q4_1:
            {
                long b = rowStart + (long)(col / 32) * 20;
                float d = U16(blob, b);
                float m = U16(blob, b + 2);
                int lane = col & 31;
                byte packed = blob[b + 4 + (lane & 15)];
                int v = lane < 16 ? (packed & 0x0F) : (packed >> 4);
                return d * v + m;
            }
            case GgmlType.Q5_0:
            {
                long b = rowStart + (long)(col / 32) * 22;
                float d = U16(blob, b);
                uint qh = (uint)(blob[b + 2] | (blob[b + 3] << 8) | (blob[b + 4] << 16) | (blob[b + 5] << 24));
                int lane = col & 31;
                byte packed = blob[b + 6 + (lane & 15)];
                int qhbit = (int)((qh >> lane) & 1);
                int v = (lane < 16 ? (packed & 0x0F) : (packed >> 4)) | (qhbit << 4);
                return d * (v - 16);
            }
            case GgmlType.Q5_1:
            {
                long b = rowStart + (long)(col / 32) * 24;
                float d = U16(blob, b);
                float m = U16(blob, b + 2);
                uint qh = (uint)(blob[b + 4] | (blob[b + 5] << 8) | (blob[b + 6] << 16) | (blob[b + 7] << 24));
                int lane = col & 31;
                byte packed = blob[b + 8 + (lane & 15)];
                int qhbit = (int)((qh >> lane) & 1);
                int v = (lane < 16 ? (packed & 0x0F) : (packed >> 4)) | (qhbit << 4);
                return d * v + m;
            }
            case GgmlType.Q8_0:
            {
                long b = rowStart + (long)(col / 32) * 34;
                float d = U16(blob, b);
                sbyte qs = (sbyte)blob[b + 2 + (col & 31)];
                return d * qs;
            }
            case GgmlType.Q4_K:
            {
                long b = rowStart + (long)(col / 256) * 144;
                int t = col & 255;
                float d = U16(blob, b);
                float dmin = U16(blob, b + 2);
                long scales = b + 4;
                long qs = b + 16;
                int pair = t / 64;
                int pos = t & 63;
                int isOdd = pos / 32;
                int j = pos & 31;
                int sub = pair * 2 + isOdd;
                int sc = GetScaleK4(blob, scales, sub);
                int m = GetMinK4(blob, scales, sub);
                byte packed = blob[qs + pair * 32 + j];
                int v = isOdd != 0 ? (packed >> 4) : (packed & 0x0F);
                return d * sc * v - dmin * m;
            }
            case GgmlType.Q5_K:
            {
                long b = rowStart + (long)(col / 256) * 176;
                int t = col & 255;
                float d = U16(blob, b);
                float dmin = U16(blob, b + 2);
                long scales = b + 4;
                long qh = b + 16;
                long qs = b + 48;
                int sub = t / 32;
                int pos = t & 31;
                int pair = sub / 2;
                int sc = GetScaleK4(blob, scales, sub);
                int m = GetMinK4(blob, scales, sub);
                byte packed = blob[qs + pair * 32 + pos];
                int bit = (blob[qh + pos] >> sub) & 1;
                int v = ((sub & 1) != 0 ? (packed >> 4) : (packed & 0x0F)) | (bit << 4);
                return d * sc * v - dmin * m;
            }
            case GgmlType.Q6_K:
            {
                long b = rowStart + (long)(col / 256) * 210;
                int t = col & 255;
                long ql = b;
                long qh = b + 128;
                long scales = b + 192;
                float d = U16(blob, b + 208);
                int halfIdx = t / 128;
                int pos = t & 127;
                long qlHalf = ql + halfIdx * 64;
                long qhHalf = qh + halfIdx * 32;
                long scHalf = scales + halfIdx * 8;
                int group = pos / 32;
                int l = pos & 31;
                int q;
                if (group == 0)
                    q = ((blob[qlHalf + l] & 0x0F) | (((blob[qhHalf + l] >> 0) & 3) << 4)) - 32;
                else if (group == 1)
                    q = ((blob[qlHalf + l + 32] & 0x0F) | (((blob[qhHalf + l] >> 2) & 3) << 4)) - 32;
                else if (group == 2)
                    q = ((blob[qlHalf + l] >> 4) | (((blob[qhHalf + l] >> 4) & 3) << 4)) - 32;
                else
                    q = ((blob[qlHalf + l + 32] >> 4) | (((blob[qhHalf + l] >> 6) & 3) << 4)) - 32;
                int isc = l / 16;
                sbyte sc = (sbyte)blob[scHalf + isc + group * 2];
                return d * sc * q;
            }
            case GgmlType.IQ4_NL:
            {
                long b = rowStart + (long)(col / 32) * 18;
                float d = U16(blob, b);
                int lane = col & 31;
                byte packed = blob[b + 2 + (lane & 15)];
                int idx = lane < 16 ? (packed & 0x0F) : (packed >> 4);
                return d * KValuesIq4Nl[idx];
            }
            case GgmlType.IQ4_XS:
            {
                long b = rowStart + (long)(col / 256) * 136;
                int t = col & 255;
                float d = U16(blob, b);
                ushort scalesH = (ushort)(blob[b + 2] | (blob[b + 3] << 8));
                int ib = t >> 5;
                int lane = t & 31;
                int ls = ((blob[b + 4 + (ib >> 1)] >> (4 * (ib & 1))) & 0x0F) | (((scalesH >> (2 * ib)) & 3) << 4);
                float dl = d * (ls - 32);
                byte packed = blob[b + 8 + ib * 16 + (lane & 15)];
                int idx = lane < 16 ? (packed & 0x0F) : (packed >> 4);
                return dl * KValuesIq4Nl[idx];
            }
            default:
                throw new NotSupportedException($"ggml type {type}");
        }
    }

    private static int GetScaleK4(byte[] s, long off, int index)
    {
        if (index < 4) return s[off + index] & 0x3F;
        return (s[off + index + 4] & 0x0F) | ((s[off + index - 4] >> 6) << 4);
    }

    private static int GetMinK4(byte[] s, long off, int index)
    {
        if (index < 4) return s[off + index + 4] & 0x3F;
        return (s[off + index + 4] >> 4) | ((s[off + index] >> 6) << 4);
    }

    /// <summary>Dequantize `count` rows starting at `row0` into dst (row-major, dst.Length = count*cols).</summary>
    public static void DequantRows(GgmlType type, byte[] blob, long row0, int count, int cols, float[] dst)
    {
        long rb = RowBytes(type, cols);
        for (int r = 0; r < count; r++)
        {
            long rs = row0 * rb + (long)r * rb;
            int o = r * cols;
            for (int c = 0; c < cols; c++)
                dst[o + c] = ValueAt(type, blob, rs, c);
        }
    }
}