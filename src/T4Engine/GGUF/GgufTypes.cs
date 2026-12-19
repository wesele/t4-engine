namespace T4Engine.GGUF;

public enum KvType : uint
{
    U8 = 0, I8 = 1, U16 = 2, I16 = 3, U32 = 4, I32 = 5,
    F32 = 6, Bool = 7, Str = 8, Array = 9, U64 = 10, I64 = 11, F64 = 12,
}

public enum GgmlType : uint
{
    F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8,
    Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14, Q8_K = 15,
    IQ4_NL = 20, IQ4_XS = 23, BF16 = 30,
}

public static class GgmlTypeInfo
{
    // (blockSize, bytesPerBlock)
    public static (int block, int bytes) Of(GgmlType t) => t switch
    {
        GgmlType.F32 => (1, 4),
        GgmlType.F16 or GgmlType.BF16 => (1, 2),
        GgmlType.Q4_0 => (32, 18),
        GgmlType.Q4_1 => (32, 20),
        GgmlType.Q5_0 => (32, 22),
        GgmlType.Q5_1 => (32, 24),
        GgmlType.Q8_0 => (32, 34),
        GgmlType.Q2_K => (256, 84),
        GgmlType.Q3_K => (256, 110),
        GgmlType.Q4_K => (256, 144),
        GgmlType.Q5_K => (256, 176),
        GgmlType.Q6_K => (256, 210),
        GgmlType.Q8_K => (256, 292),
        GgmlType.IQ4_NL => (32, 18),
        GgmlType.IQ4_XS => (256, 136),
        _ => throw new NotSupportedException($"ggml type {t}"),
    };

    public static long ByteCount(GgmlType t, long nElements)
    {
        var (block, bytes) = Of(t);
        return nElements * bytes / block;
    }
}

public sealed class GgufValue
{
    public KvType Type;
    public string Str;              // Type == Str (or element of Str array)
    public Array Items;             // Type == Array
    public object Scalar;           // scalar payloads

    public static GgufValue OfString(string s) => new() { Type = KvType.Str, Str = s };
}

public sealed class GgufTensor
{
    public required string Name;
    public GgmlType Type;
    public ulong[] FileDims = Array.Empty<ulong>();   // as stored in file (reversed vs conventional)
    public long[] Shape = Array.Empty<long>();       // conventional [rows, cols, ...]
    public long Elements;
    public long Bytes;
    public long DataOffset;                          // absolute offset in file bytes
    public int ShardIndex;                           // split GGUF shard index (0 for primary/single file)
}