using System.Text;
using System.Text.RegularExpressions;

namespace T4Engine.GGUF;

public sealed class GgufFile : IDisposable
{
    private FileStream _fs;
    private readonly List<FileStream> _shards = new();
    public byte[] Meta;
    public long FileSize;
    public uint Version;
    public int Alignment = 32;
    public long DataOffset;
    private readonly Dictionary<string, GgufValue> _kv = new(StringComparer.Ordinal);
    private GgufTensor[] _tensors;
    private Dictionary<string, GgufTensor> _tensorMap;

    public static GgufFile Open(string path)
    {
        var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20);
        var f = new GgufFile { _fs = fs };
        f._shards.Add(fs);
        var primaryTensors = f.LoadMeta(fs, shardIndex: 0, mergeKv: true);

        var allTensors = new List<GgufTensor>(primaryTensors);
        uint splitCount = f.GetU32("split.count");
        uint splitNo = f.GetU32("split.no");
        if (splitCount > 1)
        {
            if (splitNo != 0)
                throw new InvalidDataException($"please pass the first GGUF shard (split.no=0), got split.no={splitNo}");
            var m = Regex.Match(path, @"^(.*-)(\d{5})-of-(\d{5})(\.gguf)$", RegexOptions.IgnoreCase);
            if (!m.Success)
                throw new InvalidDataException($"split.count={splitCount} but filename '{path}' does not match '*-00001-of-{splitCount:D5}.gguf'");
            for (int s = 1; s < splitCount; s++)
            {
                string shardPath = $"{m.Groups[1].Value}{s + 1:D5}-of-{splitCount:D5}{m.Groups[4].Value}";
                if (!File.Exists(shardPath))
                    throw new FileNotFoundException($"missing GGUF shard {shardPath}", shardPath);
                var sfs = new FileStream(shardPath, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20);
                f._shards.Add(sfs);
                var st = f.LoadMeta(sfs, shardIndex: s, mergeKv: false);
                allTensors.AddRange(st);
            }
        }

        f._tensors = allTensors.ToArray();
        f._tensorMap = new Dictionary<string, GgufTensor>(f._tensors.Length, StringComparer.Ordinal);
        foreach (var t in f._tensors) f._tensorMap[t.Name] = t;
        f.Meta = null; // free 64 MB prefix buffer once parsed
        return f;
    }

    private GgufTensor[] LoadMeta(FileStream fs, int shardIndex, bool mergeKv)
    {
        const long prefix = 64L << 20;
        long want = Math.Min(prefix, fs.Length);
        var buf = new byte[want];
        long got = 0;
        while (got < want)
        {
            int n = fs.Read(buf, (int)got, (int)(want - got));
            if (n <= 0) break;
            got += n;
        }
        if (shardIndex == 0)
        {
            Meta = buf;
            FileSize = fs.Length;
        }
        return Parse(buf, (int)got, fs.Length, shardIndex, mergeKv);
    }

    private struct R
    {
        public byte[] Buf;
        public int Len;
        public long Pos;
        public R(byte[] buf, int len) { Buf = buf; Len = len; Pos = 0; }
        private void Need(int n) { if (Pos + n > Len) throw new InvalidDataException("metadata section exceeded buffer"); }
        public byte U8 { get { Need(1); return Buf[Pos++]; } }
        public ushort U16 { get { Need(2); ushort v = (ushort)(Buf[Pos] | (Buf[Pos + 1] << 8)); Pos += 2; return v; } }
        public uint U32 { get { Need(4); uint v = (uint)(U16 | (U16 << 16)); return v; } }
        public ulong U64 { get { uint lo = U32, hi = U32; return (ulong)lo | ((ulong)hi << 32); } }
        public float F32 { get { Need(4); int off = (int)Pos; Pos += 4; return BitConverter.ToSingle(Buf, off); } }
        public double F64 { get { Need(8); int off = (int)Pos; Pos += 8; return BitConverter.ToDouble(Buf, off); } }
        public string Str()
        {
            ulong n = U64;
            Need((int)n);
            var s = Encoding.UTF8.GetString(Buf, (int)Pos, (int)n);
            Pos += (int)n;
            return s;
        }
    }

    private GgufTensor[] Parse(byte[] metaBuf, int metaLen, long fileSize, int shardIndex, bool mergeKv)
    {
        var r = new R(metaBuf, metaLen);
        uint magic = r.U32;
        if (magic != 0x46554747) throw new InvalidDataException("bad GGUF magic");
        uint ver = r.U32;
        if (ver != 3 && ver != 2) throw new InvalidDataException($"unsupported version {ver}");
        if (shardIndex == 0) Version = ver;
        ulong tensorCount = r.U64;
        ulong kvCount = r.U64;
        long kc = (long)kvCount, tc = (long)tensorCount;

        int align = 32;
        for (long i = 0; i < kc; i++)
        {
            string key = r.Str();
            var type = (KvType)r.U32;
            var val = ReadValue(ref r, type);
            if (mergeKv) _kv[key] = val;
            if (key == "general.alignment" && val.Scalar is uint a) align = checked((int)a);
        }

        if (align == 0 || (align & (align - 1)) != 0)
            throw new InvalidDataException($"invalid alignment {align}");
        if (shardIndex == 0) Alignment = align;

        var tensors = new GgufTensor[tc];
        for (long i = 0; i < tc; i++)
        {
            var t = new GgufTensor { Name = r.Str(), ShardIndex = shardIndex };
            uint nDims = r.U32;
            t.FileDims = new ulong[nDims];
            for (int d = 0; d < nDims; d++) t.FileDims[d] = r.U64;
            t.Type = (GgmlType)r.U32;
            long off = (long)r.U64;
            t.Elements = 1;
            for (int d = 0; d < nDims; d++) t.Elements = checked(t.Elements * (long)t.FileDims[d]);
            t.Shape = new long[nDims];
            for (int d = 0; d < nDims; d++) t.Shape[d] = (long)t.FileDims[nDims - 1 - d];
            t.DataOffset = off; // relative; absolute assigned after alignment known
            t.Bytes = GgmlTypeInfo.ByteCount(t.Type, t.Elements);
            tensors[i] = t;
        }

        long endPos = r.Pos;
        long padding = (endPos % align + align) % align;
        if (padding != 0) endPos += align - padding;
        long dataOff = endPos;
        if (shardIndex == 0) DataOffset = dataOff;
        foreach (var t in tensors) t.DataOffset += dataOff;
        ValidateTensorOffsets(tensors, dataOff, fileSize);
        return tensors;
    }

    private static GgufValue ReadValue(ref R r, KvType type)
    {
        switch (type)
        {
            case KvType.U8: return new GgufValue { Type = type, Scalar = r.U8 };
            case KvType.I8: return new GgufValue { Type = type, Scalar = (sbyte)r.U8 };
            case KvType.U16: return new GgufValue { Type = type, Scalar = r.U16 };
            case KvType.I16: return new GgufValue { Type = type, Scalar = (short)r.U16 };
            case KvType.U32: return new GgufValue { Type = type, Scalar = r.U32 };
            case KvType.I32: return new GgufValue { Type = type, Scalar = (int)r.U32 };
            case KvType.F32: return new GgufValue { Type = type, Scalar = r.F32 };
            case KvType.Bool: return new GgufValue { Type = type, Scalar = r.U8 != 0 };
            case KvType.U64: return new GgufValue { Type = type, Scalar = r.U64 };
            case KvType.I64: return new GgufValue { Type = type, Scalar = (long)r.U64 };
            case KvType.F64: return new GgufValue { Type = type, Scalar = r.F64 };
            case KvType.Str: return GgufValue.OfString(r.Str());
            case KvType.Array:
            {
                var elemType = (KvType)r.U32;
                long n = (long)r.U64;
                var v = new GgufValue { Type = type };
                switch (elemType)
                {
                    case KvType.Str:
                        var strs = new string[n];
                        for (long i = 0; i < n; i++) strs[i] = r.Str();
                        v.Items = strs;
                        break;
                    case KvType.U32:
                        var u32s = new uint[n];
                        for (long i = 0; i < n; i++) u32s[i] = r.U32;
                        v.Items = u32s;
                        break;
                    case KvType.I32:
                        var i32s = new int[n];
                        for (long i = 0; i < n; i++) i32s[i] = (int)r.U32;
                        v.Items = i32s;
                        break;
                    case KvType.F32:
                        var f32s = new float[n];
                        for (long i = 0; i < n; i++) f32s[i] = r.F32;
                        v.Items = f32s;
                        break;
                    case KvType.U64:
                        var u64s = new ulong[n];
                        for (long i = 0; i < n; i++) u64s[i] = r.U64;
                        v.Items = u64s;
                        break;
                    case KvType.I64:
                        var i64s = new long[n];
                        for (long i = 0; i < n; i++) i64s[i] = (long)r.U64;
                        v.Items = i64s;
                        break;
                    case KvType.Bool:
                        var bools = new bool[n];
                        for (long i = 0; i < n; i++) bools[i] = r.U8 != 0;
                        v.Items = bools;
                        break;
                    default:
                        throw new NotSupportedException($"array element type {elemType}");
                }
                return v;
            }
            default:
                throw new NotSupportedException($"kv type {type}");
        }
    }

    private static void ValidateTensorOffsets(GgufTensor[] tensors, long dataOffset, long fileSize)
    {
        long max = 0;
        foreach (var t in tensors)
        {
            long end = t.DataOffset - dataOffset + t.Bytes;
            if (end > max) max = end;
        }
        if (dataOffset + max > fileSize)
            throw new InvalidDataException($"tensor data exceeds file size (need {dataOffset + max}, have {fileSize})");
    }

    public IEnumerable<string> Keys => _kv.Keys;
    public GgufValue Get(string key) => _kv.TryGetValue(key, out var v) ? v : null;
    public string GetString(string key) => Get(key)?.Str;
    public uint GetU32(string key) => Get(key)?.Scalar switch
    {
        uint u => u,
        ushort u16 => u16,
        byte u8 => u8,
        int i when i >= 0 => (uint)i,
        ulong u64 when u64 <= uint.MaxValue => (uint)u64,
        _ => 0u,
    };
    public int GetI32(string key) => Get(key)?.Scalar is int i ? i : 0;
    public float GetF32(string key) => Get(key)?.Scalar is float f ? f : 0f;
    public double GetF64(string key) => Get(key)?.Scalar is double d ? d : 0;
    public bool GetBool(string key) => Get(key)?.Scalar is true;
    public string[] GetStringArray(string key) => Get(key)?.Items as string[];
    public uint[] GetU32Array(string key) => Get(key)?.Items as uint[];
    public int[] GetI32Array(string key) => Get(key)?.Items as int[];
    public float[] GetF32Array(string key) => Get(key)?.Items as float[];
    public ulong[] GetU64Array(string key) => Get(key)?.Items as ulong[];
    public bool[] GetBoolArray(string key) => Get(key)?.Items as bool[];

    public IReadOnlyList<GgufTensor> Tensors => _tensors;
    public GgufTensor Tensor(string name) =>
        _tensorMap.TryGetValue(name, out var t) ? t : throw new KeyNotFoundException($"tensor {name} not found");
    public bool HasTensor(string name) => _tensorMap.ContainsKey(name);

    public string ShardPath(int shardIndex) => _shards[shardIndex].Name;

    public void ReadTensorChunk(GgufTensor t, byte[] buf, long offset, int count)
    {
        var fs = _shards[t.ShardIndex];
        lock (fs)
        {
            fs.Seek(t.DataOffset + offset, SeekOrigin.Begin);
            int got = 0;
            while (got < count)
            {
                int n = fs.Read(buf, got, count - got);
                if (n <= 0) throw new EndOfStreamException($"tensor {t.Name} truncated");
                got += n;
            }
        }
    }

    /// <summary>Read `count` bytes from an absolute file offset into buf.</summary>
    public void ReadAt(long offset, byte[] buf, int count) => ReadAt(0, offset, buf, count);

    public void ReadAt(int shardIndex, long offset, byte[] buf, int count)
    {
        var fs = _shards[shardIndex];
        lock (fs)
        {
            fs.Seek(offset, SeekOrigin.Begin);
            int got = 0;
            while (got < count)
            {
                int n = fs.Read(buf, got, count - got);
                if (n <= 0) throw new EndOfStreamException($"read at 0x{offset:X} truncated");
                got += n;
            }
        }
    }

    public byte[] ReadTensor(GgufTensor t)
    {
        var b = new byte[t.Bytes];
        ReadTensorChunk(t, b, 0, b.Length);
        return b;
    }

    public void Dispose()
    {
        Meta = null;
        foreach (var s in _shards) s.Dispose();
        _shards.Clear();
    }
}