using System.Diagnostics;
using T4Engine.GGUF;
using T4Engine.Native;

namespace T4Engine.Inference;

public sealed class TensorView
{
    public required string Name;
    public GgmlType Type;
    public long[] Shape = Array.Empty<long>();   // conventional [rows, cols, ...]
    public long Elements;
    public long Bytes;
    public int ExpertCount = 1;                  // >1 for 3D MoE tensors [ExpertCount, Rows, Cols]
    public int Rows;
    public int Cols;
    public long RowBytes;
    public long ExpertBytes => (long)Rows * RowBytes;
    public long DevOffset;                       // offset of tensor data within WeightStore.Base (compact-region tensors)
    public IntPtr Dev;                           // absolute device pointer (Base + DevOffset), or PQ for repacked tensors

    // ---- plane-repacked fast path (see Kernels/gemv.cu) ----
    // PlaneMode: 0 = original layout on device; 1 = Q4_0, 2 = Q4_1, 3 = Q5_K,
    // 4 = Q6_K (int8 planes), 5 = Q6_K (two-plane: 4-bit low + 2-bit high).
    public int PlaneMode;
    public IntPtr PQ;                            // nibble plane (Q4_0/Q4_1: cols/2 B per row) or int8 plane (Q5_K/Q6_K: cols B per row)
    public IntPtr PSC;                           // float scale plane
    public long PlaneQBytes;                     // size of PQ
    public long PlaneSCBytes;                    // size of PSC

    // ---- per-row W8A8 INT8 scales (computed on demand / at Engine init) ----
    public IntPtr WScale;                        // [Rows] f32: maxAbs / 127
    public IntPtr WInvScale;                     // [Rows] f32: 127 / maxAbs

    // ---- optional lossless interleaved INT8 repack for Qwen4 hcUp [H, 4, 256] ----
    public IntPtr HcUpI8Q;                       // uint4[H, 2, 32]
    public IntPtr HcUpI8SC;                      // __half2[H, 32]

    public TensorView SubRows(string subName, int startRow, int numRows)
    {
        if (PlaneMode != 0 || ExpertCount != 1)
            throw new InvalidOperationException($"SubRows unsupported on {Name} (PlaneMode={PlaneMode}, ExpertCount={ExpertCount})");
        return new TensorView
        {
            Name = subName,
            Type = Type,
            Shape = new long[] { numRows, Cols },
            Elements = (long)numRows * Cols,
            Bytes = (long)numRows * RowBytes,
            ExpertCount = 1,
            Rows = numRows,
            Cols = Cols,
            RowBytes = RowBytes,
            DevOffset = DevOffset >= 0 ? DevOffset + (long)startRow * RowBytes : -1,
            Dev = Cuda.Ptr(Dev, (long)startRow * RowBytes),
            WScale = WScale != IntPtr.Zero ? Cuda.Ptr(WScale, (long)startRow * 4) : IntPtr.Zero,
            WInvScale = WInvScale != IntPtr.Zero ? Cuda.Ptr(WInvScale, (long)startRow * 4) : IntPtr.Zero,
        };
    }
}

/// <summary>
/// Uploads GGUF tensor data to the device. Quantized tensors that have a plane
/// repack (Q4_0/Q4_1/Q5_K, and the tied Q6_K embedding) are streamed through a
/// temporary buffer, repacked on-GPU into coalesced planes, and their original
/// bytes are freed — keeping steady-state device memory ~3.0 GB instead of 5.6 GB.
/// All other tensors (F32 norms, Q8_0 projections, conv1d) are packed into one
/// compact region.
/// </summary>
public sealed class WeightStore
{
    public Cuda Cuda;
    public GgufFile Gguf;
    public IntPtr Base;
    public long RegionBytes;
    private readonly Dictionary<string, TensorView> _byName = new(StringComparer.Ordinal);

    public IReadOnlyDictionary<string, TensorView> ByName => _byName;
    public long TotalBytes { get; private set; }
    public long PlaneBytes { get; private set; }

    public TensorView Get(string name) =>
        _byName.TryGetValue(name, out var v) ? v : throw new KeyNotFoundException($"tensor {name} not found");

    public bool TryGet(string name, out TensorView v) => _byName.TryGetValue(name, out v);

    /// <summary>Read a tensor's raw bytes from the host file (CPU oracle use).</summary>
    public byte[] ReadHost(string name)
    {
        var t = Gguf.Tensor(name);
        return Gguf.ReadTensor(t);
    }

    /// <summary>True if this tensor gets the plane-repack fast path.</summary>
    static bool Repackable(GgufTensor t, int cols, bool isQwen4)
    {
        if (t.Shape.Length == 3) return false;
        switch (t.Type)
        {
            case GgmlType.Q4_0:
            case GgmlType.Q4_1:
                return cols % 32 == 0;
            case GgmlType.Q5_K:
                return false;   // native gemv_native_q5_k reads 0.6875 B/elem vs 1.25 for the int8 plane
            case GgmlType.Q6_K:
                return cols % 256 == 0;
            case GgmlType.Q8_0:
                return isQwen4 && cols % 32 == 0 && Environment.GetEnvironmentVariable("T4_Q8_2P") != "0";
            default:
                return false;
        }
    }

    static bool IsHostOnly(GgufTensor t)
        => t.Name == "per_layer_token_embd.weight";

    static (int experts, int rows, int cols) DimsOf(GgufTensor t)
    {
        if (t.Shape.Length == 3)
            return ((int)t.Shape[0], (int)t.Shape[1], (int)t.Shape[2]);
        int cols = t.Shape.Length > 0 ? (int)t.Shape[^1] : 1;
        int rows = t.Shape.Length > 1 ? (int)t.Shape[0] : 1;
        return (1, rows, cols);
    }

    // Scale planes: Q4_0/Q4_1/Q6_K use __half (2 B) — Q4_0/Q4_1 copies are lossless,
    // Q6_K pre-multiplied scales round to half (~2e-4 rel, within parity).
    // Q5_K keeps float32 scales: its dequant subtracts dmin*m, and rounding both
    // scales to half amplifies cancellation error past parity (2e-2 rel measured).
    static (long qBytes, long scBytes, int mode) PlaneSizes(GgmlType type, long rows, long cols)
    {
        switch (type)
        {
            case GgmlType.Q4_0:
                return (rows * cols / 2, rows * (cols / 32) * 2, 1);
            case GgmlType.Q4_1:
                return (rows * cols / 2, rows * (cols / 32) * 4, 2);
            case GgmlType.Q5_K:
                return (rows * cols, rows * (cols / 32) * 8, 3);
            case GgmlType.Q6_K:
                // T4_Q6K_2P=1 -> mode 5: two-plane (4-bit low + 2-bit high + half scales)
                // = 0.875 B/elem vs 1.125 for the int8 plane (mode 4). Only token_embd is
                // Q6_K (tied lm_head); the byte cut is ~159 MB/token of DRAM traffic.
                if (Environment.GetEnvironmentVariable("T4_Q6K_2P") != "0")
                    return (rows * cols * 3 / 4, rows * (cols / 16) * 2, 5);
                return (rows * cols, rows * (cols / 16) * 2, 4);
            case GgmlType.Q8_0:
                return (rows * cols, rows * (cols / 32) * 2, 6);
            default:
                throw new InvalidOperationException($"no plane layout for {type}");
        }
    }

    public static WeightStore Upload(Cuda cuda, GgufFile gguf, GpuKernels kernels, Action<string> log = null)
    {
        var sw = Stopwatch.StartNew();
        var ws = new WeightStore { Cuda = cuda, Gguf = gguf };

        bool isQwen4 = gguf.GetString("general.architecture") == "qwen4exp";

        // ---- classify ----
        var compact = new List<(GgufTensor t, int experts, int rows, int cols)>();
        var repack = new List<(GgufTensor t, int experts, int rows, int cols)>();
        foreach (var t in gguf.Tensors)
        {
            if (IsHostOnly(t)) continue;
            var (experts, rows, cols) = DimsOf(t);
            if (Repackable(t, cols, isQwen4)) repack.Add((t, experts, rows, cols));
            else compact.Add((t, experts, rows, cols));
        }

        // ---- compact region: pack all non-repacked tensors ----
        long region = 0;
        var compactOffsets = new long[compact.Count];
        for (int i = 0; i < compact.Count; i++)
        {
            compactOffsets[i] = region;
            region += (compact[i].t.Bytes + 31) & ~31L;
        }
        ws.RegionBytes = region;
        ws.Base = cuda.Alloc(Math.Max(region, 32));
        log?.Invoke($"allocated compact region {region:N0} bytes ({compact.Count} tensors)");

        const int chunk = 64 << 20;
        var buf = new byte[chunk];
        for (int i = 0; i < compact.Count; i++)
        {
            var (t, experts, rows, cols) = compact[i];
            long rb = CpuDequant.RowBytes(t.Type, cols);
            var v = new TensorView
            {
                Name = t.Name,
                Type = t.Type,
                Shape = t.Shape,
                Elements = t.Elements,
                Bytes = t.Bytes,
                ExpertCount = experts,
                Rows = rows,
                Cols = cols,
                RowBytes = rb,
                DevOffset = compactOffsets[i],
            };
            v.Dev = Cuda.Ptr(ws.Base, v.DevOffset);
            ws._byName[t.Name] = v;
            // stream this tensor's bytes (chunked into the compact region)
            long remaining = t.Bytes;
            long srcOff = t.DataOffset;
            long dstOff = 0;
            while (remaining > 0)
            {
                int n = (int)Math.Min(chunk, remaining);
                gguf.ReadAt(t.ShardIndex, srcOff, buf, n);
                cuda.HtoD(Cuda.Ptr(v.Dev, dstOff), buf, n);
                srcOff += n; remaining -= n; dstOff += n;
            }
        }
        log?.Invoke($"uploaded {region:N0} compact bytes in {sw.ElapsedMilliseconds} ms");

        // ---- repack tensors: stream -> repack on GPU -> free temp ----
        foreach (var (t, experts, rows, cols) in repack)
        {
            long rb = CpuDequant.RowBytes(t.Type, cols);
            var (qBytes, scBytes, mode) = PlaneSizes(t.Type, rows, cols);
            IntPtr pq = cuda.Alloc(qBytes);
            IntPtr psc = cuda.Alloc(scBytes);
            IntPtr tmp = cuda.Alloc(t.Bytes);

            long remaining = t.Bytes;
            long srcOff = t.DataOffset;
            long dstOff = 0;
            while (remaining > 0)
            {
                int n = (int)Math.Min(chunk, remaining);
                gguf.ReadAt(t.ShardIndex, srcOff, buf, n);
                cuda.HtoD(Cuda.Ptr(tmp, dstOff), buf, n);
                srcOff += n; remaining -= n; dstOff += n;
            }

            switch (t.Type)
            {
                case GgmlType.Q4_0: kernels.RepackQ4_0(tmp, pq, psc, rows, cols, rb); break;
                case GgmlType.Q4_1: kernels.RepackQ4_1(tmp, pq, psc, rows, cols, rb); break;
                case GgmlType.Q5_K: kernels.RepackQ5Ki8(tmp, pq, psc, rows, cols, rb); break;
                case GgmlType.Q6_K:
                    if (mode == 5) kernels.RepackQ6K2P(tmp, pq, psc, rows, cols, rb);
                    else kernels.RepackQ6Ki8(tmp, pq, psc, rows, cols, rb);
                    break;
                case GgmlType.Q8_0:
                    kernels.RepackQ8_0_2P(tmp, pq, psc, rows, cols, rb);
                    break;
            }
            cuda.Sync();
            cuda.Free(tmp);

            var v = new TensorView
            {
                Name = t.Name,
                Type = t.Type,
                Shape = t.Shape,
                Elements = t.Elements,
                Bytes = t.Bytes,
                ExpertCount = experts,
                Rows = rows,
                Cols = cols,
                RowBytes = rb,
                DevOffset = -1,
                Dev = pq,
                PlaneMode = mode,
                PQ = pq,
                PSC = psc,
                PlaneQBytes = qBytes,
                PlaneSCBytes = scBytes,
            };
            ws._byName[t.Name] = v;
            ws.PlaneBytes += qBytes + scBytes;
        }

        ws.TotalBytes = compact.Sum(x => x.t.Bytes) + repack.Sum(x => x.t.Bytes);
        log?.Invoke($"{ws._byName.Count} tensors registered, {ws.TotalBytes:N0} logical bytes, {ws.PlaneBytes:N0} plane bytes, {sw.ElapsedMilliseconds} ms");
        return ws;
    }

    enum ShardKind
    {
        Replicated, RowSplit, ColSplit, QkvHeadSplit, VHeadRowSplit, VHeadColSplit, VHeadVecSplit,
        QkvZHeadSplit, VHeadBetaAlphaSplit, ExpertRowSplit, ExpertColSplit
    }

    static ShardKind ClassifyShard(string name, bool isQwen4)
    {
        if (name == "token_embd.weight" || name == "output.weight") return ShardKind.RowSplit;
        if (name.EndsWith(".attn_q.weight", StringComparison.Ordinal) ||
            name.EndsWith(".attn_k.weight", StringComparison.Ordinal) ||
            name.EndsWith(".attn_v.weight", StringComparison.Ordinal) ||
            name.EndsWith(".ffn_gate.weight", StringComparison.Ordinal) ||
            name.EndsWith(".ffn_up.weight", StringComparison.Ordinal) ||
            name.EndsWith(".ffn_gate_shexp.weight", StringComparison.Ordinal) ||
            name.EndsWith(".ffn_up_shexp.weight", StringComparison.Ordinal))
            return ShardKind.RowSplit;
        if (name.EndsWith(".attn_qkv_gate.weight", StringComparison.Ordinal))
            return ShardKind.QkvZHeadSplit;
        if (name.EndsWith(".ssm_beta_alpha.weight", StringComparison.Ordinal))
            return ShardKind.VHeadBetaAlphaSplit;
        if (name.EndsWith(".attn_gate.weight", StringComparison.Ordinal) ||
            name.EndsWith(".ssm_alpha.weight", StringComparison.Ordinal) ||
            name.EndsWith(".ssm_beta.weight", StringComparison.Ordinal))
            return ShardKind.VHeadRowSplit;
        if (name.EndsWith(".ssm_a", StringComparison.Ordinal) ||
            name.EndsWith(".ssm_dt.bias", StringComparison.Ordinal))
            return ShardKind.VHeadVecSplit;
        if (name.EndsWith(".attn_qkv.weight", StringComparison.Ordinal) ||
            name.EndsWith(".ssm_conv1d.weight", StringComparison.Ordinal))
            return ShardKind.QkvHeadSplit;
        if (name.EndsWith(".ssm_out.weight", StringComparison.Ordinal))
            return ShardKind.VHeadColSplit;
        if (name.EndsWith(".attn_output.weight", StringComparison.Ordinal) ||
            name.EndsWith(".ffn_down.weight", StringComparison.Ordinal) ||
            name.EndsWith(".ffn_down_shexp.weight", StringComparison.Ordinal))
            return ShardKind.ColSplit;
        if (isQwen4 && (name.EndsWith(".ffn_gate_exps.weight", StringComparison.Ordinal) ||
                        name.EndsWith(".ffn_up_exps.weight", StringComparison.Ordinal)))
            return ShardKind.ExpertRowSplit;
        if (isQwen4 && name.EndsWith(".ffn_down_exps.weight", StringComparison.Ordinal))
            return ShardKind.ExpertColSplit;
        return ShardKind.Replicated;
    }

    public static WeightStore UploadSharded(Cuda cuda, GgufFile gguf, GpuKernels kernels, int rank, int tpSize, EngineConfig fullCfg, Action<string> log = null)
    {
        if (tpSize != 2) throw new NotSupportedException($"only tpSize=2 supported (got {tpSize})");
        cuda.BindContext();
        var sw = Stopwatch.StartNew();
        var ws = new WeightStore { Cuda = cuda, Gguf = gguf };

        int qkDim = fullCfg.NumKHeads * fullCfg.HeadKDim;
        int vDim = fullCfg.NumVHeads * fullCfg.HeadVDim;

        var compact = new List<(GgufTensor t, int experts, int rows, int cols, long rb, long bytes, ShardKind kind, int origRows, int origCols, long origRb)>();
        var repack = new List<(GgufTensor t, int experts, int rows, int cols, long rb, long bytes, ShardKind kind, int origRows, int origCols, long origRb)>();

        foreach (var t in gguf.Tensors)
        {
            if (IsHostOnly(t)) continue;
            var (experts, origRows, origCols) = DimsOf(t);
            long origRb = CpuDequant.RowBytes(t.Type, origCols);
            var kind = ClassifyShard(t.Name, fullCfg.IsQwen4);

            int rows = origRows, cols = origCols;
            switch (kind)
            {
                case ShardKind.RowSplit:
                case ShardKind.QkvHeadSplit:
                case ShardKind.VHeadRowSplit:
                case ShardKind.QkvZHeadSplit:
                case ShardKind.VHeadBetaAlphaSplit:
                case ShardKind.ExpertRowSplit:
                    rows = origRows / 2;
                    break;
                case ShardKind.ColSplit:
                case ShardKind.VHeadColSplit:
                case ShardKind.VHeadVecSplit:
                case ShardKind.ExpertColSplit:
                    cols = origCols / 2;
                    break;
            }
            long rb = CpuDequant.RowBytes(t.Type, cols);
            long bytes = (long)experts * rows * rb;
            var entry = (t, experts, rows, cols, rb, bytes, kind, origRows, origCols, origRb);
            if (Repackable(t, cols, fullCfg.IsQwen4)) repack.Add(entry);
            else compact.Add(entry);
        }

        void UploadSliceToDev(IntPtr dstDev, (GgufTensor t, int experts, int rows, int cols, long rb, long bytes, ShardKind kind, int origRows, int origCols, long origRb) e, byte[] chunkBuf)
        {
            var (t, experts, rows, cols, rb, bytes, kind, origRows, origCols, origRb) = e;
            void StreamRange(long srcOffset, long dstOffset, long len)
            {
                long rem = len;
                long s = srcOffset, d = dstOffset;
                while (rem > 0)
                {
                    int n = (int)Math.Min(chunkBuf.Length, rem);
                    gguf.ReadAt(t.ShardIndex, s, chunkBuf, n);
                    cuda.HtoD(Cuda.Ptr(dstDev, d), chunkBuf, n);
                    s += n; rem -= n; d += n;
                }
            }

            switch (kind)
            {
                case ShardKind.Replicated:
                    StreamRange(t.DataOffset, 0, bytes);
                    break;
                case ShardKind.RowSplit:
                    StreamRange(t.DataOffset + (long)rank * rows * origRb, 0, bytes);
                    break;
                case ShardKind.VHeadRowSplit:
                {
                    int qRows = rows / 2;
                    long segBytes = (long)qRows * origRb;
                    long src0 = t.DataOffset + (long)rank * qRows * origRb;
                    long src1 = t.DataOffset + (long)(origRows / 2 + rank * qRows) * origRb;
                    StreamRange(src0, 0, segBytes);
                    StreamRange(src1, segBytes, segBytes);
                    break;
                }
                case ShardKind.VHeadBetaAlphaSplit:
                {
                    // origRows = 2 * numVHeads (beta[0..31], alpha[32..63])
                    int qRows = rows / 4; // 8 per quarter
                    long segBytes = (long)qRows * origRb;
                    int nv = origRows / 2;
                    long b0 = t.DataOffset + (long)rank * qRows * origRb;
                    long b1 = t.DataOffset + (long)(nv / 2 + rank * qRows) * origRb;
                    long a0 = t.DataOffset + (long)(nv + rank * qRows) * origRb;
                    long a1 = t.DataOffset + (long)(nv + nv / 2 + rank * qRows) * origRb;
                    StreamRange(b0, 0, segBytes);
                    StreamRange(b1, segBytes, segBytes);
                    StreamRange(a0, 2 * segBytes, segBytes);
                    StreamRange(a1, 3 * segBytes, segBytes);
                    break;
                }
                case ShardKind.VHeadVecSplit:
                {
                    int qCols = cols / 2;
                    long segBytes = bytes / 2;
                    long elemBytes = bytes / cols;
                    long src0 = t.DataOffset + (long)rank * qCols * elemBytes;
                    long src1 = t.DataOffset + (long)(origCols / 2 + rank * qCols) * elemBytes;
                    StreamRange(src0, 0, segBytes);
                    StreamRange(src1, segBytes, segBytes);
                    break;
                }
                case ShardKind.QkvHeadSplit:
                {
                    int qkHalf = qkDim / 2, vQuarter = vDim / 4;
                    long qSrc = t.DataOffset + (long)rank * qkHalf * origRb;
                    long kSrc = t.DataOffset + (long)(qkDim + rank * qkHalf) * origRb;
                    long vSrc0 = t.DataOffset + (long)(2 * qkDim + rank * vQuarter) * origRb;
                    long vSrc1 = t.DataOffset + (long)(2 * qkDim + vDim / 2 + rank * vQuarter) * origRb;
                    long qBytes = (long)qkHalf * origRb;
                    long vQBytes = (long)vQuarter * origRb;
                    StreamRange(qSrc, 0, qBytes);
                    StreamRange(kSrc, qBytes, qBytes);
                    StreamRange(vSrc0, 2 * qBytes, vQBytes);
                    StreamRange(vSrc1, 2 * qBytes + vQBytes, vQBytes);
                    break;
                }
                case ShardKind.QkvZHeadSplit:
                {
                    // [Q(qkDim) | K(qkDim) | V(vDim) | Z(vDim)] -> [Q_loc | K_loc | V_loc | Z_loc]
                    int qkHalf = qkDim / 2, vQuarter = vDim / 4;
                    long qSrc = t.DataOffset + (long)rank * qkHalf * origRb;
                    long kSrc = t.DataOffset + (long)(qkDim + rank * qkHalf) * origRb;
                    long vSrc0 = t.DataOffset + (long)(2 * qkDim + rank * vQuarter) * origRb;
                    long vSrc1 = t.DataOffset + (long)(2 * qkDim + vDim / 2 + rank * vQuarter) * origRb;
                    long zSrc0 = t.DataOffset + (long)(2 * qkDim + vDim + rank * vQuarter) * origRb;
                    long zSrc1 = t.DataOffset + (long)(2 * qkDim + vDim + vDim / 2 + rank * vQuarter) * origRb;
                    long qBytes = (long)qkHalf * origRb;
                    long vQBytes = (long)vQuarter * origRb;
                    StreamRange(qSrc, 0, qBytes);
                    StreamRange(kSrc, qBytes, qBytes);
                    StreamRange(vSrc0, 2 * qBytes, vQBytes);
                    StreamRange(vSrc1, 2 * qBytes + vQBytes, vQBytes);
                    StreamRange(zSrc0, 2 * qBytes + 2 * vQBytes, vQBytes);
                    StreamRange(zSrc1, 2 * qBytes + 3 * vQBytes, vQBytes);
                    break;
                }
                case ShardKind.ColSplit:
                {
                    var full = gguf.ReadTensor(t);
                    var sharded = new byte[bytes];
                    long colByteOff = (long)rank * rb;
                    for (int r = 0; r < rows; r++)
                        Buffer.BlockCopy(full, (int)(r * origRb + colByteOff), sharded, (int)(r * rb), (int)rb);
                    cuda.HtoD(dstDev, sharded, bytes);
                    break;
                }
                case ShardKind.VHeadColSplit:
                {
                    var full = gguf.ReadTensor(t);
                    var sharded = new byte[bytes];
                    long segBytes = rb / 2;
                    long off0 = (long)rank * segBytes;
                    long off1 = (long)(origRb / 2 + rank * segBytes);
                    for (int r = 0; r < rows; r++)
                    {
                        Buffer.BlockCopy(full, (int)(r * origRb + off0), sharded, (int)(r * rb), (int)segBytes);
                        Buffer.BlockCopy(full, (int)(r * origRb + off1), sharded, (int)(r * rb + segBytes), (int)segBytes);
                    }
                    cuda.HtoD(dstDev, sharded, bytes);
                    break;
                }
                case ShardKind.ExpertRowSplit:
                {
                    // [experts, origRows, cols] -> [experts, rows, cols]
                    long origExpBytes = (long)origRows * origRb;
                    long shExpBytes = (long)rows * rb;
                    var sharded = new byte[bytes];
                    var oneExp = new byte[shExpBytes];
                    for (int ex = 0; ex < experts; ex++)
                    {
                        long srcOff = t.DataOffset + (long)ex * origExpBytes + (long)rank * shExpBytes;
                        gguf.ReadAt(t.ShardIndex, srcOff, oneExp, (int)shExpBytes);
                        Buffer.BlockCopy(oneExp, 0, sharded, (int)(ex * shExpBytes), (int)shExpBytes);
                    }
                    cuda.HtoD(dstDev, sharded, bytes);
                    break;
                }
                case ShardKind.ExpertColSplit:
                {
                    // [experts, rows, origCols] -> [experts, rows, cols]
                    long origExpBytes = (long)origRows * origRb;
                    long shExpBytes = (long)rows * rb;
                    var oneExp = new byte[origExpBytes];
                    var sharded = new byte[bytes];
                    long colByteOff = (long)rank * rb;
                    for (int ex = 0; ex < experts; ex++)
                    {
                        gguf.ReadAt(t.ShardIndex, t.DataOffset + (long)ex * origExpBytes, oneExp, (int)origExpBytes);
                        long dstBase = (long)ex * shExpBytes;
                        for (int r = 0; r < rows; r++)
                            Buffer.BlockCopy(oneExp, (int)(r * origRb + colByteOff), sharded, (int)(dstBase + r * rb), (int)rb);
                    }
                    cuda.HtoD(dstDev, sharded, bytes);
                    break;
                }
            }
        }

        // ---- compact region ----
        long region = 0;
        var compactOffsets = new long[compact.Count];
        for (int i = 0; i < compact.Count; i++)
        {
            compactOffsets[i] = region;
            region += (compact[i].bytes + 31) & ~31L;
        }
        ws.RegionBytes = region;
        ws.Base = cuda.Alloc(Math.Max(region, 32));

        const int chunk = 64 << 20;
        var buf = new byte[chunk];
        for (int i = 0; i < compact.Count; i++)
        {
            var e = compact[i];
            long[] shape = e.t.Shape.Length == 3
                ? new long[] { e.experts, e.rows, e.cols }
                : e.t.Shape.Length > 1 ? new long[] { e.rows, e.cols } : new long[] { e.cols };
            var v = new TensorView
            {
                Name = e.t.Name,
                Type = e.t.Type,
                Shape = shape,
                Elements = (long)e.experts * e.rows * e.cols,
                Bytes = e.bytes,
                ExpertCount = e.experts,
                Rows = e.rows,
                Cols = e.cols,
                RowBytes = e.rb,
                DevOffset = compactOffsets[i],
            };
            v.Dev = Cuda.Ptr(ws.Base, v.DevOffset);
            ws._byName[e.t.Name] = v;
            UploadSliceToDev(v.Dev, e, buf);
        }

        // ---- repack tensors ----
        foreach (var e in repack)
        {
            var (qBytes, scBytes, mode) = PlaneSizes(e.t.Type, e.rows, e.cols);
            IntPtr pq = cuda.Alloc(qBytes);
            IntPtr psc = cuda.Alloc(scBytes);
            IntPtr tmp = cuda.Alloc(e.bytes);
            UploadSliceToDev(tmp, e, buf);

            switch (e.t.Type)
            {
                case GgmlType.Q4_0: kernels.RepackQ4_0(tmp, pq, psc, e.rows, e.cols, e.rb); break;
                case GgmlType.Q4_1: kernels.RepackQ4_1(tmp, pq, psc, e.rows, e.cols, e.rb); break;
                case GgmlType.Q5_K: kernels.RepackQ5Ki8(tmp, pq, psc, e.rows, e.cols, e.rb); break;
                case GgmlType.Q6_K:
                    if (mode == 5) kernels.RepackQ6K2P(tmp, pq, psc, e.rows, e.cols, e.rb);
                    else kernels.RepackQ6Ki8(tmp, pq, psc, e.rows, e.cols, e.rb);
                    break;
                case GgmlType.Q8_0:
                    kernels.RepackQ8_0_2P(tmp, pq, psc, e.rows, e.cols, e.rb);
                    break;
            }
            cuda.Sync();
            cuda.Free(tmp);

            var v = new TensorView
            {
                Name = e.t.Name,
                Type = e.t.Type,
                Shape = e.t.Shape.Length > 1 ? new long[] { e.rows, e.cols } : new long[] { e.cols },
                Elements = (long)e.rows * e.cols,
                Bytes = e.bytes,
                ExpertCount = 1,
                Rows = e.rows,
                Cols = e.cols,
                RowBytes = e.rb,
                DevOffset = -1,
                Dev = pq,
                PlaneMode = mode,
                PQ = pq,
                PSC = psc,
                PlaneQBytes = qBytes,
                PlaneSCBytes = scBytes,
            };
            ws._byName[e.t.Name] = v;
            ws.PlaneBytes += qBytes + scBytes;
        }

        ws.TotalBytes = compact.Sum(e => e.bytes) + repack.Sum(e => e.bytes);
        log?.Invoke($"[tp rank {rank}] {ws._byName.Count} tensors, {ws.TotalBytes:N0} logical bytes, {ws.PlaneBytes:N0} plane bytes, {sw.ElapsedMilliseconds} ms");
        return ws;
    }
}