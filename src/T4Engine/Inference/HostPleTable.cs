#nullable enable
using System.Diagnostics;
using System.IO.MemoryMappedFiles;
using System.Runtime.InteropServices;
using T4Engine.GGUF;

namespace T4Engine.Inference;

/// <summary>
/// Host-RAM n-gram Per-Layer Embedding (PLE) table for qwen4exp
/// (per_layer_token_embd.weight, IQ4_NL [160003584 x 128] = 11.52 GB).
/// Computes the exact 3-gram XOR hash row indices and gathers/dequantizes
/// 16 x 128 = 2048 floats per token on CPU.
/// </summary>
public sealed unsafe class HostPleTable : IDisposable
{
    public readonly int NgramSize;
    public readonly int HeadsPerNgram;
    public readonly int NumHeads;
    public readonly int HeadDim;
    public readonly int TotalDim;
    public readonly int PleEosTokenId;
    public readonly int PleConvKernel;
    public readonly int PleLayer;
    public readonly ulong[] Multipliers;
    public readonly uint[] HeadOffsets;
    public readonly uint[] HeadVocabSizes;
    public readonly long TotalRows;
    public readonly long RowBytes;

    private readonly MemoryMappedFile? _mmf;
    private readonly MemoryMappedViewAccessor? _acc;
    private readonly byte* _basePtr;
    private readonly IntPtr _ownedMem;

    private static readonly float[] Fp16Lut = BuildFp16Lut();
    private static readonly float[] Iq4NlLut = BuildIq4NlLut();

    static float[] BuildFp16Lut()
    {
        var t = new float[65536];
        for (int i = 0; i < 65536; i++)
            t[i] = Native.Half.ToFloat((ushort)i);
        return t;
    }

    static float[] BuildIq4NlLut()
    {
        var t = new float[16];
        for (int i = 0; i < 16; i++)
            t[i] = CpuDequant.KValuesIq4Nl[i];
        return t;
    }

    private HostPleTable(
        GgufFile gguf,
        GgufTensor tensor,
        bool preload,
        Action<string>? log)
    {
        var pleLayers = gguf.GetU32Array("qwen4exp.ple.layers")
            ?? throw new InvalidDataException("qwen4exp.ple.layers missing");
        if (pleLayers.Length != 1)
            throw new NotSupportedException($"only 1 PLE layer supported, got {pleLayers.Length}");
        PleLayer = checked((int)pleLayers[0]);

        NgramSize = checked((int)gguf.GetU32("qwen4exp.ple.ngram_size"));
        HeadsPerNgram = checked((int)gguf.GetU32("qwen4exp.ple.heads_per_ngram"));
        NumHeads = (NgramSize - 1) * HeadsPerNgram;
        HeadDim = checked((int)gguf.GetU32("qwen4exp.embedding_length_per_layer_input"));
        TotalDim = NumHeads * HeadDim;
        PleEosTokenId = checked((int)gguf.GetU32("qwen4exp.ple.eos_token_id"));
        PleConvKernel = checked((int)gguf.GetU32("qwen4exp.ple.conv_kernel"));

        Multipliers = gguf.GetU64Array("qwen4exp.ple.layer_multipliers")
            ?? throw new InvalidDataException("qwen4exp.ple.layer_multipliers missing");
        var offs = gguf.GetU64Array("qwen4exp.ple.head_offsets")
            ?? throw new InvalidDataException("qwen4exp.ple.head_offsets missing");
        var vocs = gguf.GetU64Array("qwen4exp.ple.head_vocab_sizes")
            ?? throw new InvalidDataException("qwen4exp.ple.head_vocab_sizes missing");

        HeadOffsets = new uint[NumHeads];
        HeadVocabSizes = new uint[NumHeads];
        for (int h = 0; h < NumHeads; h++)
        {
            HeadOffsets[h] = checked((uint)offs[h]);
            HeadVocabSizes[h] = checked((uint)vocs[h]);
        }

        if (tensor.Type != GgmlType.IQ4_NL)
            throw new NotSupportedException($"PLE table type {tensor.Type} not supported (expected IQ4_NL)");
        if ((int)tensor.Shape[^1] != HeadDim)
            throw new InvalidDataException($"PLE head dim mismatch: tensor={tensor.Shape[^1]} vs hparams={HeadDim}");

        TotalRows = tensor.Shape[0];
        RowBytes = CpuDequant.RowBytes(tensor.Type, HeadDim);

        string shardPath = gguf.ShardPath(tensor.ShardIndex);
        var sw = Stopwatch.StartNew();

        if (preload)
        {
            _ownedMem = (IntPtr)NativeMemory.Alloc((nuint)tensor.Bytes);
            _basePtr = (byte*)_ownedMem;
            using var fs = new FileStream(shardPath, FileMode.Open, FileAccess.Read, FileShare.Read, 4 << 20, FileOptions.SequentialScan);
            fs.Seek(tensor.DataOffset, SeekOrigin.Begin);
            long rem = tensor.Bytes;
            long dst = 0;
            const int chunk = 64 << 20;
            var tmp = new byte[chunk];
            while (rem > 0)
            {
                int n = (int)Math.Min(chunk, rem);
                int got = 0;
                while (got < n)
                {
                    int r = fs.Read(tmp, got, n - got);
                    if (r <= 0) throw new EndOfStreamException("PLE preload truncated");
                    got += r;
                }
                fixed (byte* pTmp = tmp)
                    Buffer.MemoryCopy(pTmp, _basePtr + dst, rem, n);
                dst += n;
                rem -= n;
            }
            log?.Invoke($"[ple] preloaded {tensor.Bytes / 1e9:F2} GB into host RAM in {sw.ElapsedMilliseconds} ms");
        }
        else
        {
            _mmf = MemoryMappedFile.CreateFromFile(shardPath, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
            _acc = _mmf.CreateViewAccessor(tensor.DataOffset, tensor.Bytes, MemoryMappedFileAccess.Read);
            byte* ptr = null;
            _acc.SafeMemoryMappedViewHandle.AcquirePointer(ref ptr);
            _basePtr = ptr + _acc.PointerOffset;
            log?.Invoke($"[ple] mmap'd {tensor.Bytes / 1e9:F2} GB ({TotalRows:N0} rows x {HeadDim}) in {sw.ElapsedMilliseconds} ms");
        }
    }

    public static HostPleTable? TryOpen(GgufFile gguf, bool preload, Action<string>? log = null)
    {
        if (!gguf.HasTensor("per_layer_token_embd.weight"))
            return null;
        return new HostPleTable(gguf, gguf.Tensor("per_layer_token_embd.weight"), preload, log);
    }

    /// <summary>
    /// Compute PLE row indices [batchCount * NumHeads] for tokens in `historyAndBatch[0 .. histCount + batchCount - 1]`,
    /// where the new tokens start at index `histCount`.
    /// </summary>
    public void ComputeRowIndices(ReadOnlySpan<int> historyAndBatch, int histCount, int batchCount, Span<int> outIndices)
    {
        int nGram = NgramSize;
        int perGram = HeadsPerNgram;
        int nHeads = NumHeads;
        int eos = PleEosTokenId;

        Span<long> ctx = stackalloc long[nGram];
        for (int i = 0; i < batchCount; i++)
        {
            int p = histCount + i;
            ctx[0] = historyAndBatch[p];
            bool cut = false;
            for (int s = 1; s < nGram; s++)
            {
                int prevTok = (cut || p - s < 0) ? -1 : historyAndBatch[p - s];
                if (prevTok < 0 || prevTok == eos)
                    cut = true;
                ctx[s] = cut ? eos : prevTok;
            }

            int rowBase = i * nHeads;
            for (int n = 2; n <= nGram; n++)
            {
                ulong mixed = unchecked((ulong)ctx[0] * Multipliers[0]);
                for (int j = 1; j < n; j++)
                    mixed ^= unchecked((ulong)ctx[j] * Multipliers[j]);

                int headBase = (n - 2) * perGram;
                for (int g = 0; g < perGram; g++)
                {
                    int h = headBase + g;
                    outIndices[rowBase + h] = (int)(mixed % HeadVocabSizes[h] + HeadOffsets[h]);
                }
            }
        }
    }

    /// <summary>Gather and dequantize `batchCount * NumHeads` IQ4_NL rows into `dst` ([batchCount, TotalDim] f32).</summary>
    public void GatherDequantF32(ReadOnlySpan<int> rowIndices, int batchCount, float* dst)
    {
        int nHeads = NumHeads;
        int headDim = HeadDim;
        long rowBytes = RowBytes;
        byte* basePtr = _basePtr;
        int blocksPerHead = headDim >> 5; // 128 / 32 = 4

        if (batchCount < 8)
        {
            for (int i = 0; i < batchCount; i++)
                DequantToken(basePtr, rowBytes, blocksPerHead, nHeads, headDim, rowIndices.Slice(i * nHeads, nHeads), dst + (long)i * nHeads * headDim);
            return;
        }

        int[] idxCopy = rowIndices.ToArray();
        Parallel.For(0, batchCount, i =>
        {
            DequantToken(basePtr, rowBytes, blocksPerHead, nHeads, headDim,
                idxCopy.AsSpan(i * nHeads, nHeads),
                dst + (long)i * nHeads * headDim);
        });
    }

    private static void DequantToken(
        byte* basePtr,
        long rowBytes,
        int blocksPerHead,
        int nHeads,
        int headDim,
        ReadOnlySpan<int> rows,
        float* outTok)
    {
        var fp16 = Fp16Lut;
        var iq = Iq4NlLut;
        for (int h = 0; h < nHeads; h++)
        {
            byte* rowPtr = basePtr + (long)rows[h] * rowBytes;
            float* outHead = outTok + h * headDim;
            for (int b = 0; b < blocksPerHead; b++)
            {
                byte* blk = rowPtr + b * 18;
                float d = fp16[*(ushort*)blk];
                byte* qs = blk + 2;
                float* ob = outHead + b * 32;
                for (int j = 0; j < 16; j++)
                {
                    byte p = qs[j];
                    ob[j] = d * iq[p & 0x0F];
                    ob[j + 16] = d * iq[p >> 4];
                }
            }
        }
    }

    public void Dispose()
    {
        if (_acc != null)
        {
            _acc.SafeMemoryMappedViewHandle.ReleasePointer();
            _acc.Dispose();
        }
        _mmf?.Dispose();
        if (_ownedMem != IntPtr.Zero)
            NativeMemory.Free((void*)_ownedMem);
    }
}
