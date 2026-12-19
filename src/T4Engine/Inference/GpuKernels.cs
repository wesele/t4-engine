using System.Reflection;
using System.Runtime.InteropServices;
using T4Engine.GGUF;
using T4Engine.Native;

namespace T4Engine.Inference;

/// <summary>
/// NVRTC-compiled kernel set (embedded .cu sources) with typed launch wrappers.
/// </summary>
public sealed class GpuKernels
{
    public Cuda Cuda;
    IntPtr _deqMod, _gemvMod, _fwdMod, _gemmMod, _gdnMod;
    IntPtr _deqF32, _deqF16;
    IntPtr[] _gemvByType = new IntPtr[16];   // index = GgmlType code
    readonly Dictionary<string, IntPtr> _gemvByName = new();
    IntPtr _fRmsnorm, _fEmbed, _fConvT, _fConvStep, _fGdnStep, _fDeint,
           _fQkNormRope, _fKvAppend, _fAttnFwd, _fSiluMul, _fAdd, _fArgmax;
    IntPtr _fAttnSoftmaxMask, _fGateMulF16, _fGdnNorm, _fGdnAb, _fGdnAb4, _fGdnAb4p, _fGdnStep2, _fGdnWdeq;
    IntPtr _fGdnAbDeqF16, _fGdnAbAct, _fGdnChunkWy, _fGdnChunkScan;
    IntPtr _fQkNormRopeStrided, _fKvAppendPaged, _fFlashDecodeSplit, _fFlashDecodeReduce, _fFlashAttnPrefill;
    IntPtr _fAddRmsnorm, _fRmsnormQ8, _fAddRmsnormQ8;
    IntPtr _fTp2ArRmsQ8, _fTp2ArRms, _fTp2AddRmsQ8, _fTp2AddRms, _fDeqI32ToF16, _fTp2F32ToF16, _fTp2PfEmbedAdd, _fTp2AddF16RmsI8;
    IntPtr _fRmsnormI8, _fAddRmsnormI32I8, _fSiluMulI32I8, _fConvStepI32, _fQkNormRopeStridedI32, _fKvAppendPagedI32;
    IntPtr _bwProbe;
    IntPtr _gemvQ6KSmem2;
    IntPtr _gemvNativeQ5K;
    IntPtr _repackQ4_0, _repackQ4_1, _repackQ5Ki8, _repackQ6Ki8;
    IntPtr _gemvPlaneQ4_0, _gemvPlaneQ4_1, _gemvPlaneQ5K, _gemvPlaneQ6K;
    IntPtr _gemvPlaneQ4_0Smemx, _gemvPlaneQ4_0Sil;
    IntPtr _gemvPlaneQ4_0X2, _gemvPlaneQ4_0X2Fast, _gemvPlaneQ4_0X2U4, _gemvPlaneQ4_0X4, _gemvPlaneQ4_0Fast, _gemvPlaneQ4_1X2, _gemvPlaneQ4_1X4, _gemvPlaneQ4_0SilX2, _gemvPlaneQ4_0SilX4;
    IntPtr _gemvPlaneQ6KX2, _gemvPlaneQ6KX4, _gemvNativeQ5KX2;
    IntPtr _gemvPlaneQ6K2P, _gemvPlaneQ6K2PX2, _repackQ6K2P;
    IntPtr _quantizeQ8_1, _dp4aQ4_0X2, _dp4aQ4_0X4, _dp4aQ4_0SilX2, _dp4aQ4_0SilX4, _dp4aQ4_0_2w, _dp4aQ4_1_2w, _dp4aQ5K_2w, _dp4aQ6K2PX2, _dp4aQ6K2PX4;
    IntPtr _fEmbedPlane, _fEmbedPlane2P;
    // batched-prefill GEMM path (Kernels/gemm.cu + cuBLAS GemmEx)
    IntPtr _gF32ToF16, _gF32ToF16Split, _gDeqQ40, _gDeqQ41, _gDeqQ5K;
    IntPtr _gDeqQ6K2P, _gDeqQ80, _gDeqQ4K, _gDeqIq4Xs, _gDeqBf16;
    IntPtr _fGdnBaAct, _fGdnChunkScanSig;
    // qwen4exp module (lazily compiled on first EnsureQwen4() call)
    IntPtr _q4Mod;
    IntPtr _q4QuantBatch, _q4GemvQ80, _q4RepackQ80_2P, _q4DeqQ80_2PF16, _q4GemvBf16, _q4GemvBf16Mw, _q4GemvF32, _q4GemvF32Mw;
    readonly IntPtr[] _q4GemvQ80_2PX2 = new IntPtr[6];
    readonly IntPtr[] _q4GemvQ80_2PSmall = new IntPtr[6];
    readonly IntPtr[] _q4GemvQ80_2PMw = new IntPtr[6];
    readonly IntPtr[] _q4GemvQ5K = new IntPtr[6];
    readonly IntPtr[] _q4GemvQ6K2P = new IntPtr[6];
    readonly IntPtr[] _q4HcUpPreGatedQ6K2P = new IntPtr[6];
    readonly IntPtr[] _q4HcUpPreGatedI8 = new IntPtr[6];
    readonly IntPtr[] _q4HcUpPreGatedI8Fast = new IntPtr[6];
    readonly IntPtr[] _q4HcDownSiluQ8 = new IntPtr[6];
    readonly IntPtr[] _q4GemvF16Mw = new IntPtr[6];
    readonly IntPtr[] _q4ShGateUpSiluQ82P = new IntPtr[6];
    IntPtr _q4RepackHcUpI8, _q4Q6K2PToQ40_2P, _q4GemvQ40_2PM1, _q4GemvQ40_2PArgmaxM1, _q4ArgmaxTriplesReduce;
    IntPtr _q4EmbedQ5K, _q4Tp2ArEmbedHc, _q4PfEmbedAddHc, _q4PfEmbedAddHcQ8, _q4Tp2ArF32, _q4F32ToQ80;
    IntPtr _q4HcGroupedNorm, _q4HcLoSilu, _q4HcLoSiluQ8, _q4HcPreGated, _q4HcCombine, _q4Tp2ArHcCombineNorm, _q4Tp2ArHcCombineNormF16M1, _q4Tp2ArF16Sum, _q4Tp2ArQ8Sum, _q4HcCombineNormBatch, _q4RollbackStates;
    IntPtr _q4Tp2PfArHcCombine, _q4Tp2PfArHcCombineNorm, _q4Tp2PfArHcCombineQ8, _q4Tp2PfArHcCombineNormQ8;
    IntPtr _q4MtpEhPrep, _q4PleGateNorm, _q4PleConvSiluAdd;
    IntPtr _q4ConvStepSnap, _q4GdnSplitQkvz, _q4GdnStepSig, _q4GdnRmsNormSigQ8;
    IntPtr _q4MoeRouterTopk8, _q4MoeDedupSlots, _q4MoeGateUpDp4a, _q4MoeGateUpDedup, _q4MoeDownDp4aAddSh, _q4SiluMul;
    IntPtr _q4MoeGateUpIq4C2048, _q4MoeDownQ4KC256AddSh, _q4MoeGateUpDedupIq4C2048;
    readonly IntPtr[] _q4MoeDownDedupQ4KC256 = new IntPtr[5];
    readonly IntPtr[] _q4MoePre = new IntPtr[6];
    static readonly bool _q4MoeSpec = Environment.GetEnvironmentVariable("T4_MOE_SPEC") != "0";
    readonly IntPtr[] _q4MoeDownDedupAddSh = new IntPtr[5];
    IntPtr _q4MoeGroupSort, _q4MoeGroupedGateUp, _q4MoeGroupedDown, _q4AddShexpGated;
    IntPtr _q4MoeGatherF16, _q4MoeTcGateUp, _q4MoeTcDown, _q4MoeScatterAdd;
    IntPtr _q4QsaQkNormRope, _q4IdxKAppend, _q4IdxKPool, _q4IdxQNormRope, _q4LightningIdxScore, _q4LightningIdxScoreTc, _q4IdxTopk512;
    IntPtr _q4QsaAttnFwd, _q4QsaAttnSplit, _q4QsaAttnReduce, _q4QsaAttnPrefill, _q4QsaAttnPrefillTc, _q4ArgmaxBatch;
    IntPtr _gRowScaleQ40, _gRowScaleQ41, _gRowScaleQ5K, _gDeqQ40I8, _gDeqQ41I8, _gDeqQ5KI8, _gF16ToI8Row;
    IntPtr _gemmScratch;
    long _gemmScratchCap;
    // dequant/GEMM overlap: a second scratch ping-pongs with the first so the
    // memory-bound dequant of GEMM s+1 runs on Cuda.Stream2 while the
    // compute-bound GEMM s occupies Cuda.Stream. Cross-stream event sync keeps
    // every GEMM's weight buffer fully written before it is read, so results
    // are bit-identical to the single-stream path. Env T4_DEQ_OVERLAP=0 disables.
    IntPtr _gemmScratch2;
    readonly IntPtr[] _ovDeqDone = new IntPtr[16];   // deq(s) completed -> scratch ready for GEMM s
    readonly IntPtr[] _ovGemmDone = new IntPtr[16];  // GEMM s completed -> its scratch buffer is free
    int _ovSeq;
    bool _ovEventsReady;
    bool DeqOverlap => _gemmScratch2 != IntPtr.Zero;

    /// <summary>When true, Q4_0 plane GEMVs stage x in shared memory (gemv_plane_q4_0_smemx)
    /// instead of re-reading x from L2 per row. A/B experiment for the in-engine x-read bottleneck.</summary>
    public bool SmemxQ4;

    /// <summary>Plane-GEMV variant selector (env T4_GEMV_VAR; default "x2"): "x2" = 2 rows per
    /// warp (dual q streams, shared x loads — ~17% faster under the T4 70 W power throttle),
    /// "auto" (default) = x4 for rows &gt;= 6144 else x2, "x4" = 4 rows/warp forced, "x2" = 2 rows/warp forced,
    /// "x2u4" = x2 with uint4 (16 B) weight loads, "x2fast" = x2 + I2F-free dequant, "fast" = 1 row + I2F-free dequant,
    /// "base" = legacy warp-per-row. All variants are per-row bit-identical to the base kernels.</summary>
    public string GemvVar = Environment.GetEnvironmentVariable("T4_GEMV_VAR") ?? "auto";

    /// <summary>Raw DRAM read-bandwidth probe over a device buffer of `bytes` bytes.</summary>
    public void BwProbe(IntPtr buf, IntPtr sink, long bytes, int gridBlocks = 1024)
    {
        long n4 = bytes / 16;
        Cuda.Launch(_bwProbe, gridBlocks, 1, 1, 256, new KArg[] { buf, n4, sink });
    }

    // ---- per-kernel GPU-time profiler (records event pairs, no serialization) ----
    public bool Prof;
    IntPtr[] _pev;
    int _pevN;
    readonly List<(string name, IntPtr start, IntPtr end)> _profRecs = new();
    // host-side launch time (us) for GEMV records, keyed by the record's start event
    readonly Dictionary<IntPtr, double> _profHostUs = new();

    void ProfEnsure()
    {
        if (_pev == null)
        {
            _pev = new IntPtr[16384];   // ~23 tokens of records (2 events/launch)
            for (int i = 0; i < _pev.Length; i++) _pev[i] = Cuda.CreateEvent();
        }
    }
    IntPtr Mark()
    {
        if (!Prof) return IntPtr.Zero;
        ProfEnsure();
        if (_pevN >= _pev.Length) throw new InvalidOperationException("profiler event pool exhausted");
        IntPtr e = _pev[_pevN++];
        Cuda.RecordEvent(e);
        return e;
    }
    /// <summary>Call before a profiling run: clears accumulated records and resets the pool index.</summary>
    public void ProfBegin() { _profRecs.Clear(); _profHostUs.Clear(); _pevN = 0; }
    /// <summary>After a stream sync: aggregate per-kernel GPU ms and print a breakdown.</summary>
    public void ProfDump(int top = 40)
    {
        var agg = new Dictionary<string, (double ms, int n)>();
        foreach (var (name, s, e) in _profRecs)
        {
            double ms = Cuda.ElapsedMs(s, e);
            if (agg.TryGetValue(name, out var v)) agg[name] = (v.ms + ms, v.n + 1);
            else agg[name] = (ms, 1);
        }
        double total = 0; foreach (var v in agg.Values) total += v.ms;
        // inter-kernel idle: gap between consecutive records (end of i -> start of i+1)
        double idle = 0; double worstIdle = 0; string worstIdleAt = "";
        for (int i = 0; i + 1 < _profRecs.Count; i++)
        {
            double gap = Cuda.ElapsedMs(_profRecs[i].end, _profRecs[i + 1].start);
            if (gap > 0) { idle += gap; if (gap > worstIdle) { worstIdle = gap; worstIdleAt = _profRecs[i + 1].name; } }
        }
        Console.Error.WriteLine($"[prof-kernel] total recorded GPU time = {total:F2} ms over {_profRecs.Count} launches; inter-kernel idle = {idle:F2} ms (worst {worstIdle * 1000:F0} us before '{worstIdleAt}')");
        if (Environment.GetEnvironmentVariable("T4_GAPS") == "1")
        {
            // Chronological list of every gap > 100 us: which kernel pair, how long.
            var gaps = new List<(int i, double us, string after, string before)>();
            for (int i = 0; i + 1 < _profRecs.Count; i++)
            {
                double us = Cuda.ElapsedMs(_profRecs[i].end, _profRecs[i + 1].start) * 1000.0;
                if (us > 100) gaps.Add((i, us, _profRecs[i].name, _profRecs[i + 1].name));
            }
            Console.Error.WriteLine($"[gaps] {gaps.Count} gaps > 100 us, sum = {gaps.Sum(g => g.us) / 1000.0:F2} ms");
            foreach (var (i, us, after, before) in gaps)
                Console.Error.WriteLine($"  [{i,4}] {us,9:F0} us  after '{after}'  before '{before}'");
        }
        if (Environment.GetEnvironmentVariable("T4_PROF_ORDER") == "1")
        {
            for (int i = 0; i < Math.Min(12, _profRecs.Count); i++)
            {
                var (name, s, e) = _profRecs[i];
                double gap = i == 0 ? 0 : Cuda.ElapsedMs(_profRecs[i - 1].end, s);
                string host = _profHostUs.TryGetValue(s, out var hu) ? $"  host={hu,7:F1} us" : "";
                Console.Error.WriteLine($"  [order {i}] gpu={Cuda.ElapsedMs(s, e),8:F3} ms  gap={gap * 1000,6:F0} us{host}  {name}");
            }
        }
        foreach (var kv in agg.OrderByDescending(x => x.Value.ms).Take(top))
            Console.Error.WriteLine($"  {kv.Key,-44} {kv.Value.ms,8:F2} ms  ({kv.Value.n,4} launches, {kv.Value.ms / kv.Value.n * 1000,7:F1} us/launch)");

        // family view: collapse per-tensor labels (blk.N.x, shapes) into kernel families
        var fam = new Dictionary<string, (double ms, int n, double bytes)>();
        foreach (var (name, s, e) in _profRecs)
        {
            double ms = Cuda.ElapsedMs(s, e);
            string f = name;
            int sp = f.IndexOf(' ');
            if (sp > 0) f = f.Substring(0, sp);           // gemvP/gemvSil/gemv -> family
            if (f.StartsWith("gemvP") || f.StartsWith("gemvSil") || f.StartsWith("gemv"))
            {
                // recover rows x cols + quant type to estimate bytes streamed
                var m = System.Text.RegularExpressions.Regex.Match(name, @"(\d+)x(\d+)");
                if (m.Success)
                {
                    int rows = int.Parse(m.Groups[1].Value), cols = int.Parse(m.Groups[2].Value);
                    double bpe = name.Contains("Q4_0") ? 0.5625 : name.Contains("Q4_1") ? 0.625
                               : name.Contains("Q5_K") ? 0.6875 : name.Contains("Q6_K") ? 1.125
                               : name.Contains("Q8_0") ? 1.0625 : 1.0;
                    if (!fam.TryGetValue(f, out var fv)) fam[f] = (0, 0, 0);
                    var cur = fam[f]; fam[f] = (cur.ms + ms, cur.n + 1, cur.bytes + rows * cols * bpe);
                    continue;
                }
            }
            if (!fam.TryGetValue(f, out var v2)) fam[f] = (0, 0, 0);
            var cv = fam[f]; fam[f] = (cv.ms + ms, cv.n + 1, cv.bytes);
        }
        Console.Error.WriteLine("[prof-family]");
        foreach (var kv in fam.OrderByDescending(x => x.Value.ms))
        {
            string bws = kv.Value.bytes > 0 ? $"  {kv.Value.bytes / (kv.Value.ms / 1000.0) / 1e9,6:F0} GB/s" : "";
            Console.Error.WriteLine($"  {kv.Key,-16} {kv.Value.ms,8:F2} ms  ({kv.Value.n,4} launches, {kv.Value.ms / kv.Value.n * 1000,7:F1} us/launch){bws}");
        }
    }

    public static GpuKernels Compile(Cuda cuda)
    {
        var g = new GpuKernels { Cuda = cuda };
        g._deqMod = cuda.CompileModule(ReadResource("T4Engine.Kernels.dequant.cu"), "dequant");
        g._gemvMod = cuda.CompileModule(ReadResource("T4Engine.Kernels.gemv.cu"), "gemv");
        g._fwdMod = cuda.CompileModule(ReadResource("T4Engine.Kernels.fwd.cu"), "fwd");
        g._deqF32 = cuda.GetFunction(g._deqMod, "dequant_f32", out _);
        g._deqF16 = cuda.GetFunction(g._deqMod, "dequant_f16", out _);
        // type-specialized GEMV kernels
        g._gemvByType[(int)GgmlType.F32] = cuda.GetFunction(g._gemvMod, "gemv_f32", out _);
        g._gemvByType[(int)GgmlType.F16] = cuda.GetFunction(g._gemvMod, "gemv_f16", out _);
        g._gemvByType[(int)GgmlType.Q4_0] = cuda.GetFunction(g._gemvMod, "gemv_q4_0", out _);
        g._gemvByType[(int)GgmlType.Q4_1] = cuda.GetFunction(g._gemvMod, "gemv_q4_1", out _);
        g._gemvByType[(int)GgmlType.Q5_0] = cuda.GetFunction(g._gemvMod, "gemv_q5_0", out _);
        g._gemvByType[(int)GgmlType.Q5_1] = cuda.GetFunction(g._gemvMod, "gemv_q5_1", out _);
        g._gemvByType[(int)GgmlType.Q8_0] = cuda.GetFunction(g._gemvMod, "gemv_q8_0", out _);
        g._gemvByType[(int)GgmlType.Q4_K] = cuda.GetFunction(g._gemvMod, "gemv_q4_k", out _);
        g._gemvByType[(int)GgmlType.Q5_K] = cuda.GetFunction(g._gemvMod, "gemv_q5_k", out _);
        g._gemvByType[(int)GgmlType.Q6_K] = cuda.GetFunction(g._gemvMod, "gemv_q6_k", out _);
        // experimental variants (benchmark only)
        foreach (var name in new[] { "gemv_q4_0_u2", "gemv_q4_0_u8", "gemv_q6_k_u8", "gemv_q5_k_u8", "gemv_stream", "gemv_q4_0_v2", "gemv_q4_0_smem", "gemv_q4_0_smem2", "gemv_q6_k_smem2" })
            g._gemvByName[name] = cuda.GetFunction(g._gemvMod, name, out _);
        g._bwProbe = cuda.GetFunction(g._gemvMod, "bw_probe", out _);
        g._gemvQ6KSmem2 = cuda.GetFunction(g._gemvMod, "gemv_q6_k_smem2", out _);
        g._gemvNativeQ5K = cuda.GetFunction(g._gemvMod, "gemv_native_q5_k", out _);
        g._repackQ4_0 = cuda.GetFunction(g._gemvMod, "repack_q4_0", out _);
        g._repackQ4_1 = cuda.GetFunction(g._gemvMod, "repack_q4_1", out _);
        g._repackQ5Ki8 = cuda.GetFunction(g._gemvMod, "repack_q5_k_i8", out _);
        g._repackQ6Ki8 = cuda.GetFunction(g._gemvMod, "repack_q6_k_i8", out _);
        g._gemvPlaneQ4_0 = cuda.GetFunction(g._gemvMod, "gemv_plane_q4_0", out _);
        g._gemvPlaneQ4_0Sil = cuda.GetFunction(g._gemvMod, "gemv_plane_q4_0_sil", out _);
        g._gemvPlaneQ4_1 = cuda.GetFunction(g._gemvMod, "gemv_plane_q4_1", out _);
        g._gemvPlaneQ5K = cuda.GetFunction(g._gemvMod, "gemv_plane_q5_k", out _);
        g._gemvPlaneQ6K = cuda.GetFunction(g._gemvMod, "gemv_plane_q6_k", out _);
        g._gemvPlaneQ4_0Smemx = cuda.GetFunction(g._gemvMod, "gemv_plane_q4_0_smemx", out _);
        // throttle-resistant variants (2 rows/warp, I2F-free dequant); see GemvVar.
        g._gemvPlaneQ4_0X2 = cuda.GetFunction(g._gemvMod, "gemv_plane_q4_0_x2", out _);
        g._gemvPlaneQ4_0X2Fast = cuda.GetFunction(g._gemvMod, "gemv_plane_q4_0_x2fast", out _);
        g._gemvPlaneQ4_0X2U4 = cuda.GetFunction(g._gemvMod, "gemv_plane_q4_0_x2u4", out _);
        g._gemvPlaneQ4_0X4 = cuda.GetFunction(g._gemvMod, "gemv_plane_q4_0_x4", out _);
        g._gemvPlaneQ4_1X4 = cuda.GetFunction(g._gemvMod, "gemv_plane_q4_1_x4", out _);
        g._gemvPlaneQ4_0SilX4 = cuda.GetFunction(g._gemvMod, "gemv_plane_q4_0_sil_x4", out _);
        g._gemvPlaneQ4_0Fast = cuda.GetFunction(g._gemvMod, "gemv_plane_q4_0_fast", out _);
        g._gemvPlaneQ4_1X2 = cuda.GetFunction(g._gemvMod, "gemv_plane_q4_1_x2", out _);
        g._gemvPlaneQ4_0SilX2 = cuda.GetFunction(g._gemvMod, "gemv_plane_q4_0_sil_x2", out _);
        g._gemvPlaneQ6KX2 = cuda.GetFunction(g._gemvMod, "gemv_plane_q6_k_x2", out _);
        g._gemvPlaneQ6KX4 = cuda.GetFunction(g._gemvMod, "gemv_plane_q6_k_x4", out _);
        g._gemvNativeQ5KX2 = cuda.GetFunction(g._gemvMod, "gemv_native_q5_k_x2", out _);
        g._gemvPlaneQ6K2P = cuda.GetFunction(g._gemvMod, "gemv_plane_q6_k_2p", out _);
        g._gemvPlaneQ6K2PX2 = cuda.GetFunction(g._gemvMod, "gemv_plane_q6_k_2p_x2", out _);
        g._repackQ6K2P = cuda.GetFunction(g._gemvMod, "repack_q6_k_2p", out _);
        g._quantizeQ8_1 = cuda.GetFunction(g._gemvMod, "quantize_x_q8_1", out _);
        g._dp4aQ4_0X2 = cuda.GetFunction(g._gemvMod, "gemv_dp4a_q4_0_x2", out _);
        g._dp4aQ4_0X4 = cuda.GetFunction(g._gemvMod, "gemv_dp4a_q4_0_x4", out _);
        g._dp4aQ4_0SilX2 = cuda.GetFunction(g._gemvMod, "gemv_dp4a_q4_0_sil_x2", out _);
        g._dp4aQ4_0SilX4 = cuda.GetFunction(g._gemvMod, "gemv_dp4a_q4_0_sil_x4", out _);
        g._dp4aQ4_0_2w = cuda.GetFunction(g._gemvMod, "gemv_dp4a_q4_0_2w", out _);
        g._dp4aQ4_1_2w = cuda.GetFunction(g._gemvMod, "gemv_dp4a_q4_1_2w", out _);
        g._dp4aQ5K_2w = cuda.GetFunction(g._gemvMod, "gemv_dp4a_q5_k_2w", out _);
        g._dp4aQ6K2PX2 = cuda.GetFunction(g._gemvMod, "gemv_dp4a_q6_k_2p_x2", out _);
        g._dp4aQ6K2PX4 = cuda.GetFunction(g._gemvMod, "gemv_dp4a_q6_k_2p_x4", out _);
        g._fEmbedPlane = cuda.GetFunction(g._fwdMod, "embed_plane", out _);
        g._fEmbedPlane2P = cuda.GetFunction(g._fwdMod, "embed_plane_2p", out _);
        g._fRmsnorm = cuda.GetFunction(g._fwdMod, "rmsnorm", out _);
        g._fAddRmsnorm = cuda.GetFunction(g._fwdMod, "add_rmsnorm", out _);
        g._fRmsnormQ8 = cuda.GetFunction(g._fwdMod, "rmsnorm_q8", out _);
        g._fAddRmsnormQ8 = cuda.GetFunction(g._fwdMod, "add_rmsnorm_q8", out _);
        g._fEmbed = cuda.GetFunction(g._fwdMod, "embed", out _);
        g._fConvT = cuda.GetFunction(g._fwdMod, "conv_transpose", out _);
        g._fConvStep = cuda.GetFunction(g._fwdMod, "conv_step", out _);
        g._fGdnStep = cuda.GetFunction(g._fwdMod, "gdn_step", out _);
        g._fGdnNorm = cuda.GetFunction(g._fwdMod, "gdn_norm", out _);
        g._fGdnAb = cuda.GetFunction(g._fwdMod, "gdn_ab", out _);
        g._fGdnAb4 = cuda.GetFunction(g._fwdMod, "gdn_ab4", out _);
        g._fGdnAb4p = cuda.GetFunction(g._fwdMod, "gdn_ab4p", out _);
        g._fGdnWdeq = cuda.GetFunction(g._fwdMod, "gdn_wdeq", out _);
        g._fGdnStep2 = cuda.GetFunction(g._fwdMod, "gdn_step2", out _);
        g._fDeint = cuda.GetFunction(g._fwdMod, "deint", out _);
        g._fQkNormRope = cuda.GetFunction(g._fwdMod, "qknorm_rope", out _);
        g._fKvAppend = cuda.GetFunction(g._fwdMod, "kv_append", out _);
        g._fAttnFwd = cuda.GetFunction(g._fwdMod, "attn_fwd", out _);
        g._fAttnSoftmaxMask = cuda.GetFunction(g._fwdMod, "attn_softmax_mask", out _);
        g._fGateMulF16 = cuda.GetFunction(g._fwdMod, "gate_mul_f16", out _);
        g._fQkNormRopeStrided = cuda.GetFunction(g._fwdMod, "qknorm_rope_strided", out _);
        g._fKvAppendPaged = cuda.GetFunction(g._fwdMod, "kv_append_paged", out _);
        g._fFlashDecodeSplit = cuda.GetFunction(g._fwdMod, "flash_decode_split", out _);
        g._fFlashDecodeReduce = cuda.GetFunction(g._fwdMod, "flash_decode_reduce", out _);
        g._fFlashAttnPrefill = cuda.GetFunction(g._fwdMod, "flash_attn_prefill", out _);
        g._fSiluMul = cuda.GetFunction(g._fwdMod, "silu_mul", out _);
        g._fRmsnormI8 = cuda.GetFunction(g._fwdMod, "rmsnorm_i8", out _);
        g._fAddRmsnormI32I8 = cuda.GetFunction(g._fwdMod, "add_rmsnorm_i32_i8", out _);
        g._fSiluMulI32I8 = cuda.GetFunction(g._fwdMod, "silu_mul_i32_i8", out _);
        g._fConvStepI32 = cuda.GetFunction(g._fwdMod, "conv_step_i32", out _);
        g._fQkNormRopeStridedI32 = cuda.GetFunction(g._fwdMod, "qknorm_rope_strided_i32", out _);
        g._fKvAppendPagedI32 = cuda.GetFunction(g._fwdMod, "kv_append_paged_i32", out _);
        g._fAdd = cuda.GetFunction(g._fwdMod, "add_inplace", out _);
        g._fArgmax = cuda.GetFunction(g._fwdMod, "argmax", out _);
        g._fTp2ArRmsQ8 = cuda.GetFunction(g._fwdMod, "tp2_allreduce_rmsnorm_q8", out _);
        g._fTp2ArRms = cuda.GetFunction(g._fwdMod, "tp2_allreduce_rmsnorm", out _);
        g._fTp2AddRmsQ8 = cuda.GetFunction(g._fwdMod, "tp2_add_rmsnorm_q8", out _);
        g._fTp2AddRms = cuda.GetFunction(g._fwdMod, "tp2_add_rmsnorm", out _);
        g._fDeqI32ToF16 = cuda.GetFunction(g._fwdMod, "deq_i32_to_f16", out _);
        g._fTp2F32ToF16 = cuda.GetFunction(g._fwdMod, "tp2_f32_to_f16", out _);
        g._fTp2PfEmbedAdd = cuda.GetFunction(g._fwdMod, "tp2_pf_embed_add", out _);
        g._fTp2AddF16RmsI8 = cuda.GetFunction(g._fwdMod, "tp2_add_f16_rmsnorm_i8", out _);
        g._gemmMod = cuda.CompileModule(ReadResource("T4Engine.Kernels.gemm.cu"), "gemm");
        g._gF32ToF16 = cuda.GetFunction(g._gemmMod, "f32_to_f16", out _);
        g._gF32ToF16Split = cuda.GetFunction(g._gemmMod, "f32_to_f16_split", out _);
        g._gDeqQ40 = cuda.GetFunction(g._gemmMod, "deq_plane_q4_0_f16", out _);
        g._gDeqQ41 = cuda.GetFunction(g._gemmMod, "deq_plane_q4_1_f16", out _);
        g._gDeqQ5K = cuda.GetFunction(g._gemmMod, "deq_q5_k_f16", out _);
        g._gDeqQ6K2P = cuda.GetFunction(g._gemmMod, "deq_plane_q6_k_2p_f16", out _);
        g._gDeqQ80 = cuda.GetFunction(g._gemmMod, "deq_q8_0_f16", out _);
        g._gDeqQ4K = cuda.GetFunction(g._gemmMod, "deq_q4_k_f16", out _);
        g._gDeqIq4Xs = cuda.GetFunction(g._gemmMod, "deq_iq4_xs_f16", out _);
        g._gDeqBf16 = cuda.GetFunction(g._gemmMod, "deq_bf16_f16", out _);
        g._gRowScaleQ40 = cuda.GetFunction(g._gemmMod, "row_scale_q4_0", out _);
        g._gRowScaleQ41 = cuda.GetFunction(g._gemmMod, "row_scale_q4_1", out _);
        g._gRowScaleQ5K = cuda.GetFunction(g._gemmMod, "row_scale_q5_k", out _);
        g._gDeqQ40I8 = cuda.GetFunction(g._gemmMod, "deq_plane_q4_0_i8", out _);
        g._gDeqQ41I8 = cuda.GetFunction(g._gemmMod, "deq_plane_q4_1_i8", out _);
        g._gDeqQ5KI8 = cuda.GetFunction(g._gemmMod, "deq_q5_k_i8", out _);
        g._gF16ToI8Row = cuda.GetFunction(g._gemmMod, "f16_to_i8_row", out _);
        g._gdnMod = cuda.CompileModule(ReadResource("T4Engine.Kernels.gdn.cu"), "gdn");
        g._fGdnAbDeqF16 = cuda.GetFunction(g._gdnMod, "gdn_ab_deq_f16", out _);
        g._fGdnAbAct = cuda.GetFunction(g._gdnMod, "gdn_ab_act", out _);
        g._fGdnBaAct = cuda.GetFunction(g._gdnMod, "gdn_ba_act", out _);
        g._fGdnChunkWy = cuda.GetFunction(g._gdnMod, "gdn_chunk_wy", out _);
        g._fGdnChunkScan = cuda.GetFunction(g._gdnMod, "gdn_chunk_scan", out _);
        g._fGdnChunkScanSig = cuda.GetFunction(g._gdnMod, "gdn_chunk_scan_sig", out _);
        cuda.SetFuncMaxSharedMemory(g._fGdnChunkWy, 26624);
        cuda.SetFuncMaxSharedMemory(g._fGdnChunkScan, 50176);
        cuda.SetFuncMaxSharedMemory(g._fGdnChunkScanSig, 50176);
        return g;
    }

    static string ReadResource(string name)
    {
        using var s = Assembly.GetExecutingAssembly().GetManifestResourceStream(name)
            ?? throw new InvalidOperationException($"embedded resource {name} not found");
        using var r = new StreamReader(s);
        return r.ReadToEnd();
    }

    static int TypeCode(GgmlType t) => (int)t;

    /// <summary>Dequantize a packed [rows x cols] tensor (device) into an f32 device buffer.</summary>
    public void DequantF32(IntPtr src, IntPtr dst, GgmlType type, int rows, int cols, long rowBytes)
    {
        long n = (long)rows * cols;
        int block = 256;
        int grid = (int)((n + block - 1) / block);
        Cuda.Launch(_deqF32, grid, 1, 1, block, new KArg[] { src, dst, TypeCode(type), rows, cols, rowBytes });
    }

    /// <summary>Dequantize a packed [rows x cols] tensor (device) into an f16 device buffer.</summary>
    public void DequantF16(IntPtr src, IntPtr dst, GgmlType type, int rows, int cols, long rowBytes)
    {
        long n = (long)rows * cols;
        int block = 256;
        int grid = (int)((n + block - 1) / block);
        Cuda.Launch(_deqF16, grid, 1, 1, block, new KArg[] { src, dst, TypeCode(type), rows, cols, rowBytes });
    }

    /// <summary>y[rows] = W[rows x cols] (quantized, device) @ x[cols] (f32 device).</summary>
    public void GemvQ(IntPtr w, IntPtr x, IntPtr y, GgmlType type, int rows, int cols, long rowBytes, int block = 128)
    {
        var s = Mark();
        if (type == GgmlType.Q5_K)
        {
            // native 176 B/super-block layout: warp-per-row packed dequant,
            // 0.6875 B/elem vs 1.25 for the int8 plane. x2 = 2 rows/warp with
            // shared x loads (grid = rows/16, 256 thr).
            if (GemvVar == "base")
                Cuda.Launch(_gemvNativeQ5K, (rows + 7) / 8, 1, 1, 256, new KArg[] { w, x, y, rows, cols, rowBytes });
            else
                Cuda.Launch(_gemvNativeQ5KX2, (rows + 15) / 16, 1, 1, 256, new KArg[] { w, x, y, rows, cols, rowBytes });
        }
        else if (type == GgmlType.Q6_K)
        {
            // block-per-row + smem-staged weights: ~1.6x faster than the strided
            // kernel for the large tied LM head (validated 53.8 vs 33 GB/s).
            int shared = (int)((rowBytes + 15) & ~15);
            Cuda.Launch(_gemvQ6KSmem2, rows, 1, 1, 256, shared, new KArg[] { w, x, y, rows, cols, rowBytes });
        }
        else
        {
            IntPtr fn = _gemvByType[(int)type];
            if (fn == IntPtr.Zero) throw new InvalidOperationException($"no GEMV kernel for type {type}");
            Cuda.Launch(fn, rows, 1, 1, block, new KArg[] { w, x, y, rows, cols, rowBytes });
        }
        if (Prof) _profRecs.Add(($"gemv_{type} {rows}x{cols}", s, Mark()));
    }

    // ---- plane-repacked fast path ----
    // PlaneMode: 0 = none (original layout), 1 = Q4_0, 2 = Q4_1, 3 = Q5_K, 4 = Q6_K, 5 = Q6_K two-plane.

    /// <summary>Repack a Q4_0 tensor into (nibble plane, float scale plane). One thread per 32-elem block.</summary>
    public void RepackQ4_0(IntPtr src, IntPtr nib, IntPtr sc, int rows, int cols, long rowBytes)
    {
        long total = (long)rows * (cols >> 5);
        Cuda.Launch(_repackQ4_0, (int)((total + 255) / 256), 1, 1, 256, new KArg[] { src, nib, sc, rows, cols, rowBytes });
    }

    public void RepackQ4_1(IntPtr src, IntPtr nib, IntPtr sc, int rows, int cols, long rowBytes)
    {
        long total = (long)rows * (cols >> 5);
        Cuda.Launch(_repackQ4_1, (int)((total + 255) / 256), 1, 1, 256, new KArg[] { src, nib, sc, rows, cols, rowBytes });
    }

    public void RepackQ5Ki8(IntPtr src, IntPtr q, IntPtr sc, int rows, int cols, long rowBytes)
    {
        long total = (long)rows * (cols >> 8);
        Cuda.Launch(_repackQ5Ki8, (int)((total + 255) / 256), 1, 1, 256, new KArg[] { src, q, sc, rows, cols, rowBytes });
    }

    public void RepackQ6Ki8(IntPtr src, IntPtr q, IntPtr sc, int rows, int cols, long rowBytes)
    {
        long total = (long)rows * (cols >> 8);
        Cuda.Launch(_repackQ6Ki8, (int)((total + 255) / 256), 1, 1, 256, new KArg[] { src, q, sc, rows, cols, rowBytes });
    }

    /// <summary>Repack Q6_K into the two-plane layout (mode 5): q = [low 4-bit plane][high 2-bit plane].</summary>
    public void RepackQ6K2P(IntPtr src, IntPtr q, IntPtr sc, int rows, int cols, long rowBytes)
    {
        long total = (long)rows * (cols >> 8);
        Cuda.Launch(_repackQ6K2P, (int)((total + 255) / 256), 1, 1, 256, new KArg[] { src, q, sc, rows, cols, rowBytes });
    }

    /// <summary>Plane GEMV for a repacked tensor (see TensorView.PlaneMode). Warp-per-row, 8 warps/block.
    /// `rows` limits how many rows are computed (caller may have allocated a smaller y).</summary>
    public void GemvPlane(TensorView t, IntPtr x, IntPtr y, int rows = -1)
    {
        var s = Mark();
        var swH = Prof ? System.Diagnostics.Stopwatch.StartNew() : null;
        if (rows < 0) rows = t.Rows;
        int grid = (rows + 7) / 8;
        int grid2 = (rows + 15) / 16;   // 2 rows per warp -> half the blocks
        long qRowBytes = (t.PlaneMode <= 2 || t.PlaneMode == 5) ? t.Cols / 2 : t.Cols;
        switch (t.PlaneMode)
        {
            case 1:
                if (SmemxQ4) { GemvPlaneSmemx(t, x, y, rows); break; }
                if (GemvVar == "x4") Cuda.Launch(_gemvPlaneQ4_0X4, (rows + 31) / 32, 1, 1, 256, new KArg[] { t.PQ, t.PSC, x, y, rows, t.Cols, qRowBytes });
                else if (GemvVar == "x2u4") Cuda.Launch(_gemvPlaneQ4_0X2U4, grid2, 1, 1, 256, new KArg[] { t.PQ, t.PSC, x, y, rows, t.Cols, qRowBytes });
                else if (GemvVar == "x2fast") Cuda.Launch(_gemvPlaneQ4_0X2Fast, grid2, 1, 1, 256, new KArg[] { t.PQ, t.PSC, x, y, rows, t.Cols, qRowBytes });
                else if (GemvVar == "fast") Cuda.Launch(_gemvPlaneQ4_0Fast, grid, 1, 1, 256, new KArg[] { t.PQ, t.PSC, x, y, rows, t.Cols, qRowBytes });
                else if (GemvVar == "base") Cuda.Launch(_gemvPlaneQ4_0, grid, 1, 1, 256, new KArg[] { t.PQ, t.PSC, x, y, rows, t.Cols, qRowBytes });
                else if (GemvVar == "x2") Cuda.Launch(_gemvPlaneQ4_0X2, grid2, 1, 1, 256, new KArg[] { t.PQ, t.PSC, x, y, rows, t.Cols, qRowBytes });
                else if (rows >= 6144) Cuda.Launch(_gemvPlaneQ4_0X4, (rows + 31) / 32, 1, 1, 256, new KArg[] { t.PQ, t.PSC, x, y, rows, t.Cols, qRowBytes });
                else Cuda.Launch(_gemvPlaneQ4_0X2, grid2, 1, 1, 256, new KArg[] { t.PQ, t.PSC, x, y, rows, t.Cols, qRowBytes });
                break;
            case 2:
                if (GemvVar == "base") Cuda.Launch(_gemvPlaneQ4_1, grid, 1, 1, 256, new KArg[] { t.PQ, t.PSC, x, y, rows, t.Cols, qRowBytes });
                else if (GemvVar == "x4") Cuda.Launch(_gemvPlaneQ4_1X4, (rows + 31) / 32, 1, 1, 256, new KArg[] { t.PQ, t.PSC, x, y, rows, t.Cols, qRowBytes });
                else Cuda.Launch(_gemvPlaneQ4_1X2, grid2, 1, 1, 256, new KArg[] { t.PQ, t.PSC, x, y, rows, t.Cols, qRowBytes });
                break;
            case 3: Cuda.Launch(_gemvPlaneQ5K, grid, 1, 1, 256, new KArg[] { t.PQ, t.PSC, x, y, rows, t.Cols, qRowBytes }); break;
            case 4:
                if (GemvVar == "base") Cuda.Launch(_gemvPlaneQ6K, grid, 1, 1, 256, new KArg[] { t.PQ, t.PSC, x, y, rows, t.Cols, qRowBytes });
                else if (GemvVar == "x4") Cuda.Launch(_gemvPlaneQ6KX4, (rows + 31) / 32, 1, 1, 256, new KArg[] { t.PQ, t.PSC, x, y, rows, t.Cols, qRowBytes });
                else if (GemvVar == "x2") Cuda.Launch(_gemvPlaneQ6KX2, grid2, 1, 1, 256, new KArg[] { t.PQ, t.PSC, x, y, rows, t.Cols, qRowBytes });
                else if (rows >= 6144) Cuda.Launch(_gemvPlaneQ6KX4, (rows + 31) / 32, 1, 1, 256, new KArg[] { t.PQ, t.PSC, x, y, rows, t.Cols, qRowBytes });
                else Cuda.Launch(_gemvPlaneQ6KX2, grid2, 1, 1, 256, new KArg[] { t.PQ, t.PSC, x, y, rows, t.Cols, qRowBytes });
                break;
            case 5:
                if (GemvVar == "base") Cuda.Launch(_gemvPlaneQ6K2P, grid, 1, 1, 256, new KArg[] { t.PQ, t.PSC, x, y, rows, t.Cols, qRowBytes });
                else Cuda.Launch(_gemvPlaneQ6K2PX2, grid2, 1, 1, 256, new KArg[] { t.PQ, t.PSC, x, y, rows, t.Cols, qRowBytes });
                break;
            default: throw new InvalidOperationException($"tensor {t.Name} has no plane (mode {t.PlaneMode})");
        }
        if (Prof) { _profHostUs[s] = swH!.Elapsed.TotalMilliseconds * 1000.0; _profRecs.Add(($"gemvP {t.Name} {t.Type} {rows}x{t.Cols}", s, Mark())); }
    }

    /// <summary>Q4_0 plane GEMV with SwiGLU epilogue: y[r] = silu(gate[r]) * dot(W[r,:], x).
    /// Used for ffn_up so the separate silu_mul launch is unnecessary. `gate` may alias `y`.</summary>
    public void GemvSilPlane(TensorView t, IntPtr x, IntPtr y, IntPtr gate, int rows = -1)
    {
        if (t.PlaneMode != 1) throw new InvalidOperationException($"silu GEMV needs a Q4_0 plane, got mode {t.PlaneMode}");
        var s = Mark();
        var swH = Prof ? System.Diagnostics.Stopwatch.StartNew() : null;
        if (rows < 0) rows = t.Rows;
        int grid = (rows + 7) / 8;
        long qRowBytes = t.Cols / 2;
        if (GemvVar == "base") Cuda.Launch(_gemvPlaneQ4_0Sil, grid, 1, 1, 256, new KArg[] { t.PQ, t.PSC, x, gate, y, rows, t.Cols, qRowBytes });
        else if (GemvVar == "x4") Cuda.Launch(_gemvPlaneQ4_0SilX4, (rows + 31) / 32, 1, 1, 256, new KArg[] { t.PQ, t.PSC, x, gate, y, rows, t.Cols, qRowBytes });
        else if (GemvVar == "x2" || rows < 6144) Cuda.Launch(_gemvPlaneQ4_0SilX2, (rows + 15) / 16, 1, 1, 256, new KArg[] { t.PQ, t.PSC, x, gate, y, rows, t.Cols, qRowBytes });
        else Cuda.Launch(_gemvPlaneQ4_0SilX4, (rows + 31) / 32, 1, 1, 256, new KArg[] { t.PQ, t.PSC, x, gate, y, rows, t.Cols, qRowBytes });
        if (Prof) { _profHostUs[s] = swH!.Elapsed.TotalMilliseconds * 1000.0; _profRecs.Add(($"gemvSil {t.Name} {t.Type} {rows}x{t.Cols}", s, Mark())); }
    }

    /// <summary>TensorView-aware GEMV: uses the plane fast path when available, else the original kernels.</summary>
    public void GemvQ(TensorView t, IntPtr x, IntPtr y, int rows = -1)
    {
        if (t.PlaneMode != 0) { GemvPlane(t, x, y, rows); return; }
        GemvQ(t.Dev, x, y, t.Type, rows < 0 ? t.Rows : rows, t.Cols, t.RowBytes);
    }

    /// <summary>Bench helper: Q4_0 plane GEMV with x staged in shared memory (Q4_0 planes only).</summary>
    public void GemvPlaneSmemx(TensorView t, IntPtr x, IntPtr y, int rows = -1, int block = 256)
    {
        if (rows < 0) rows = t.Rows;
        int nwarp = block / 32;
        int grid = (rows + nwarp - 1) / nwarp;
        long qRowBytes = t.Cols / 2;
        Cuda.Launch(_gemvPlaneQ4_0Smemx, grid, 1, 1, block, t.Cols * 4, new KArg[] { t.PQ, t.PSC, x, y, rows, t.Cols, qRowBytes });
    }

    /// <summary>out[t,cols] = ds[c&gt;&gt;4] * qplane[ids[t],c] for int8-plane embeddings.</summary>
    public void EmbedPlane(IntPtr ids, IntPtr q, IntPtr sc, IntPtr outBuf, int chunkLen, int cols, int rows, int vocabOffset = 0)
    {
        var s = Mark();
        Cuda.Launch(_fEmbedPlane, chunkLen, 1, 1, 256, new KArg[] { ids, q, sc, outBuf, cols, rows, vocabOffset });
        if (Prof) _profRecs.Add(("embed_plane", s, Mark()));
    }

    /// <summary>out[t,cols] = ds[c&gt;&gt;4] * ((lo|hi&lt;&lt;4)-32) for two-plane (mode 5) Q6_K embeddings.</summary>
    public void EmbedPlane2P(IntPtr ids, IntPtr q, IntPtr sc, IntPtr outBuf, int chunkLen, int cols, int rows, int vocabOffset = 0)
    {
        var s = Mark();
        Cuda.Launch(_fEmbedPlane2P, chunkLen, 1, 1, 256, new KArg[] { ids, q, sc, outBuf, cols, rows, vocabOffset });
        if (Prof) _profRecs.Add(("embed_plane_2p", s, Mark()));
    }

    /// <summary>Benchmark helper: launch a named GEMV kernel directly.</summary>
    public void GemvByName(string name, IntPtr w, IntPtr x, IntPtr y, int rows, int cols, long rowBytes, int block = 128)
    {
        if (!_gemvByName.TryGetValue(name, out IntPtr fn)) throw new InvalidOperationException($"no GEMV kernel named {name}");
        if (name.EndsWith("_smem2"))
        {
            int shared = (int)((rowBytes + 15) & ~15);
            Cuda.Launch(fn, rows, 1, 1, block, shared, new KArg[] { w, x, y, rows, cols, rowBytes });
        }
        else if (name.EndsWith("_smem"))
        {
            int nwarp = block / 32;
            int slice = (int)((rowBytes + 15) & ~15);
            int shared = cols * 4 + nwarp * slice;
            int grid = (rows + nwarp - 1) / nwarp;
            Cuda.Launch(fn, grid, 1, 1, block, shared, new KArg[] { w, x, y, rows, cols, rowBytes });
        }
        else
        {
            Cuda.Launch(fn, rows, 1, 1, block, new KArg[] { w, x, y, rows, cols, rowBytes });
        }
    }

    // ---- forward-pass kernels ----

    /// <summary>out[rows,n] = rmsnorm(x[rows,n], w[n], eps).</summary>
    public void RmsNorm(IntPtr x, IntPtr w, IntPtr outBuf, IntPtr out16, int rows, int n, float eps)
    {
        var s = Mark();
        Cuda.Launch(_fRmsnorm, rows, 1, 1, 256, new KArg[] { x, w, outBuf, out16, rows, n, eps });
        if (Prof) _profRecs.Add(("rmsnorm", s, Mark()));
    }

    /// <summary>Fused residual add + RMSNorm: x += y (in place), out = rmsnorm(x, w, eps).
    /// The summed row is cached in shared memory, so this replaces an add_inplace +
    /// rmsnorm pair with one launch and one global read of x.</summary>
    public void AddRmsNorm(IntPtr x, IntPtr y, IntPtr w, IntPtr outBuf, IntPtr out16, int rows, int n, float eps)
    {
        var s = Mark();
        int shared = n * 4;
        Cuda.Launch(_fAddRmsnorm, rows, 1, 1, 1024, shared, new KArg[] { x, y, w, outBuf, out16, rows, n, eps });
        if (Prof) _profRecs.Add(("add_rmsnorm", s, Mark()));
    }

    /// <summary>out[t,cols] = dequant(emb[ids[t]],:) for Q6_K embedding rows.</summary>
    public void Embed(IntPtr ids, IntPtr emb, long rowBytes, IntPtr outBuf, int chunkLen, int cols, int rows, int vocabOffset = 0)
    {
        var s = Mark();
        Cuda.Launch(_fEmbed, chunkLen, 1, 1, 256, new KArg[] { ids, emb, rowBytes, outBuf, cols, rows, vocabOffset });
        if (Prof) _profRecs.Add(("embed", s, Mark()));
    }

    public void ConvTranspose(IntPtr src, IntPtr dst, int channels, int taps)
    {
        int n = channels * taps;
        Cuda.Launch(_fConvT, (n + 255) / 256, 1, 1, 256, new KArg[] { src, dst, channels, taps });
    }

    /// <summary>Conv1d step over chunkLen tokens (ring state + SiLU + raw writeback).</summary>
    public void ConvStep(IntPtr qkv, IntPtr wt, IntPtr ring, IntPtr convOut, int chunkLen, int writeIdx0, int qkvDim, IntPtr dPos = default)
    {
        var s = Mark();
        Cuda.Launch(_fConvStep, (qkvDim + 63) / 64, 1, 1, 64,
            new KArg[] { qkv, wt, ring, convOut, chunkLen, dPos, writeIdx0, qkvDim });
        if (Prof) _profRecs.Add(("conv_step", s, Mark()));
    }

    /// <summary>GatedDeltaNet recurrence, one block per v-head. Fuses the per-head
    /// alpha/beta Q8_0 projections internally (alphaW/betaW + n1), so no separate
    /// GEMV launches are needed for them.</summary>
    public void GdnStep(IntPtr convOut, IntPtr z, IntPtr ssmA, IntPtr dtBias,
                        IntPtr ssmNorm, IntPtr alphaW, IntPtr betaW, long alphaRowBytes,
                        IntPtr n1, int hidden, IntPtr state, IntPtr gated,
                        int chunkLen, int qkDim, int vDim, int zDim,
                        int numHeads, int numKHeads, int headKDim, int headVDim, float eps)
    {
        var s = Mark();
        Cuda.Launch(_fGdnStep, numHeads, 1, 1, headVDim,
            new KArg[] { convOut, z, ssmA, dtBias, ssmNorm, alphaW, betaW, alphaRowBytes, n1, hidden,
                        state, gated, chunkLen, qkDim, vDim, zDim, numHeads, numKHeads, headKDim, headVDim, eps });
        if (Prof) _profRecs.Add(("gdn_step", s, Mark()));
    }

    /// <summary>
    /// Chunked GDN for the batched prefill path: precomputes the token-independent
    /// q/k norms (gdn_norm) and decay/beta scalars (gdn_ab) in chunk-parallel
    /// kernels — bit-identical to the fused computation inside gdn_step — then runs
    /// the slimmed recurrence gdn_step2 (one block reduce per token instead of
    /// five, no per-token weight re-reads). Falls back to the fused gdn_step for
    /// configs outside the 128/128/2560 fast path.
    /// </summary>
    public void GdnStepPrep(IntPtr convOut, IntPtr qkN, IntPtr decayBuf, IntPtr betaBuf,
                            IntPtr z, IntPtr ssmA, IntPtr dtBias, IntPtr ssmNorm,
                            IntPtr alphaW, IntPtr betaW, long alphaRowBytes,
                            IntPtr wdeqA, IntPtr wdeqB,
                            IntPtr n1, int hidden, IntPtr state, IntPtr gated, IntPtr gated16,
                            int chunkLen, int qkDim, int vDim, int zDim,
                            int numHeads, int numKHeads, int headKDim, int headVDim, float eps)
    {
        if (headKDim != 128 || headVDim != 128 || hidden != 2560)
        {
            GdnStep(convOut, z, ssmA, dtBias, ssmNorm, alphaW, betaW, alphaRowBytes, n1, hidden,
                    state, gated, chunkLen, qkDim, vDim, zDim, numHeads, numKHeads, headKDim, headVDim, eps);
            return;
        }
        var s = Mark();
        Cuda.Launch(_fGdnNorm, chunkLen * numKHeads, 1, 1, 128,
            new KArg[] { convOut, qkN, chunkLen, qkDim, vDim, numKHeads, eps });
        if (Prof) _profRecs.Add(("gdn_norm", s, Mark()));
        // Dequant the per-head Q8_0 alpha/beta projections to f32 once per layer
        // (bit-identical single FMUL each), so gdn_ab reads plain f32 weights.
        int nw = numHeads * hidden;
        s = Mark();
        Cuda.Launch(_fGdnWdeq, (nw + 255) / 256, 1, 1, 256,
            new KArg[] { alphaW, betaW, alphaRowBytes, wdeqA, wdeqB, nw, hidden });
        if (Prof) _profRecs.Add(("gdn_wdeq", s, Mark()));
        s = Mark();
        if ((numHeads & 3) == 0)
        {
            if (chunkLen >= 128)
            {
                // Persistent: (numHeads/4)*5 blocks hold their 4 heads' weight rows
                // in registers once and stream 4-token tiles (stride 5); the 8
                // blocks sharing a substream co-stage each n1 tile through L2.
                // Weight L2 traffic ~262 MB -> ~3 MB per launch; bit-identical.
                Cuda.Launch(_fGdnAb4p, (numHeads / 4) * 5, 1, 1, 512,
                    new KArg[] { wdeqA, wdeqB, n1, ssmA, dtBias, decayBuf, betaBuf, chunkLen, hidden, numHeads });
            }
            else
            {
                // 4-token x 4-head blocks: n1 tile staged in smem, weights amortized
                // over 4 tokens (~4x less L2 traffic); bit-identical to gdn_ab.
                Cuda.Launch(_fGdnAb4, numHeads / 4, (chunkLen + 3) / 4, 1, 512,
                    new KArg[] { wdeqA, wdeqB, n1, ssmA, dtBias, decayBuf, betaBuf, chunkLen, hidden, numHeads });
            }
        }
        else
        {
            Cuda.Launch(_fGdnAb, chunkLen * numHeads, 1, 1, 128,
                new KArg[] { wdeqA, wdeqB, n1, ssmA, dtBias, decayBuf, betaBuf, chunkLen, hidden, numHeads });
        }
        if (Prof) _profRecs.Add(("gdn_ab", s, Mark()));
        s = Mark();
        // gdn_step2 writes the f16 gated output directly (gated16), skipping the
        // f32 gated row + a separate f32->f16 pass (bit-identical).
        Cuda.Launch(_fGdnStep2, numHeads, 1, 1, headVDim,
            new KArg[] { qkN, decayBuf, betaBuf, convOut, z, ssmNorm, state, gated16,
                        chunkLen, qkDim, vDim, zDim, numHeads, numKHeads, headKDim, headVDim, eps });
        if (Prof) _profRecs.Add(("gdn_step2", s, Mark()));
    }

    public void GdnAbDeqF16(IntPtr alphaW, IntPtr betaW, long rowBytes, IntPtr outW16, int numHeads, int hidden)
    {
        int total = 2 * numHeads * hidden;
        Cuda.Launch(_fGdnAbDeqF16, (total + 255) / 256, 1, 1, 256,
            new KArg[] { alphaW, betaW, rowBytes, outW16, numHeads, hidden });
    }

    /// <summary>Chunkwise Parallel Gated DeltaNet (sm_75 Tensor Core WY representation).</summary>
    public void GdnChunked(IntPtr convOut, IntPtr qkN, IntPtr abBuf, IntPtr gBuf, IntPtr betaBuf,
                           IntPtr gammaBuf, IntPtr mBuf, IntPtr uBuf, IntPtr wBuf,
                           IntPtr abW16, IntPtr n1x16, IntPtr z, IntPtr ssmA, IntPtr dtBias, IntPtr ssmNorm,
                           IntPtr state, IntPtr gated16,
                           int chunkLen, int hidden, int qkDim, int vDim, int zDim,
                           int numHeads, int numKHeads, float eps,
                           IntPtr zI32 = default, IntPtr zXScale = default, IntPtr zWScale = default,
                           bool sigGate = false, bool baOrder = false)
    {
        var s = Mark();
        Cuda.Launch(_fGdnNorm, chunkLen * numKHeads, 1, 1, 128,
            new KArg[] { convOut, qkN, chunkLen, qkDim, vDim, numKHeads, eps });
        if (Prof) _profRecs.Add(("gdn_norm", s, Mark()));

        s = Mark();
        Cuda.GemmF16F32(n1x16, abW16, abBuf, chunkLen, 2 * numHeads, hidden);
        int nAB = chunkLen * numHeads;
        Cuda.Launch(baOrder ? _fGdnBaAct : _fGdnAbAct, (nAB + 255) / 256, 1, 1, 256,
            new KArg[] { abBuf, ssmA, dtBias, gBuf, betaBuf, chunkLen, numHeads });
        if (Prof) _profRecs.Add(("gdn_ab_gemm", s, Mark()));

        int numChunks = (chunkLen + 63) / 64;
        s = Mark();
        Cuda.Launch(_fGdnChunkWy, numChunks, numHeads, 1, 128, 26624,
            new KArg[] { qkN, gBuf, betaBuf, convOut, gammaBuf, mBuf, uBuf, wBuf,
                         chunkLen, qkDim, vDim, numHeads, numKHeads });
        if (Prof) _profRecs.Add(("gdn_chunk_wy", s, Mark()));

        s = Mark();
        Cuda.Launch(sigGate ? _fGdnChunkScanSig : _fGdnChunkScan, numHeads, 1, 1, 256, 50176,
            new KArg[] { qkN, gammaBuf, mBuf, uBuf, wBuf, z, zI32, zXScale, zWScale, ssmNorm, state, gated16,
                         chunkLen, numChunks, numHeads, numKHeads, zDim, eps });
        if (Prof) _profRecs.Add(("gdn_chunk_scan", s, Mark()));
    }

    public void Deint(IntPtr qf, IntPtr q, IntPtr gate, int chunkLen, int heads, int headDim)
    {
        int total = chunkLen * heads * headDim;
        int grid = Math.Min((total + 255) / 256, 1024);
        var s = Mark();
        Cuda.Launch(_fDeint, grid, 1, 1, 256, new KArg[] { qf, q, gate, chunkLen, heads, headDim });
        if (Prof) _profRecs.Add(("deint", s, Mark()));
    }

    /// <summary>In-place per-head RMSNorm + NeoX partial RoPE; pos = posBase + t.</summary>
    public void QkNormRope(IntPtr x, IntPtr normW, IntPtr freqs, int posBase, int chunkLen, int heads,
                           int headDim, int ropeHalf, float eps)
    {
        var s = Mark();
        Cuda.Launch(_fQkNormRope, chunkLen * heads, 1, 1, headDim,
            new KArg[] { x, normW, freqs, posBase, chunkLen, heads, headDim, ropeHalf, eps });
        if (Prof) _profRecs.Add(("qknorm_rope", s, Mark()));
    }

    /// <summary>In-place per-head RMSNorm + NeoX partial RoPE with arbitrary headStride (512 for interleaved qf).</summary>
    public void QkNormRopeStrided(IntPtr x, IntPtr normW, IntPtr freqs, IntPtr dPos, int posBase, int chunkLen,
                                  int heads, int headDim, int headStride, int ropeHalf, float eps)
    {
        var s = Mark();
        Cuda.Launch(_fQkNormRopeStrided, chunkLen * heads, 1, 1, headDim,
            new KArg[] { x, normW, freqs, dPos, posBase, chunkLen, heads, headDim, headStride, ropeHalf, eps });
        if (Prof) _profRecs.Add(("qknorm_rope", s, Mark()));
    }

    public void KvAppendPaged(IntPtr k, IntPtr v, IntPtr devPagesK, IntPtr devPagesV, IntPtr dPos, int posBase,
                              int chunkLen, int kvHeads, int headDim)
    {
        long total = (long)chunkLen * kvHeads * headDim;
        int grid = (int)Math.Min((total + 255) / 256, 2048);
        var s = Mark();
        Cuda.Launch(_fKvAppendPaged, grid, 1, 1, 256,
            new KArg[] { k, v, devPagesK, devPagesV, dPos, posBase, chunkLen, kvHeads, headDim });
        if (Prof) _profRecs.Add(("kv_append", s, Mark()));
    }

    public void FlashDecode(IntPtr q, int qStride, IntPtr devPagesK, IntPtr devPagesV, IntPtr partial,
                            IntPtr gateBase, int gateStride, IntPtr outBuf, IntPtr dPos, int startPos,
                            int heads, int kvHeads, float scale)
    {
        var s = Mark();
        Cuda.Launch(_fFlashDecodeSplit, 16, heads, 1, 256,
            new KArg[] { q, qStride, devPagesK, devPagesV, partial, dPos, startPos, heads, kvHeads, scale });
        Cuda.Launch(_fFlashDecodeReduce, heads, 1, 1, 256,
            new KArg[] { partial, gateBase, gateStride, outBuf, heads });
        if (Prof) _profRecs.Add(("flash_decode", s, Mark()));
    }

    public void FlashAttnPrefill(IntPtr qf, IntPtr devPagesK, IntPtr devPagesV, IntPtr out16,
                                 int pos, int m, int heads, int kvHeads, float scale)
    {
        var s = Mark();
        Cuda.Launch(_fFlashAttnPrefill, (m + 31) / 32, heads, 1, 128,
            new KArg[] { qf, devPagesK, devPagesV, out16, pos, m, heads, kvHeads, scale });
        if (Prof) _profRecs.Add(("flash_attn_prefill", s, Mark()));
    }

    public void KvAppend(IntPtr k, IntPtr v, IntPtr cacheK, IntPtr cacheV, int posBase, int chunkLen,
                         int kvHeads, int headDim, long maxSeq)
    {
        long total = (long)chunkLen * kvHeads * headDim;
        int grid = (int)Math.Min((total + 255) / 256, 2048);
        var s = Mark();
        Cuda.Launch(_fKvAppend, grid, 1, 1, 256,
            new KArg[] { k, v, cacheK, cacheV, posBase, chunkLen, kvHeads, headDim, maxSeq });
        if (Prof) _profRecs.Add(("kv_append", s, Mark()));
    }

    /// <summary>Causal GQA attention with fused sigmoid output gate.</summary>
    public void AttnFwd(IntPtr q, IntPtr gate, IntPtr cacheK, IntPtr cacheV, IntPtr outBuf,
                        int startPos, int chunkLen, long maxSeq, int heads, int kvHeads, int headDim, float scale)
    {
        // layout: qh(headDim) + scores(maxSeq) + accw(8*headDim) + red(8); 256 threads
        int shared = (headDim + (int)maxSeq + 8 * headDim + 8) * 4;
        var s = Mark();
        Cuda.Launch(_fAttnFwd, chunkLen * heads, 1, 1, 256, shared,
            new KArg[] { q, gate, cacheK, cacheV, outBuf, startPos, chunkLen, maxSeq, heads, kvHeads, headDim, scale });
        if (Prof) _profRecs.Add(("attn_fwd", s, Mark()));
    }

    /// <summary>Causal softmax over batched-prefill QK scores (f32 -&gt; f16 probs,
    /// columns past each token's position masked to zero). One block per row.
    /// `ldp` is the padded row stride (>= nCols, 128 B aligned) of the scores and
    /// probs buffers; only the first nCols columns of each row are read/written.</summary>
    public void AttnSoftmaxMask(IntPtr scores, IntPtr probsHi, IntPtr probsLo, int m, int nCols, int pos, int heads, long ldp)
    {
        if (nCols > 16 * 256) throw new InvalidOperationException($"attn_softmax_mask: nCols {nCols} > 4096");
        var s = Mark();
        Cuda.Launch(_fAttnSoftmaxMask, heads * m, 1, 1, 256, 0,
            new KArg[] { scores, probsHi, probsLo, m, nCols, pos, ldp });
        if (Prof) _profRecs.Add(("attn_softmax", s, Mark()));
    }

    /// <summary>dst[i] = f16(out[i] * sigmoid(gate[i])) for n elements (n % 8 == 0).</summary>
    public void GateMulF16(IntPtr outBuf, IntPtr gate, IntPtr dst, long n)
    {
        var s = Mark();
        int grid = (int)(((n >> 3) + 255) / 256);
        Cuda.Launch(_fGateMulF16, grid, 1, 1, 256, new KArg[] { outBuf, gate, dst, n });
        if (Prof) _profRecs.Add(("gate_mul_f16", s, Mark()));
    }

    public void SiluMul(IntPtr g, IntPtr u, IntPtr outBuf, IntPtr out16, long n)
    {
        int grid = (int)Math.Min((n + 255) / 256, 2048);
        var s = Mark();
        Cuda.Launch(_fSiluMul, grid, 1, 1, 256, new KArg[] { g, u, outBuf, out16, n });
        if (Prof) _profRecs.Add(("silu_mul", s, Mark()));
    }

    public void AddInplace(IntPtr x, IntPtr y, long n)
    {
        int grid = (int)Math.Min((n + 255) / 256, 2048);
        var s = Mark();
        Cuda.Launch(_fAdd, grid, 1, 1, 256, new KArg[] { x, y, n });
        if (Prof) _profRecs.Add(("add_inplace", s, Mark()));
    }

    public void Argmax(IntPtr logits, int n, IntPtr outIdx, IntPtr outVal)
    {
        var s = Mark();
        Cuda.Launch(_fArgmax, 1, 1, 1, 1024, new KArg[] { logits, n, outIdx, outVal });
        if (Prof) _profRecs.Add(("argmax", s, Mark()));
    }

    // ---- batched-prefill GEMM path ----
    // Per-token GEMVs re-stream every weight once per prompt token. The batched
    // path instead dequantizes each weight tensor to f16 in a reusable scratch
    // buffer and runs cuBLAS GemmEx (f16 inputs, f32 accumulate/output — the T4
    // tensor-core path) once per chunk, streaming weights ~chunk x fewer times.

    /// <summary>Device buffer holding the f16 dequant scratch (sized for the largest GEMM weight tensor).</summary>
    public void SetGemmScratch(IntPtr buf, long bytes) { _gemmScratch = buf; _gemmScratchCap = bytes; }

    /// <summary>Enable dequant/GEMM stream overlap by providing the second
    /// ping-pong scratch buffer (same size as the first). Bit-identical to the
    /// single-stream path: events order every dequant before its GEMM and every
    /// buffer reuse after the GEMM that read it.</summary>
    public void SetGemmScratch2(IntPtr buf, long bytes) { _gemmScratch2 = buf; }

    void EnsureOvEvents()
    {
        if (_ovEventsReady) return;
        for (int i = 0; i < 16; i++) { _ovDeqDone[i] = Cuda.CreateEvent(); _ovGemmDone[i] = Cuda.CreateEvent(); }
        _ovEventsReady = true;
    }

    /// <summary>Profiler mark recorded on an arbitrary stream.</summary>
    IntPtr MarkOn(IntPtr stream)
    {
        if (!Prof) return IntPtr.Zero;
        ProfEnsure();
        if (_pevN >= _pev.Length) throw new InvalidOperationException("profiler event pool exhausted");
        IntPtr e = _pev[_pevN++];
        Cuda.RecordEventOn(e, stream);
        return e;
    }

    /// <summary>dst[i] = f16(src[i]) for n elements (n % 8 == 0).</summary>
    public void F32ToF16(IntPtr src, IntPtr dst, long n)
    {
        var s = Mark();
        int grid = (int)(((n >> 3) + 255) / 256);
        Cuda.Launch(_gF32ToF16, grid, 1, 1, 256, new KArg[] { src, dst, n });
        if (Prof) _profRecs.Add(("f32_to_f16", s, Mark()));
    }

    /// <summary>
    /// hi[i] = f16(src[i]), lo[i] = f16(src[i] - f32(hi[i])) for n elements
    /// (n % 8 == 0). hi + lo ~= src with error <= 2^-22 |src|, so a pair of
    /// f16 GEMMs (beta 0 then 1) reproduces an f32-input GEMM on tensor cores.
    /// </summary>
    public void F32ToF16Split(IntPtr src, IntPtr hi, IntPtr lo, long n)
    {
        var s = Mark();
        int grid = (int)(((n >> 3) + 255) / 256);
        Cuda.Launch(_gF32ToF16Split, grid, 1, 1, 256, new KArg[] { src, hi, lo, n });
        if (Prof) _profRecs.Add(("f32_to_f16_split", s, Mark()));
    }

    /// <summary>
    /// Dequantize t into the f16 scratch buffer and return it. Supports the prefill
    /// GEMM weight set: Q4_0/Q4_1 plane layouts and native Q5_K. Dequant math is an
    /// exact mirror of qvalue_at() in fwd.cu (f32), rounded once to f16 on store.
    /// </summary>
    public IntPtr DequantTo16(TensorView t)
    {
        long elems = (long)t.Rows * t.Cols;
        if (elems * 2 > _gemmScratchCap)
            throw new InvalidOperationException($"gemm scratch too small for {t.Name}: {elems * 2} B > {_gemmScratchCap} B");
        var s = Mark();
        DeqLaunch(t, _gemmScratch, Cuda.Stream);
        if (Prof) _profRecs.Add(($"deq16 {t.Name}", s, Mark()));
        return _gemmScratch;
    }

    /// <summary>Launch the dequant kernel for t into dst on the given stream
    /// (no size check — callers validate). Same kernel/args either way, so the
    /// overlap path produces bit-identical weights.</summary>
    void DeqLaunch(TensorView t, IntPtr dst, IntPtr stream)
    {
        if (t.PlaneMode == 1 && t.Type == GgmlType.Q4_0)
        {
            long n = (long)t.Rows * (t.Cols >> 3);
            Cuda.LaunchOn(stream, _gDeqQ40, (int)((n + 255) / 256), 1, 1, 256, new KArg[] { t.PQ, t.PSC, dst, t.Rows, t.Cols });
        }
        else if (t.PlaneMode == 2 && t.Type == GgmlType.Q4_1)
        {
            long n = (long)t.Rows * (t.Cols >> 3);
            Cuda.LaunchOn(stream, _gDeqQ41, (int)((n + 255) / 256), 1, 1, 256, new KArg[] { t.PQ, t.PSC, dst, t.Rows, t.Cols });
        }
        else if (t.Type == GgmlType.Q5_K && t.PlaneMode == 0)
        {
            long n = (long)t.Rows * (t.Cols >> 8);
            Cuda.LaunchOn(stream, _gDeqQ5K, (int)((n + 7) / 8), 1, 1, 256, new KArg[] { t.Dev, dst, t.Rows, t.Cols, t.RowBytes });
        }
        else if (t.PlaneMode == 5 && t.Type == GgmlType.Q6_K)
        {
            long n = (long)t.Rows * (t.Cols >> 3);
            Cuda.LaunchOn(stream, _gDeqQ6K2P, (int)((n + 255) / 256), 1, 1, 256, new KArg[] { t.PQ, t.PSC, dst, t.Rows, t.Cols });
        }
        else if (t.Type == GgmlType.Q8_0 && t.PlaneMode == 6)
        {
            long n = (long)t.Rows * (t.Cols >> 4);
            Cuda.LaunchOn(stream, _q4DeqQ80_2PF16, (int)((n + 255) / 256), 1, 1, 256, new KArg[] { t.PQ, t.PSC, dst, t.Rows, t.Cols });
        }
        else if (t.Type == GgmlType.Q8_0 && t.PlaneMode == 0)
        {
            long n = (long)t.Rows * (t.Cols >> 3);
            Cuda.LaunchOn(stream, _gDeqQ80, (int)((n + 255) / 256), 1, 1, 256, new KArg[] { t.Dev, dst, t.Rows, t.Cols, t.RowBytes });
        }
        else if (t.Type == GgmlType.Q4_K && t.PlaneMode == 0)
        {
            long n = (long)t.Rows * (t.Cols >> 8);
            Cuda.LaunchOn(stream, _gDeqQ4K, (int)((n + 255) / 256), 1, 1, 256, new KArg[] { t.Dev, dst, t.Rows, t.Cols, t.RowBytes });
        }
        else if (t.Type == GgmlType.IQ4_XS && t.PlaneMode == 0)
        {
            long n = (long)t.Rows * (t.Cols >> 8);
            Cuda.LaunchOn(stream, _gDeqIq4Xs, (int)((n + 255) / 256), 1, 1, 256, new KArg[] { t.Dev, dst, t.Rows, t.Cols, t.RowBytes });
        }
        else if (t.Type == GgmlType.BF16 && t.PlaneMode == 0)
        {
            long n = (long)t.Rows * (t.Cols >> 3);
            Cuda.LaunchOn(stream, _gDeqBf16, (int)((n + 255) / 256), 1, 1, 256, new KArg[] { t.Dev, dst, t.Rows, t.Cols, t.RowBytes });
        }
        else if (t.Type == GgmlType.F32 && t.PlaneMode == 0 && ((t.Rows * (long)t.Cols) & 7) == 0)
        {
            long n = (long)t.Rows * t.Cols;
            Cuda.LaunchOn(stream, _gF32ToF16, (int)(((n >> 3) + 255) / 256), 1, 1, 256, new KArg[] { t.Dev, dst, n });
        }
        else throw new NotSupportedException($"no f16 dequant for {t.Name} ({t.Type}, plane {t.PlaneMode})");
    }

    /// <summary>
    /// Y[m, t.Rows] (f32) = X[m, t.Cols] (f16) @ dequant(t)[t.Rows, t.Cols]^T with f32
    /// accumulation (cuBLAS GemmEx tensor cores). The weight is dequantized to the
    /// scratch buffer immediately before the GEMM. With a second scratch configured
    /// (SetGemmScratch2), the dequant runs one GEMM ahead on Cuda.Stream2 so the
    /// memory-bound dequant hides under the compute-bound GEMM (bit-identical).
    /// </summary>
    public void GemmBatched(TensorView t, IntPtr x16, IntPtr y32, int m)
    {
        if (t.Type == GgmlType.F16 && t.PlaneMode == 0)
        {
            var sg0 = Mark();
            Cuda.GemmF16F32(x16, t.Dev, y32, m, t.Rows, t.Cols);
            if (Prof) _profRecs.Add(($"gemm {t.Name} {m}x{t.Rows}x{t.Cols}", sg0, Mark()));
            return;
        }
        if (DeqOverlap)
        {
            long elems = (long)t.Rows * t.Cols;
            if (elems * 2 > _gemmScratchCap)
                throw new InvalidOperationException($"gemm scratch too small for {t.Name}: {elems * 2} B > {_gemmScratchCap} B");
            int s = _ovSeq++;
            IntPtr w16 = (s & 1) == 0 ? _gemmScratch : _gemmScratch2;
            EnsureOvEvents();
            // Buffer (s&1) was last read by GEMM s-2; don't overwrite it until then.
            // (Slot (s-2)&15 was recorded by gemm(s-2) two enqueue iterations ago;
            //  for s < 2 the buffer has never been read.)
            if (s >= 2) Cuda.StreamWaitEvent(Cuda.Stream2, _ovGemmDone[(s - 2) & 15]);
            IntPtr ds = MarkOn(Cuda.Stream2);
            DeqLaunch(t, w16, Cuda.Stream2);
            IntPtr de = MarkOn(Cuda.Stream2);
            Cuda.RecordEventOn(_ovDeqDone[s & 15], Cuda.Stream2);
            // Main stream: GEMM s waits for its weight buffer, then runs.
            Cuda.StreamWaitEvent(Cuda.Stream, _ovDeqDone[s & 15]);
            var gs = Mark();
            Cuda.GemmF16F32(x16, w16, y32, m, t.Rows, t.Cols);
            Cuda.RecordEventOn(_ovGemmDone[s & 15], Cuda.Stream);
            if (Prof) { _profRecs.Add(($"deq16 {t.Name}", ds, de)); _profRecs.Add(($"gemm {t.Name} {m}x{t.Rows}x{t.Cols}", gs, Mark())); }
            return;
        }
        IntPtr w16s = DequantTo16(t);
        var sg = Mark();
        Cuda.GemmF16F32(x16, w16s, y32, m, t.Rows, t.Cols);
        if (Prof) _profRecs.Add(($"gemm {t.Name} {m}x{t.Rows}x{t.Cols}", sg, Mark()));
    }

    // ---- W8A8 INT8 Prefill helpers ----

    public void EnsureRowScales(TensorView t)
    {
        if (t.WScale != IntPtr.Zero) return;
        t.WScale = Cuda.Alloc((long)t.Rows * 4);
        t.WInvScale = Cuda.Alloc((long)t.Rows * 4);
        if (t.PlaneMode == 1 && t.Type == GgmlType.Q4_0)
            Cuda.Launch(_gRowScaleQ40, t.Rows, 1, 1, 256, new KArg[] { t.PQ, t.PSC, t.WScale, t.WInvScale, t.Rows, t.Cols });
        else if (t.PlaneMode == 2 && t.Type == GgmlType.Q4_1)
            Cuda.Launch(_gRowScaleQ41, t.Rows, 1, 1, 256, new KArg[] { t.PQ, t.PSC, t.WScale, t.WInvScale, t.Rows, t.Cols });
        else if (t.Type == GgmlType.Q5_K && t.PlaneMode == 0)
            Cuda.Launch(_gRowScaleQ5K, t.Rows, 1, 1, 256, new KArg[] { t.Dev, t.WScale, t.WInvScale, t.Rows, t.Cols, t.RowBytes });
        else
            throw new NotSupportedException($"no INT8 row-scale kernel for {t.Name} ({t.Type}, plane {t.PlaneMode})");
    }

    void DeqLaunchI8(TensorView t, IntPtr dst, IntPtr stream)
    {
        if (t.PlaneMode == 1 && t.Type == GgmlType.Q4_0)
        {
            long n = (long)t.Rows * (t.Cols >> 3);
            Cuda.LaunchOn(stream, _gDeqQ40I8, (int)((n + 255) / 256), 1, 1, 256, new KArg[] { t.PQ, t.PSC, t.WInvScale, dst, t.Rows, t.Cols });
        }
        else if (t.PlaneMode == 2 && t.Type == GgmlType.Q4_1)
        {
            long n = (long)t.Rows * (t.Cols >> 3);
            Cuda.LaunchOn(stream, _gDeqQ41I8, (int)((n + 255) / 256), 1, 1, 256, new KArg[] { t.PQ, t.PSC, t.WInvScale, dst, t.Rows, t.Cols });
        }
        else if (t.Type == GgmlType.Q5_K && t.PlaneMode == 0)
        {
            long n = (long)t.Rows * (t.Cols >> 8);
            Cuda.LaunchOn(stream, _gDeqQ5KI8, (int)((n + 255) / 256), 1, 1, 256, new KArg[] { t.Dev, t.WInvScale, dst, t.Rows, t.Cols, t.RowBytes });
        }
        else throw new NotSupportedException($"no i8 dequant for {t.Name} ({t.Type}, plane {t.PlaneMode})");
    }

    public void GemmBatchedI8(TensorView t, IntPtr x8, IntPtr y32, int m)
    {
        long elems = (long)t.Rows * t.Cols;
        if (elems > _gemmScratchCap)
            throw new InvalidOperationException($"gemm scratch too small for i8 {t.Name}: {elems} B > {_gemmScratchCap} B");
        if (DeqOverlap)
        {
            int s = _ovSeq++;
            IntPtr w8 = (s & 1) == 0 ? _gemmScratch : _gemmScratch2;
            EnsureOvEvents();
            if (s >= 2) Cuda.StreamWaitEvent(Cuda.Stream2, _ovGemmDone[(s - 2) & 15]);
            IntPtr ds = MarkOn(Cuda.Stream2);
            DeqLaunchI8(t, w8, Cuda.Stream2);
            IntPtr de = MarkOn(Cuda.Stream2);
            Cuda.RecordEventOn(_ovDeqDone[s & 15], Cuda.Stream2);
            Cuda.StreamWaitEvent(Cuda.Stream, _ovDeqDone[s & 15]);
            var gs = Mark();
            Cuda.GemmI8I32(x8, w8, y32, m, t.Rows, t.Cols);
            Cuda.RecordEventOn(_ovGemmDone[s & 15], Cuda.Stream);
            if (Prof) { _profRecs.Add(($"deq8 {t.Name}", ds, de)); _profRecs.Add(($"gemm8 {t.Name} {m}x{t.Rows}x{t.Cols}", gs, Mark())); }
            return;
        }
        var sd = Mark();
        DeqLaunchI8(t, _gemmScratch, Cuda.Stream);
        if (Prof) _profRecs.Add(($"deq8 {t.Name}", sd, Mark()));
        var sg = Mark();
        Cuda.GemmI8I32(x8, _gemmScratch, y32, m, t.Rows, t.Cols);
        if (Prof) _profRecs.Add(($"gemm8 {t.Name} {m}x{t.Rows}x{t.Cols}", sg, Mark()));
    }

    public void RmsNormI8(IntPtr x, IntPtr w, IntPtr outBuf, IntPtr out16, IntPtr out8, IntPtr xScale, int rows, int n, float eps)
    {
        var s = Mark();
        Cuda.Launch(_fRmsnormI8, rows, 1, 1, 256, new KArg[] { x, w, outBuf, out16, out8, xScale, rows, n, eps });
        if (Prof) _profRecs.Add(("rmsnorm_i8", s, Mark()));
    }

    public void AddRmsNormI32I8(IntPtr x, IntPtr yI32, IntPtr yXScale, IntPtr yWScale, IntPtr w,
                                IntPtr outBuf, IntPtr out16, IntPtr out8, IntPtr xScale, int rows, int n, float eps)
    {
        var s = Mark();
        Cuda.Launch(_fAddRmsnormI32I8, rows, 1, 1, 1024, n * 4,
            new KArg[] { x, yI32, yXScale, yWScale, w, outBuf, out16, out8, xScale, rows, n, eps });
        if (Prof) _profRecs.Add(("add_rmsnorm_i8", s, Mark()));
    }

    public void SiluMulI32I8(IntPtr gI32, IntPtr uI32, IntPtr xScale, IntPtr wScaleG, IntPtr wScaleU,
                             IntPtr out8, IntPtr outScale, int m, int cols)
    {
        var s = Mark();
        Cuda.Launch(_fSiluMulI32I8, m, 1, 1, 256, cols * 4,
            new KArg[] { gI32, uI32, xScale, wScaleG, wScaleU, out8, outScale, m, cols });
        if (Prof) _profRecs.Add(("silu_mul_i8", s, Mark()));
    }

    public void ConvStepI32(IntPtr qkvI32, IntPtr xScale, IntPtr wScale, IntPtr wt, IntPtr ring,
                            IntPtr convOut, int chunkLen, int writeIdx0, int qkvDim)
    {
        var s = Mark();
        Cuda.Launch(_fConvStepI32, (qkvDim + 63) / 64, 1, 1, 64,
            new KArg[] { qkvI32, xScale, wScale, wt, ring, convOut, chunkLen, writeIdx0, qkvDim });
        if (Prof) _profRecs.Add(("conv_step_i32", s, Mark()));
    }

    public void QkNormRopeStridedI32(IntPtr xI32, IntPtr xScale, IntPtr wScale, IntPtr xOut, IntPtr normW,
                                     IntPtr freqs, int posBase, int chunkLen, int heads, int headDim,
                                     int headStride, int ropeHalf, float eps)
    {
        var s = Mark();
        Cuda.Launch(_fQkNormRopeStridedI32, chunkLen * heads, 1, 1, headDim,
            new KArg[] { xI32, xScale, wScale, xOut, normW, freqs, posBase, chunkLen, heads, headDim, headStride, ropeHalf, eps });
        if (Prof) _profRecs.Add(("qknorm_rope_i32", s, Mark()));
    }

    public void KvAppendPagedI32(IntPtr k, IntPtr vI32, IntPtr xScale, IntPtr vWScale,
                                 IntPtr devPagesK, IntPtr devPagesV, int posBase, int chunkLen, int kvHeads, int headDim)
    {
        long total = (long)chunkLen * kvHeads * headDim;
        int grid = (int)Math.Min((total + 255) / 256, 2048);
        var s = Mark();
        Cuda.Launch(_fKvAppendPagedI32, grid, 1, 1, 256,
            new KArg[] { k, vI32, xScale, vWScale, devPagesK, devPagesV, posBase, chunkLen, kvHeads, headDim });
        if (Prof) _profRecs.Add(("kv_append_i32", s, Mark()));
    }

    public void F16ToI8Row(IntPtr src, IntPtr dst, IntPtr xScale, int m, int cols)
    {
        var s = Mark();
        Cuda.Launch(_gF16ToI8Row, m, 1, 1, 256, new KArg[] { src, dst, xScale, m, cols });
        if (Prof) _profRecs.Add(("f16_to_i8", s, Mark()));
    }

    // ---- Q8_1 + __dp4a Decode GEMV suite ----

    public void QuantizeX(IntPtr x, IntPtr xqEo, IntPtr xqSeq, IntPtr xmeta, int cols)
    {
        int nB = cols >> 5;
        var s = Mark();
        Cuda.Launch(_quantizeQ8_1, (nB + 7) / 8, 1, 1, 256, new KArg[] { x, xqEo, xqSeq, xmeta, cols });
        if (Prof) _profRecs.Add(($"quant_x {cols}", s, Mark()));
    }

    public void RmsNormQ8(IntPtr x, IntPtr w, IntPtr outBuf, IntPtr xqEo, IntPtr xqSeq, IntPtr xmeta, int n, float eps)
    {
        var s = Mark();
        Cuda.Launch(_fRmsnormQ8, 1, 1, 1, 256, n * 4, new KArg[] { x, w, outBuf, xqEo, xqSeq, xmeta, n, eps });
        if (Prof) _profRecs.Add(("rmsnorm_q8", s, Mark()));
    }

    public void AddRmsNormQ8(IntPtr x, IntPtr y, IntPtr w, IntPtr outBuf, IntPtr xqEo, IntPtr xqSeq, IntPtr xmeta, int n, float eps)
    {
        var s = Mark();
        Cuda.Launch(_fAddRmsnormQ8, 1, 1, 1, 1024, n * 4, new KArg[] { x, y, w, outBuf, xqEo, xqSeq, xmeta, n, eps });
        if (Prof) _profRecs.Add(("add_rmsnorm_q8", s, Mark()));
    }

    public void Tp2AllReduceRmsNormQ8(IntPtr x, IntPtr w, IntPtr outBuf, IntPtr xqEo, IntPtr xqSeq, IntPtr xmeta,
        IntPtr hostBuf0, IntPtr hostBuf1, IntPtr seq0, IntPtr seq1, IntPtr dEpoch, int rank, int slot, int n, float eps)
    {
        var s = Mark();
        Cuda.Launch(_fTp2ArRmsQ8, 1, 1, 1, 256, n * 4,
            new KArg[] { x, w, outBuf, xqEo, xqSeq, xmeta, hostBuf0, hostBuf1, seq0, seq1, dEpoch, rank, slot, n, eps });
        if (Prof) _profRecs.Add(("tp2_ar_rmsnorm_q8", s, Mark()));
    }

    public void Tp2AllReduceRmsNorm(IntPtr x, IntPtr w, IntPtr outBuf, IntPtr out16,
        IntPtr hostBuf0, IntPtr hostBuf1, IntPtr seq0, IntPtr seq1, IntPtr dEpoch, int rank, int slot, int n, float eps)
    {
        var s = Mark();
        Cuda.Launch(_fTp2ArRms, 1, 1, 1, 256, n * 4,
            new KArg[] { x, w, outBuf, out16, hostBuf0, hostBuf1, seq0, seq1, dEpoch, rank, slot, n, eps });
        if (Prof) _profRecs.Add(("tp2_ar_rmsnorm", s, Mark()));
    }

    public void Tp2AddRmsNormQ8(IntPtr x, IntPtr y, IntPtr w, IntPtr outBuf, IntPtr xqEo, IntPtr xqSeq, IntPtr xmeta,
        IntPtr hostBuf0, IntPtr hostBuf1, IntPtr seq0, IntPtr seq1, IntPtr dEpoch, int rank, int slot, int n, float eps)
    {
        var s = Mark();
        Cuda.Launch(_fTp2AddRmsQ8, 1, 1, 1, 256, n * 4,
            new KArg[] { x, y, w, outBuf, xqEo, xqSeq, xmeta, hostBuf0, hostBuf1, seq0, seq1, dEpoch, rank, slot, n, eps });
        if (Prof) _profRecs.Add(("tp2_add_rmsnorm_q8", s, Mark()));
    }

    public void Tp2AddRmsNorm(IntPtr x, IntPtr y, IntPtr w, IntPtr outBuf, IntPtr out16,
        IntPtr hostBuf0, IntPtr hostBuf1, IntPtr seq0, IntPtr seq1, IntPtr dEpoch, int rank, int slot, int n, float eps)
    {
        var s = Mark();
        Cuda.Launch(_fTp2AddRms, 1, 1, 1, 256, n * 4,
            new KArg[] { x, y, w, outBuf, out16, hostBuf0, hostBuf1, seq0, seq1, dEpoch, rank, slot, n, eps });
        if (Prof) _profRecs.Add(("tp2_add_rmsnorm", s, Mark()));
    }

    public void DeqI32ToF16(IntPtr yI32, IntPtr yXScale, IntPtr yWScale, IntPtr out16, int rows, int n)
    {
        var s = Mark();
        Cuda.Launch(_fDeqI32ToF16, rows, 1, 1, 256, new KArg[] { yI32, yXScale, yWScale, out16, rows, n });
        if (Prof) _profRecs.Add(("deq_i32_to_f16", s, Mark()));
    }

    public void Tp2F32ToF16(IntPtr src, IntPtr dst, long n)
    {
        var s = Mark();
        long n4 = n >> 2;
        int grid = (int)Math.Min(4096, (n4 + 255) / 256);
        Cuda.Launch(_fTp2F32ToF16, grid, 1, 1, 256, new KArg[] { src, dst, n });
        if (Prof) _profRecs.Add(("tp2_f32_to_f16", s, Mark()));
    }

    public void Tp2PfEmbedAdd(IntPtr x, IntPtr peer16, long n)
    {
        var s = Mark();
        long n4 = n >> 2;
        int grid = (int)Math.Min(4096, (n4 + 255) / 256);
        Cuda.Launch(_fTp2PfEmbedAdd, grid, 1, 1, 256, new KArg[] { x, peer16, n });
        if (Prof) _profRecs.Add(("tp2_pf_embed_add", s, Mark()));
    }

    public void Tp2AddF16RmsNormI8(IntPtr x, IntPtr yLocal16, IntPtr yPeer16, IntPtr w, IntPtr outBuf, IntPtr out16, IntPtr out8, IntPtr xScale, int rows, int n, float eps)
    {
        var s = Mark();
        Cuda.Launch(_fTp2AddF16RmsI8, rows, 1, 1, 1024, n * 4,
            new KArg[] { x, yLocal16, yPeer16, w, outBuf, out16, out8, xScale, rows, n, eps });
        if (Prof) _profRecs.Add(("tp2_add_f16_rmsnorm_i8", s, Mark()));
    }

    public void GemvDp4a(TensorView t, IntPtr xqEo, IntPtr xqSeq, IntPtr xmeta, IntPtr y, int rows = -1)
    {
        if (rows < 0) rows = t.Rows;
        var s = Mark();
        if (t.PlaneMode == 1)
        {
            long qrb = t.Cols / 2;
            if (rows <= 2560)
                Cuda.Launch(_dp4aQ4_0_2w, (rows + 3) / 4, 1, 1, 256, new KArg[] { t.PQ, t.PSC, xqEo, xmeta, y, rows, t.Cols, qrb });
            else
                Cuda.Launch(_dp4aQ4_0X2, (rows + 15) / 16, 1, 1, 256, new KArg[] { t.PQ, t.PSC, xqEo, xmeta, y, rows, t.Cols, qrb });
        }
        else if (t.PlaneMode == 2)
        {
            long qrb = t.Cols / 2;
            Cuda.Launch(_dp4aQ4_1_2w, (rows + 3) / 4, 1, 1, 256, new KArg[] { t.PQ, t.PSC, xqEo, xmeta, y, rows, t.Cols, qrb });
        }
        else if (t.Type == GgmlType.Q5_K && t.PlaneMode == 0)
        {
            Cuda.Launch(_dp4aQ5K_2w, (rows + 3) / 4, 1, 1, 256, new KArg[] { t.Dev, xqSeq, xmeta, y, rows, t.Cols, t.RowBytes });
        }
        else if (t.PlaneMode == 5)
        {
            long loRowBytes = t.Cols / 2;
            if ((t.Cols & 15) == 0)
                Cuda.Launch(_dp4aQ6K2PX4, (rows + 31) / 32, 1, 1, 256, new KArg[] { t.PQ, t.PSC, xqSeq, xmeta, y, rows, t.Cols, loRowBytes });
            else
                Cuda.Launch(_dp4aQ6K2PX2, (rows + 15) / 16, 1, 1, 256, new KArg[] { t.PQ, t.PSC, xqSeq, xmeta, y, rows, t.Cols, loRowBytes });
        }
        else
        {
            throw new NotSupportedException($"no dp4a GEMV for {t.Name} ({t.Type}, plane {t.PlaneMode})");
        }
        if (Prof) _profRecs.Add(($"dp4a {t.Name} {t.Type} {rows}x{t.Cols}", s, Mark()));
    }

    public void GemvDp4aSil(TensorView t, IntPtr xqEo, IntPtr xmeta, IntPtr y, IntPtr gate, int rows = -1)
    {
        if (rows < 0) rows = t.Rows;
        var s = Mark();
        Cuda.Launch(_dp4aQ4_0SilX2, (rows + 15) / 16, 1, 1, 256, new KArg[] { t.PQ, t.PSC, xqEo, xmeta, gate, y, rows, t.Cols, (long)(t.Cols / 2) });
        if (Prof) _profRecs.Add(($"dp4aSil {t.Name} {t.Type} {rows}x{t.Cols}", s, Mark()));
    }

    // ---- Qwen4 (qwen4exp) kernels ----

    public void EnsureQwen4()
    {
        if (_q4Mod != IntPtr.Zero) return;
        _q4Mod = Cuda.CompileModule(ReadResource("T4Engine.Kernels.qwen4.cu"), "qwen4");
        _q4QuantBatch = Cuda.GetFunction(_q4Mod, "q4_quantize_x_q8_1_batch", out _);
        _q4GemvQ80 = Cuda.GetFunction(_q4Mod, "q4_gemv_dp4a_q8_0", out _);
        for (int mi = 0; mi < 6; mi++)
        {
            string sfx = $"_m{mi + 1}";
            _q4GemvQ80_2PX2[mi] = Cuda.GetFunction(_q4Mod, "q4_gemv_dp4a_q8_0_2p_x2" + sfx, out _);
            _q4GemvQ80_2PSmall[mi] = Cuda.GetFunction(_q4Mod, "q4_gemv_dp4a_q8_0_2p_small" + sfx, out _);
            _q4GemvQ80_2PMw[mi] = Cuda.GetFunction(_q4Mod, "q4_gemv_dp4a_q8_0_2p_mw" + sfx, out _);
            _q4GemvQ5K[mi] = Cuda.GetFunction(_q4Mod, "q4_gemv_dp4a_q5_k" + sfx, out _);
            _q4GemvQ6K2P[mi] = Cuda.GetFunction(_q4Mod, "q4_gemv_dp4a_q6_k_2p" + sfx, out _);
            _q4HcUpPreGatedQ6K2P[mi] = Cuda.GetFunction(_q4Mod, "q4_hc_up_pregated_q6k_2p" + sfx, out _);
            _q4HcUpPreGatedI8[mi] = Cuda.GetFunction(_q4Mod, "q4_hc_up_pregated_i8" + sfx, out _);
            _q4HcUpPreGatedI8Fast[mi] = Cuda.GetFunction(_q4Mod, "q4_hc_up_pregated_i8_fast" + sfx, out _);
            _q4HcDownSiluQ8[mi] = Cuda.GetFunction(_q4Mod, "q4_hc_down_silu_q8" + sfx, out _);
            _q4GemvF16Mw[mi] = Cuda.GetFunction(_q4Mod, "q4_gemv_f16_mw" + sfx, out _);
            _q4ShGateUpSiluQ82P[mi] = Cuda.GetFunction(_q4Mod, "q4_sh_gate_up_silu_q8_2p" + sfx, out _);
        }
        _q4RepackHcUpI8 = Cuda.GetFunction(_q4Mod, "q4_repack_hcup_q6k_to_i8", out _);
        _q4Q6K2PToQ40_2P = Cuda.GetFunction(_q4Mod, "q4_q6k2p_to_q4_0_2p", out _);
        _q4GemvQ40_2PM1 = Cuda.GetFunction(_q4Mod, "q4_gemv_dp4a_q4_0_2p_m1", out _);
        _q4GemvQ40_2PArgmaxM1 = Cuda.GetFunction(_q4Mod, "q4_gemv_dp4a_q4_0_2p_argmax_m1", out _);
        _q4ArgmaxTriplesReduce = Cuda.GetFunction(_q4Mod, "q4_argmax_triples_reduce", out _);
        _q4RepackQ80_2P = Cuda.GetFunction(_q4Mod, "q4_repack_q8_0_2p", out _);
        _q4DeqQ80_2PF16 = Cuda.GetFunction(_q4Mod, "q4_deq_q8_0_2p_f16", out _);
        _q4GemvBf16 = Cuda.GetFunction(_q4Mod, "q4_gemv_bf16", out _);
        _q4GemvBf16Mw = Cuda.GetFunction(_q4Mod, "q4_gemv_bf16_mw", out _);
        _q4GemvF32 = Cuda.GetFunction(_q4Mod, "q4_gemv_f32", out _);
        _q4GemvF32Mw = Cuda.GetFunction(_q4Mod, "q4_gemv_f32_mw", out _);
        _q4EmbedQ5K = Cuda.GetFunction(_q4Mod, "q4_embed_q5_k_hc", out _);
        _q4Tp2ArEmbedHc = Cuda.GetFunction(_q4Mod, "q4_tp2_ar_embed_hc", out _);
        _q4PfEmbedAddHc = Cuda.GetFunction(_q4Mod, "q4_pf_embed_add_hc", out _);
        _q4PfEmbedAddHcQ8 = Cuda.GetFunction(_q4Mod, "q4_pf_embed_add_hc_q8", out _);
        _q4Tp2ArF32 = Cuda.GetFunction(_q4Mod, "q4_tp2_ar_f32", out _);
        _q4F32ToQ80 = Cuda.GetFunction(_q4Mod, "q4_f32_to_q8_0", out _);
        _q4HcGroupedNorm = Cuda.GetFunction(_q4Mod, "q4_hc_grouped_rmsnorm", out _);
        _q4HcLoSilu = Cuda.GetFunction(_q4Mod, "q4_hc_lo_silu", out _);
        _q4HcLoSiluQ8 = Cuda.GetFunction(_q4Mod, "q4_hc_lo_silu_q8", out _);
        _q4HcPreGated = Cuda.GetFunction(_q4Mod, "q4_hc_pre_gated", out _);
        _q4HcCombine = Cuda.GetFunction(_q4Mod, "q4_hc_combine", out _);
        _q4Tp2ArHcCombineNorm = Cuda.GetFunction(_q4Mod, "q4_tp2_ar_hc_combine_norm", out _);
        _q4Tp2ArHcCombineNormF16M1 = Cuda.GetFunction(_q4Mod, "q4_tp2_ar_hc_combine_norm_f16_m1", out _);
        _q4Tp2ArF16Sum = Cuda.GetFunction(_q4Mod, "q4_tp2_ar_f16_sum", out _);
        _q4Tp2ArQ8Sum = Cuda.GetFunction(_q4Mod, "q4_tp2_ar_q8_sum", out _);
        _q4HcCombineNormBatch = Cuda.GetFunction(_q4Mod, "q4_hc_combine_norm_batch", out _);
        _q4RollbackStates = Cuda.GetFunction(_q4Mod, "q4_rollback_states", out _);
        _q4Tp2PfArHcCombine = Cuda.GetFunction(_q4Mod, "q4_tp2_pf_ar_hc_combine", out _);
        _q4Tp2PfArHcCombineNorm = Cuda.GetFunction(_q4Mod, "q4_tp2_pf_ar_hc_combine_norm", out _);
        _q4Tp2PfArHcCombineQ8 = Cuda.GetFunction(_q4Mod, "q4_tp2_pf_ar_hc_combine_q8", out _);
        _q4Tp2PfArHcCombineNormQ8 = Cuda.GetFunction(_q4Mod, "q4_tp2_pf_ar_hc_combine_norm_q8", out _);
        _q4MtpEhPrep = Cuda.GetFunction(_q4Mod, "q4_mtp_eh_prep", out _);
        _q4PleGateNorm = Cuda.GetFunction(_q4Mod, "q4_ple_gate_norm", out _);
        _q4PleConvSiluAdd = Cuda.GetFunction(_q4Mod, "q4_ple_conv_silu_add", out _);
        _q4ConvStepSnap = Cuda.GetFunction(_q4Mod, "q4_conv_step_snap", out _);
        _q4GdnSplitQkvz = Cuda.GetFunction(_q4Mod, "q4_gdn_split_qkvz", out _);
        _q4GdnStepSig = Cuda.GetFunction(_q4Mod, "q4_gdn_step_sig", out _);
        _q4GdnRmsNormSigQ8 = Cuda.GetFunction(_q4Mod, "q4_gdn_rmsnorm_sig_q8", out _);
        _q4MoeRouterTopk8 = Cuda.GetFunction(_q4Mod, "q4_moe_router_topk8", out _);
        _q4MoeDedupSlots = Cuda.GetFunction(_q4Mod, "q4_moe_dedup_slots", out _);
        _q4MoeGateUpDp4a = Cuda.GetFunction(_q4Mod, "q4_moe_gate_up_dp4a", out _);
        _q4MoeGateUpDedup = Cuda.GetFunction(_q4Mod, "q4_moe_gate_up_dedup", out _);
        _q4MoeDownDp4aAddSh = Cuda.GetFunction(_q4Mod, "q4_moe_down_dp4a_add_sh", out _);
        _q4MoeGateUpIq4C2048 = Cuda.GetFunction(_q4Mod, "q4_moe_gate_up_iq4_c2048", out _);
        _q4MoeDownQ4KC256AddSh = Cuda.GetFunction(_q4Mod, "q4_moe_down_q4k_c256_add_sh", out _);
        for (int mi = 0; mi < 6; mi++)
            _q4MoePre[mi] = Cuda.GetFunction(_q4Mod, $"q4_moe_pre_m{mi + 1}", out _);
        _q4MoeGateUpDedupIq4C2048 = Cuda.GetFunction(_q4Mod, "q4_moe_gate_up_dedup_iq4_c2048", out _);
        for (int mi = 0; mi < 5; mi++)
            _q4MoeDownDedupQ4KC256[mi] = Cuda.GetFunction(_q4Mod, $"q4_moe_down_dedup_q4k_c256_m{mi + 2}", out _);
        for (int mi = 0; mi < 5; mi++)
            _q4MoeDownDedupAddSh[mi] = Cuda.GetFunction(_q4Mod, $"q4_moe_down_dedup_add_sh_m{mi + 2}", out _);
        _q4SiluMul = Cuda.GetFunction(_q4Mod, "q4_silu_mul", out _);
        _q4MoeGroupSort = Cuda.GetFunction(_q4Mod, "q4_moe_group_sort", out _);
        _q4MoeGroupedGateUp = Cuda.GetFunction(_q4Mod, "q4_moe_grouped_gate_up", out _);
        _q4MoeGroupedDown = Cuda.GetFunction(_q4Mod, "q4_moe_grouped_down", out _);
        _q4AddShexpGated = Cuda.GetFunction(_q4Mod, "q4_add_shexp_gated", out _);
        _q4MoeGatherF16 = Cuda.GetFunction(_q4Mod, "q4_moe_gather_f16", out _);
        _q4MoeTcGateUp = Cuda.GetFunction(_q4Mod, "q4_moe_tc_gate_up", out _);
        _q4MoeTcDown = Cuda.GetFunction(_q4Mod, "q4_moe_tc_down", out _);
        _q4MoeScatterAdd = Cuda.GetFunction(_q4Mod, "q4_moe_scatter_add", out _);
        _q4QsaQkNormRope = Cuda.GetFunction(_q4Mod, "q4_qsa_qknorm_rope", out _);
        _q4IdxKAppend = Cuda.GetFunction(_q4Mod, "q4_idx_k_append", out _);
        _q4IdxKPool = Cuda.GetFunction(_q4Mod, "q4_idx_k_pool", out _);
        _q4IdxQNormRope = Cuda.GetFunction(_q4Mod, "q4_idx_q_norm_rope", out _);
        _q4LightningIdxScore = Cuda.GetFunction(_q4Mod, "q4_lightning_indexer_score", out _);
        _q4LightningIdxScoreTc = Cuda.GetFunction(_q4Mod, "q4_lightning_indexer_score_tc", out _);
        _q4IdxTopk512 = Cuda.GetFunction(_q4Mod, "q4_idx_topk_512", out _);
        _q4QsaAttnFwd = Cuda.GetFunction(_q4Mod, "q4_qsa_attn_fwd", out _);
        _q4QsaAttnSplit = Cuda.GetFunction(_q4Mod, "q4_qsa_attn_split", out _);
        _q4QsaAttnReduce = Cuda.GetFunction(_q4Mod, "q4_qsa_attn_reduce", out _);
        _q4QsaAttnPrefill = Cuda.GetFunction(_q4Mod, "q4_qsa_attn_prefill", out _);
        _q4QsaAttnPrefillTc = Cuda.GetFunction(_q4Mod, "q4_qsa_attn_prefill_tc", out _);
        _q4ArgmaxBatch = Cuda.GetFunction(_q4Mod, "q4_argmax_batch", out _);
    }

    public void RepackQ8_0_2P(IntPtr src, IntPtr pq, IntPtr psc, int rows, int cols, long rowBytes)
    {
        EnsureQwen4();
        long n = (long)rows * (cols >> 5);
        Cuda.Launch(_q4RepackQ80_2P, (int)((n + 255) / 256), 1, 1, 256, new KArg[] { src, pq, psc, rows, cols, rowBytes });
    }

    public void DeqQ80To(TensorView t, IntPtr dst)
    {
        if (t.PlaneMode == 6)
        {
            long n = (long)t.Rows * (t.Cols >> 4);
            Cuda.Launch(_q4DeqQ80_2PF16, (int)((n + 255) / 256), 1, 1, 256, new KArg[] { t.PQ, t.PSC, dst, t.Rows, t.Cols });
            return;
        }
        long n0 = (long)t.Rows * (t.Cols >> 3);
        Cuda.Launch(_gDeqQ80, (int)((n0 + 255) / 256), 1, 1, 256, new KArg[] { t.Dev, dst, t.Rows, t.Cols, t.RowBytes });
    }

    public void Q4QuantizeXBatch(IntPtr x, IntPtr xqSeq, IntPtr xmeta, int m, int cols)
    {
        int tb = m * (cols >> 5);
        Cuda.Launch(_q4QuantBatch, (tb + 7) / 8, 1, 1, 256, new KArg[] { x, xqSeq, xmeta, m, cols });
    }

    public void Q4Linear(TensorView w, IntPtr x, IntPtr xqSeq, IntPtr xmeta, IntPtr y, int m)
    {
        if (m <= 0) return;
        int rows = w.Rows, cols = w.Cols;
        if (m > 6)
        {
            int nB = cols >> 5;
            for (int t0 = 0; t0 < m; t0 += 6)
            {
                int step = Math.Min(6, m - t0);
                IntPtr xSub = x != IntPtr.Zero ? Cuda.Ptr(x, (long)t0 * cols * 4) : IntPtr.Zero;
                IntPtr xqSub = xqSeq != IntPtr.Zero ? Cuda.Ptr(xqSeq, (long)t0 * nB * 4 * 8) : IntPtr.Zero;
                IntPtr xmSub = xmeta != IntPtr.Zero ? Cuda.Ptr(xmeta, (long)t0 * nB * 8) : IntPtr.Zero;
                IntPtr ySub = Cuda.Ptr(y, (long)t0 * rows * 4);
                Q4Linear(w, xSub, xqSub, xmSub, ySub, step);
            }
            return;
        }
        if (w.PlaneMode == 5 && w.Type == GgmlType.Q6_K)
        {
            long loRb = cols / 2;
            Cuda.Launch(_q4GemvQ6K2P[m - 1], (rows + 15) / 16, 1, 1, 256,
                new KArg[] { w.PQ, w.PSC, xqSeq, xmeta, y, rows, cols, loRb });
        }
        else if (w.Type == GgmlType.Q8_0 && w.PlaneMode == 6)
        {
            if (rows <= 512 && cols >= 2048)
            {
                int blk = rows >= 128 ? 128 : 256;
                Cuda.Launch(_q4GemvQ80_2PMw[m - 1], rows, 1, 1, blk,
                    new KArg[] { w.PQ, w.PSC, xqSeq, xmeta, y, rows, cols });
            }
            else
            {
                int block = rows <= 512 ? 64 : 256;
                int rpb = (block >> 5) * 2;
                IntPtr fn = cols >= 512 ? _q4GemvQ80_2PX2[m - 1] : _q4GemvQ80_2PSmall[m - 1];
                Cuda.Launch(fn, (rows + rpb - 1) / rpb, 1, 1, block,
                    new KArg[] { w.PQ, w.PSC, xqSeq, xmeta, y, rows, cols });
            }
        }
        else if (w.Type == GgmlType.Q8_0)
        {
            Cuda.Launch(_q4GemvQ80, (rows + 7) / 8, 1, 1, 256,
                new KArg[] { w.Dev, xqSeq, xmeta, y, rows, cols, w.RowBytes, m });
        }
        else if (w.Type == GgmlType.Q5_K)
        {
            Cuda.Launch(_q4GemvQ5K[m - 1], (rows + 7) / 8, 1, 1, 256,
                new KArg[] { w.Dev, xqSeq, xmeta, y, rows, cols, w.RowBytes });
        }
        else if (w.Type == GgmlType.F16 && w.PlaneMode == 0)
        {
            int blk = rows >= 128 ? 128 : 256;
            Cuda.Launch(_q4GemvF16Mw[m - 1], rows, 1, 1, blk,
                new KArg[] { w.Dev, x, y, rows, cols });
        }
        else if (w.Type == GgmlType.BF16)
        {
            if (rows <= 512 && cols >= 2048)
                Cuda.Launch(_q4GemvBf16Mw, rows, 1, 1, 256,
                    new KArg[] { w.Dev, x, y, rows, cols, w.RowBytes, m });
            else
                Cuda.Launch(_q4GemvBf16, (rows + 7) / 8, 1, 1, 256,
                    new KArg[] { w.Dev, x, y, rows, cols, w.RowBytes, m });
        }
        else if (w.Type == GgmlType.F32)
        {
            if (rows <= 512 && cols >= 2048)
                Cuda.Launch(_q4GemvF32Mw, rows, 1, 1, 256,
                    new KArg[] { w.Dev, x, y, rows, cols, w.RowBytes, m });
            else
                Cuda.Launch(_q4GemvF32, (rows + 7) / 8, 1, 1, 256,
                    new KArg[] { w.Dev, x, y, rows, cols, w.RowBytes, m });
        }
        else
        {
            throw new NotSupportedException($"Q4Linear unsupported for {w.Name} ({w.Type}, plane {w.PlaneMode})");
        }
    }

    public void Q4EmbedQ5KHc(IntPtr tokIds, TensorView emb, IntPtr embOut, IntPtr resHc, int hidden, int vocabOffset, int hc, int m)
    {
        Cuda.Launch(_q4EmbedQ5K, m, 1, 1, 256,
            new KArg[] { tokIds, emb.Dev, embOut, resHc, hidden, emb.Rows, vocabOffset, emb.RowBytes, hc, m });
    }

    public void Q4Tp2ArEmbedHc(IntPtr localEmb, IntPtr resHc, IntPtr hb0, IntPtr hb1, IntPtr seq0, IntPtr seq1, IntPtr dEpoch, int rank, int slot, int m, int hidden, int hc)
    {
        Cuda.Launch(_q4Tp2ArEmbedHc, 1, 1, 1, 256,
            new KArg[] { localEmb, resHc, hb0, hb1, seq0, seq1, dEpoch, rank, slot, m, hidden, hc });
    }

    public void Q4PfEmbedAddHc(IntPtr localEmb, IntPtr peer16, IntPtr resHc, int m, int hc, int hidden)
    {
        long n = (long)m * hidden;
        Cuda.Launch(_q4PfEmbedAddHc, (int)((n + 255) / 256), 1, 1, 256,
            new KArg[] { localEmb, peer16, resHc, m, hc, hidden });
    }

    public void Q4Tp2ArF32(IntPtr localIn, IntPtr outBuf, IntPtr hb0, IntPtr hb1, IntPtr seq0, IntPtr seq1, IntPtr dEpoch, int rank, int slot, long n)
    {
        Cuda.Launch(_q4Tp2ArF32, 1, 1, 1, 256,
            new KArg[] { localIn, outBuf, hb0, hb1, seq0, seq1, dEpoch, rank, slot, n });
    }

    public void Q4HcGroupedRmsNorm(IntPtr resHc, IntPtr normW, IntPtr xn, int m, int hc, int n, float eps,
        IntPtr xqSeq = default, IntPtr xmeta = default)
    {
        Cuda.Launch(_q4HcGroupedNorm, m * hc, 1, 1, 256,
            new KArg[] { resHc, normW, xn, m, hc, n, eps, xqSeq, xmeta });
    }

    public void Q4HcLoSilu(IntPtr loInject, IntPtr loOut, IntPtr injectOut, int m, int hcLr, int hc, int stride)
    {
        Cuda.Launch(_q4HcLoSilu, (stride + 255) / 256, m, 1, 256,
            new KArg[] { loInject, loOut, injectOut, m, hcLr, hc, stride });
    }

    public void Q4HcLoSiluQ8(IntPtr loInject, IntPtr xqSeq, IntPtr xmeta, IntPtr injectOut, int m, int hcLr, int hc, int stride)
    {
        Cuda.Launch(_q4HcLoSiluQ8, m, 1, 1, 256,
            new KArg[] { loInject, xqSeq, xmeta, injectOut, m, hcLr, hc, stride });
    }

    static readonly bool _q4HcFuseUp = Environment.GetEnvironmentVariable("T4_HC_FUSE_UP") != "0";

    public void Q4RepackHcUpQ6KToI8(TensorView hcUp, IntPtr dstQ4, IntPtr dstSC2, int H)
    {
        Cuda.Launch(_q4RepackHcUpI8, H, 1, 1, 32,
            new KArg[] { hcUp.PQ, hcUp.PSC, dstQ4, dstSC2, H });
    }

    public void Q4HcDownSiluQ8(TensorView hcDown, IntPtr xqSeq, IntPtr xmeta, IntPtr loInject, IntPtr loXqOut, IntPtr loXmOut, IntPtr injectOut, IntPtr ticket, int m, int hc)
    {
        Cuda.Launch(_q4HcDownSiluQ8[m - 1], hcDown.Rows, 1, 1, 128,
            new KArg[] { hcDown.PQ, hcDown.PSC, xqSeq, xmeta, loInject, loXqOut, loXmOut, injectOut, ticket, hcDown.Rows, hcDown.Cols, hc });
    }

    public void Q4HcUpPreGated(TensorView hcUp, IntPtr lo, IntPtr loXq, IntPtr loXm, IntPtr xn, IntPtr hcGate, IntPtr mixed, int m, int hc, int H,
        IntPtr mixedXq = default, IntPtr mixedXm = default)
    {
        if (_q4HcFuseUp && hcUp.HcUpI8Q != IntPtr.Zero && hc == 4 && hcUp.Cols == 256 && m <= 6)
        {
            if (mixedXq != IntPtr.Zero && (H & 31) == 0)
            {
                Cuda.Launch(_q4HcUpPreGatedI8[m - 1], (H + 31) / 32, 1, 1, 512,
                    new KArg[] { hcUp.HcUpI8Q, hcUp.HcUpI8SC, loXq, loXm, xn, mixed, mixedXq, mixedXm, H });
            }
            else
            {
                Cuda.Launch(_q4HcUpPreGatedI8Fast[m - 1], (H + 7) / 8, 1, 1, 256,
                    new KArg[] { hcUp.HcUpI8Q, hcUp.HcUpI8SC, loXq, loXm, xn, mixed, H });
                if (mixedXq != IntPtr.Zero)
                    Q4QuantizeXBatch(mixed, mixedXq, mixedXm, m, H);
            }
            return;
        }
        if (_q4HcFuseUp && hcUp.Type == GgmlType.Q6_K && hcUp.PlaneMode == 5 && hcUp.Cols == 256 && m <= 6)
        {
            Cuda.Launch(_q4HcUpPreGatedQ6K2P[m - 1], (H + 7) / 8, 1, 1, 256,
                new KArg[] { hcUp.PQ, hcUp.PSC, loXq, loXm, xn, mixed, H, hc, hcUp.Cols });
            if (mixedXq != IntPtr.Zero)
                Q4QuantizeXBatch(mixed, mixedXq, mixedXm, m, H);
            return;
        }
        Q4Linear(hcUp, lo, loXq, loXm, hcGate, m);
        Q4HcPreGated(xn, hcGate, mixed, m, hc, H);
        if (mixedXq != IntPtr.Zero)
            Q4QuantizeXBatch(mixed, mixedXq, mixedXm, m, H);
    }

    public void Q4HcPreGated(IntPtr xn, IntPtr gate, IntPtr mixed, int m, int hc, int n)
    {
        long tot = (long)m * n;
        Cuda.Launch(_q4HcPreGated, (int)((tot + 255) / 256), 1, 1, 256,
            new KArg[] { xn, gate, mixed, m, hc, n });
    }

    public void Q4HcCombine(IntPtr resHc, IntPtr blockOut, IntPtr inject, int m, int hc, int n)
    {
        long tot = (long)m * hc * n;
        Cuda.Launch(_q4HcCombine, (int)((tot + 255) / 256), 1, 1, 256,
            new KArg[] { resHc, blockOut, inject, m, hc, n });
    }

    static readonly bool _q4ArF32 = Environment.GetEnvironmentVariable("T4_AR_F32") == "1";
    static readonly bool _q4ArQ8 = Environment.GetEnvironmentVariable("T4_AR_Q8") == "1";

    public void Q4Tp2ArHcCombineNorm(IntPtr localOut, IntPtr resHc, IntPtr inject, IntPtr nextNormW, IntPtr nextXn,
        IntPtr hb0, IntPtr hb1, IntPtr seq0, IntPtr seq1, IntPtr dEpoch, int rank, int slot, int m, int hc, int n, float eps,
        IntPtr nextXqSeq = default, IntPtr nextXmeta = default, bool useP2p = false)
    {
        if (_q4ArF32 || (n & 7) != 0)
        {
            int smem = (n + 8) * 4;
            Cuda.Launch(_q4Tp2ArHcCombineNorm, 1, 1, 1, 256, smem,
                new KArg[] { localOut, resHc, inject, nextNormW, nextXn, hb0, hb1, seq0, seq1, dEpoch, rank, slot, m, hc, n, eps });
            if (nextXqSeq != IntPtr.Zero && nextXn != IntPtr.Zero && nextNormW != IntPtr.Zero)
                Q4QuantizeXBatch(nextXn, nextXqSeq, nextXmeta, m, hc * n);
        }
        else if (m == 1)
        {
            int smem = (n + 8) * 4;
            Cuda.Launch(_q4Tp2ArHcCombineNormF16M1, 1, 1, 1, 256, smem,
                new KArg[] { localOut, resHc, inject, nextNormW, nextXn, hb0, hb1, seq0, seq1, dEpoch, rank, slot, hc, n, eps });
            if (nextXqSeq != IntPtr.Zero && nextXn != IntPtr.Zero && nextNormW != IntPtr.Zero)
                Q4QuantizeXBatch(nextXn, nextXqSeq, nextXmeta, m, hc * n);
        }
        else
        {
            int nBlocks = m * (n >> 5);
            if (_q4ArQ8 && (n & 31) == 0 && nBlocks <= 512 && (nBlocks & 7) == 0)
                Cuda.Launch(_q4Tp2ArQ8Sum, 1, 1, 1, 256,
                    new KArg[] { localOut, hb0, hb1, seq0, seq1, dEpoch, rank, slot, m, n });
            else
                Cuda.Launch(_q4Tp2ArF16Sum, 1, 1, 1, 256,
                    new KArg[] { localOut, hb0, hb1, seq0, seq1, dEpoch, rank, slot, m, n });
            Cuda.Launch(_q4HcCombineNormBatch, m * hc, 1, 1, 256,
                new KArg[] { resHc, localOut, inject, nextNormW, nextXn, m, hc, n, eps, nextXqSeq, nextXmeta });
        }
    }

    public void Q4RollbackStates(IntPtr dstPtrs, IntPtr srcBasePtrs, IntPtr sizesBytes, int snapIdx, int count)
    {
        if (count <= 0) return;
        Cuda.Launch(_q4RollbackStates, count, 16, 1, 256,
            new KArg[] { dstPtrs, srcBasePtrs, sizesBytes, snapIdx, count });
    }

    public void Q4Tp2PfArHcCombine(IntPtr resHc, IntPtr localOut, IntPtr peer16, IntPtr inject, int m, int hc, int n)
    {
        long tot = (long)m * n;
        Cuda.Launch(_q4Tp2PfArHcCombine, (int)((tot + 255) / 256), 1, 1, 256,
            new KArg[] { resHc, localOut, peer16, inject, m, hc, n });
    }

    public void Q4Tp2PfArHcCombineNorm(IntPtr resHc, IntPtr localOut, IntPtr peer16, IntPtr inject, IntPtr nextNormW, IntPtr nextXn,
        int m, int hc, int n, float eps)
    {
        int smem = (n + 8) * 4;
        Cuda.Launch(_q4Tp2PfArHcCombineNorm, m, 1, 1, 256, smem,
            new KArg[] { resHc, localOut, peer16, inject, nextNormW, nextXn, m, hc, n, eps });
    }

    public void Q4F32ToQ80(IntPtr src, IntPtr dst, long n)
    {
        long nb = n >> 5;
        Cuda.Launch(_q4F32ToQ80, (int)((nb + 7) / 8), 1, 1, 256, new KArg[] { src, dst, n });
    }

    public void Q4PfEmbedAddHcQ8(IntPtr localEmb, IntPtr peerQ8, IntPtr resHc, int m, int hc, int hidden)
    {
        long n = (long)m * hidden;
        Cuda.Launch(_q4PfEmbedAddHcQ8, (int)((n + 255) / 256), 1, 1, 256,
            new KArg[] { localEmb, peerQ8, resHc, m, hc, hidden });
    }

    public void Q4Tp2PfArHcCombineQ8(IntPtr resHc, IntPtr localOut, IntPtr peerQ8, IntPtr inject, int m, int hc, int n)
    {
        long tot = (long)m * n;
        Cuda.Launch(_q4Tp2PfArHcCombineQ8, (int)((tot + 255) / 256), 1, 1, 256,
            new KArg[] { resHc, localOut, peerQ8, inject, m, hc, n });
    }

    public void Q4Tp2PfArHcCombineNormQ8(IntPtr resHc, IntPtr localOut, IntPtr peerQ8, IntPtr inject, IntPtr nextNormW, IntPtr nextXn,
        int m, int hc, int n, float eps)
    {
        int smem = (n + 8) * 4;
        Cuda.Launch(_q4Tp2PfArHcCombineNormQ8, m, 1, 1, 256, smem,
            new KArg[] { resHc, localOut, peerQ8, inject, nextNormW, nextXn, m, hc, n, eps });
    }

    public void Q4MtpEhPrep(IntPtr tokEmbd, IntPtr hFlat, IntPtr enormW, IntPtr hnormW, IntPtr ehOut, int m, int hc, int n, float eps)
    {
        Cuda.Launch(_q4MtpEhPrep, m, 1, 1, 256, n * 4,
            new KArg[] { tokEmbd, hFlat, enormW, hnormW, ehOut, m, hc, n, eps });
    }

    public void Q4PleGateNorm(IntPtr keyRaw, IntPtr resHc, IntPtr value, IntPtr normKeyW, IntPtr normQueryW, IntPtr normConvW,
        IntPtr gatedOut, IntPtr normConvOut, int m, int hc, int n, float eps)
    {
        Cuda.Launch(_q4PleGateNorm, m * hc, 1, 1, 256,
            new KArg[] { keyRaw, resHc, value, normKeyW, normQueryW, normConvW, gatedOut, normConvOut, m, hc, n, eps });
    }

    public void Q4PleConvSiluAdd(IntPtr normConv, IntPtr gated, IntPtr convW, IntPtr ring, IntPtr resHc, IntPtr snapRings,
        int m, int writeIdx0, int hcDim, IntPtr dPos = default)
    {
        Cuda.Launch(_q4PleConvSiluAdd, (hcDim + 255) / 256, 1, 1, 256,
            new KArg[] { normConv, gated, convW, ring, resHc, snapRings, m, writeIdx0, hcDim, dPos });
    }

    public void Q4ConvStepSnap(IntPtr qkv, IntPtr wT, IntPtr ring, IntPtr convOut, IntPtr snapRings, int m, int writeIdx0, int qkvDim, int qkvStride, IntPtr dPos = default)
    {
        Cuda.Launch(_q4ConvStepSnap, (qkvDim + 63) / 64, 1, 1, 64,
            new KArg[] { qkv, wT, ring, convOut, snapRings, m, writeIdx0, qkvDim, qkvStride, dPos });
    }

    public void Q4GdnSplitQkvz(IntPtr qkvz, IntPtr qkv, IntPtr z, int m, int qkvDim, int vDim)
    {
        long tot = (long)m * (qkvDim + vDim);
        Cuda.Launch(_q4GdnSplitQkvz, (int)((tot + 255) / 256), 1, 1, 256,
            new KArg[] { qkvz, qkv, z, m, qkvDim, vDim });
    }

    public void Q4GdnStepSig(IntPtr convOut, IntPtr ba, IntPtr ssmA, IntPtr dtBias,
        IntPtr state, IntPtr coreOut, IntPtr snapStates, int m, int qkDim, int vDim, int numHeads, int numKHeads, float eps)
    {
        Cuda.Launch(_q4GdnStepSig, numHeads, 4, 1, 128,
            new KArg[] { convOut, ba, ssmA, dtBias, state, coreOut, snapStates, m, qkDim, vDim, numHeads, numKHeads, eps });
    }

    public void Q4GdnRmsNormSigQ8(IntPtr coreIn, IntPtr qkvz, IntPtr ssmNorm, IntPtr xqSeq, IntPtr xmeta, IntPtr gatedOut,
        int m, int qkvDim, int vDim, int numHeads, float eps)
    {
        Cuda.Launch(_q4GdnRmsNormSigQ8, numHeads, m, 1, 128,
            new KArg[] { coreIn, qkvz, ssmNorm, xqSeq, xmeta, gatedOut, qkvDim, vDim, numHeads, eps });
    }

    public void Q4Q6K2PToQ40_2P(TensorView q6k2p, IntPtr dstPQ, IntPtr dstPSC)
    {
        long loRb = q6k2p.Cols / 2;
        long totalBlocks = (long)q6k2p.Rows * (q6k2p.Cols >> 5);
        Cuda.Launch(_q4Q6K2PToQ40_2P, (int)((totalBlocks + 255) / 256), 1, 1, 256,
            new KArg[] { q6k2p.PQ, q6k2p.PSC, dstPQ, dstPSC, q6k2p.Rows, q6k2p.Cols, loRb });
    }

    public void Q4GemvQ40_2PM1(IntPtr pq, IntPtr psc, IntPtr xqSeq, IntPtr xmeta, IntPtr y, int rows, int cols)
    {
        Cuda.Launch(_q4GemvQ40_2PM1, (rows + 15) / 16, 1, 1, 256,
            new KArg[] { pq, psc, xqSeq, xmeta, y, rows, cols });
    }

    public void Q4GemvQ40_2PArgmaxM1(IntPtr pq, IntPtr psc, IntPtr xqSeq, IntPtr xmeta, IntPtr triplesScratch, IntPtr outPairs, int rows, int cols)
    {
        int nBlocks = (rows + 15) / 16;
        Cuda.Launch(_q4GemvQ40_2PArgmaxM1, nBlocks, 1, 1, 256,
            new KArg[] { pq, psc, xqSeq, xmeta, triplesScratch, rows, cols });
        Cuda.Launch(_q4ArgmaxTriplesReduce, 1, 1, 1, 1024,
            new KArg[] { triplesScratch, nBlocks, outPairs });
    }

    public void Q4MoeRouterTopk8(IntPtr logits, IntPtr topIdx, IntPtr topW, int m, int nExp)
    {
        Cuda.Launch(_q4MoeRouterTopk8, m, 1, 1, 256, new KArg[] { logits, topIdx, topW, m, nExp });
    }

    public void Q4MoePre(TensorView router, TensorView shGateInp, IntPtr x, IntPtr logits, IntPtr shGateLogit,
        IntPtr xqSeq, IntPtr xmeta, IntPtr topIdx, IntPtr topW,
        IntPtr uniqExp, IntPtr uniqCnt, IntPtr uniqSlots, IntPtr dNumUniq, IntPtr ticket, int m, int cols)
    {
        int grid = 128 + 1 + m * cols / 256;
        Cuda.Launch(_q4MoePre[m - 1], grid, 1, 1, 256,
            new KArg[] { router.Dev, shGateInp.Dev, shGateInp.RowBytes, x, logits, shGateLogit, xqSeq, xmeta, topIdx, topW,
                         uniqExp, uniqCnt, uniqSlots, dNumUniq, ticket, cols });
    }

    public void Q4MoeDedupSlots(IntPtr topIdx, IntPtr uniqExp, IntPtr uniqCnt, IntPtr uniqSlots, IntPtr dNumUniq, int nSlots)
    {
        Cuda.Launch(_q4MoeDedupSlots, 1, 1, 1, 64,
            new KArg[] { topIdx, uniqExp, uniqCnt, uniqSlots, dNumUniq, nSlots });
    }

    public void Q4MoeGateUpDp4a(TensorView gateW, TensorView upW, IntPtr xqSeq, IntPtr xmeta, IntPtr topIdx, IntPtr moeHidden, int m)
    {
        if (_q4MoeSpec && gateW.Type == GgmlType.IQ4_XS && upW.Type == GgmlType.IQ4_XS && gateW.Cols == 2048)
        {
            Cuda.Launch(_q4MoeGateUpIq4C2048, (gateW.Rows + 7) / 8, m * 8, 1, 256,
                new KArg[] { gateW.Dev, upW.Dev, xqSeq, xmeta, topIdx, moeHidden, gateW.Rows, gateW.RowBytes, gateW.ExpertBytes });
            return;
        }
        Cuda.Launch(_q4MoeGateUpDp4a, (gateW.Rows + 7) / 8, m * 8, 1, 256,
            new KArg[] { gateW.Dev, upW.Dev, xqSeq, xmeta, topIdx, moeHidden, gateW.Rows, gateW.Cols, gateW.RowBytes, gateW.ExpertBytes, (int)gateW.Type });
    }

    public void Q4MoeGateUpDedup(TensorView gateW, TensorView upW, IntPtr xqSeq, IntPtr xmeta,
        IntPtr uniqExp, IntPtr uniqCnt, IntPtr uniqSlots, IntPtr moeHidden, int m)
    {
        if (_q4MoeSpec && gateW.Type == GgmlType.IQ4_XS && upW.Type == GgmlType.IQ4_XS && gateW.Cols == 2048)
        {
            Cuda.Launch(_q4MoeGateUpDedupIq4C2048, (gateW.Rows + 7) / 8, m * 8, 1, 256,
                new KArg[] { gateW.Dev, upW.Dev, xqSeq, xmeta, uniqExp, uniqCnt, uniqSlots, moeHidden, gateW.Rows, gateW.RowBytes, gateW.ExpertBytes });
            return;
        }
        Cuda.Launch(_q4MoeGateUpDedup, (gateW.Rows + 7) / 8, m * 8, 1, 256,
            new KArg[] { gateW.Dev, upW.Dev, xqSeq, xmeta, uniqExp, uniqCnt, uniqSlots, moeHidden, gateW.Rows, gateW.Cols, gateW.RowBytes, gateW.ExpertBytes, (int)gateW.Type });
    }

    public void Q4MoeDownDp4aAddSh(TensorView downW, IntPtr hqSeq, IntPtr hmeta, IntPtr topIdx, IntPtr topW,
        IntPtr shOut, IntPtr shGateLogit, IntPtr projOut, int m)
    {
        if (_q4MoeSpec && downW.Type == GgmlType.Q4_K && downW.Cols == 256)
        {
            Cuda.Launch(_q4MoeDownQ4KC256AddSh, (downW.Rows + 7) / 8, m, 1, 256,
                new KArg[] { downW.Dev, hqSeq, hmeta, topIdx, topW, shOut, shGateLogit, projOut, downW.Rows, downW.RowBytes, downW.ExpertBytes });
            return;
        }
        Cuda.Launch(_q4MoeDownDp4aAddSh, (downW.Rows + 7) / 8, m, 1, 256,
            new KArg[] { downW.Dev, hqSeq, hmeta, topIdx, topW, shOut, shGateLogit, projOut, downW.Rows, downW.Cols, downW.RowBytes, downW.ExpertBytes, (int)downW.Type });
    }

    public void Q4MoeDownDedupAddSh(TensorView downW, IntPtr hqSeq, IntPtr hmeta,
        IntPtr uniqExp, IntPtr uniqCnt, IntPtr uniqSlots, IntPtr dNumUniq, IntPtr topW,
        IntPtr shOut, IntPtr shGateLogit, IntPtr projOut, int m)
    {
        if (_q4MoeSpec && downW.Type == GgmlType.Q4_K && downW.Cols == 256)
        {
            Cuda.Launch(_q4MoeDownDedupQ4KC256[m - 2], (downW.Rows + 7) / 8, 1, 1, 256,
                new KArg[] { downW.Dev, hqSeq, hmeta, uniqExp, uniqCnt, uniqSlots, dNumUniq, topW, shOut, shGateLogit, projOut, downW.Rows, downW.RowBytes, downW.ExpertBytes });
            return;
        }
        Cuda.Launch(_q4MoeDownDedupAddSh[m - 2], (downW.Rows + 7) / 8, 1, 1, 256,
            new KArg[] { downW.Dev, hqSeq, hmeta, uniqExp, uniqCnt, uniqSlots, dNumUniq, topW, shOut, shGateLogit, projOut, downW.Rows, downW.Cols, downW.RowBytes, downW.ExpertBytes, (int)downW.Type });
    }

    public void Q4ShGateUpSilu(TensorView shGate, TensorView shUp, IntPtr xqSeq, IntPtr xmeta, IntPtr y, int m)
    {
        Cuda.Launch(_q4ShGateUpSiluQ82P[m - 1], shGate.Rows, 1, 1, 128,
            new KArg[] { shGate.PQ, shGate.PSC, shUp.PQ, shUp.PSC, xqSeq, xmeta, y, shGate.Rows, shGate.Cols });
    }

    public void Q4SiluMul(IntPtr gate, IntPtr up, IntPtr outBuf, long n)
    {
        Cuda.Launch(_q4SiluMul, (int)((n + 255) / 256), 1, 1, 256, new KArg[] { gate, up, outBuf, n });
    }

    public void Q4MoeGroupSort(IntPtr topIdx, IntPtr topW, IntPtr expOffsets, IntPtr sortedTok, IntPtr sortedSlot, IntPtr sortedW, IntPtr slotToP, int m, int nExp)
    {
        Cuda.Launch(_q4MoeGroupSort, 1, 1, 1, 256,
            new KArg[] { topIdx, topW, expOffsets, sortedTok, sortedSlot, sortedW, slotToP, m, nExp });
    }

    public void Q4MoeGroupedGateUp(TensorView gateW, TensorView upW, IntPtr xqSeq, IntPtr xmeta,
        IntPtr expOffsets, IntPtr sortedTok, IntPtr sortedSlot, IntPtr moeHidden)
    {
        Cuda.Launch(_q4MoeGroupedGateUp, gateW.ExpertCount, (gateW.Rows + 7) / 8, 1, 256,
            new KArg[] { gateW.Dev, upW.Dev, xqSeq, xmeta, expOffsets, sortedTok, sortedSlot, moeHidden,
                         gateW.Rows, gateW.Cols, gateW.RowBytes, gateW.ExpertBytes, (int)gateW.Type });
    }

    public void Q4MoeGroupedDown(TensorView downW, IntPtr hqSeq, IntPtr hmeta,
        IntPtr expOffsets, IntPtr sortedTok, IntPtr sortedSlot, IntPtr sortedW, IntPtr projOut)
    {
        Cuda.Launch(_q4MoeGroupedDown, downW.ExpertCount, (downW.Rows + 7) / 8, 1, 256,
            new KArg[] { downW.Dev, hqSeq, hmeta, expOffsets, sortedTok, sortedSlot, sortedW, projOut,
                         downW.Rows, downW.Cols, downW.RowBytes, downW.ExpertBytes, (int)downW.Type });
    }

    public void Q4AddShexpGated(IntPtr projOut, IntPtr shOut, IntPtr shGateLogit, int m, int hidden)
    {
        long tot = (long)m * hidden;
        Cuda.Launch(_q4AddShexpGated, (int)((tot + 255) / 256), 1, 1, 256,
            new KArg[] { projOut, shOut, shGateLogit, m, hidden });
    }

    public void Q4MoeGatherF16(IntPtr src, IntPtr sortedTok, IntPtr dst, int totalSlots, int cols)
    {
        Cuda.Launch(_q4MoeGatherF16, totalSlots, 1, 1, 256,
            new KArg[] { src, sortedTok, dst, totalSlots, cols });
    }

    public void Q4MoeTcGateUp(TensorView gateW, TensorView upW, IntPtr sortedX16, IntPtr expOffsets, IntPtr sortedHidden16)
    {
        Cuda.Launch(_q4MoeTcGateUp, gateW.ExpertCount, (gateW.Rows + 63) / 64, 1, 256,
            new KArg[] { gateW.Dev, upW.Dev, sortedX16, expOffsets, sortedHidden16,
                         gateW.Rows, gateW.Cols, gateW.RowBytes, gateW.ExpertBytes, (int)gateW.Type });
    }

    public void Q4MoeTcDown(TensorView downW, IntPtr sortedHidden16, IntPtr expOffsets, IntPtr sortedW, IntPtr sortedOut16)
    {
        Cuda.Launch(_q4MoeTcDown, downW.ExpertCount, (downW.Rows + 63) / 64, 1, 256,
            new KArg[] { downW.Dev, sortedHidden16, expOffsets, sortedW, sortedOut16,
                         downW.Rows, downW.Cols, downW.RowBytes, downW.ExpertBytes, (int)downW.Type });
    }

    public void Q4MoeScatterAdd(IntPtr sortedOut16, IntPtr slotToP, IntPtr shOut, IntPtr shGateLogit, IntPtr projOut, int m, int hidden)
    {
        Cuda.Launch(_q4MoeScatterAdd, m, 1, 1, 256,
            new KArg[] { sortedOut16, slotToP, shOut, shGateLogit, projOut, m, hidden });
    }

    public void Q4QsaQkNormRope(IntPtr qFull, IntPtr kBuf, IntPtr qOut, IntPtr gateOut,
        IntPtr qNormW, IntPtr kNormW, IntPtr freqs, int posBase, int m, int heads, int kvHeads, int headDim, int ropeHalf, float eps, IntPtr dPos = default)
    {
        Cuda.Launch(_q4QsaQkNormRope, m * (heads + kvHeads), 1, 1, headDim,
            new KArg[] { qFull, kBuf, qOut, gateOut, qNormW, kNormW, freqs, posBase, m, heads, kvHeads, headDim, ropeHalf, eps, dPos });
    }

    public void Q4IdxKAppend(IntPtr kRaw, IntPtr idxRawPages, int posBase, int m, int idxDim, IntPtr dPos = default)
    {
        long tot = (long)m * idxDim;
        Cuda.Launch(_q4IdxKAppend, (int)((tot + 255) / 256), 1, 1, 256,
            new KArg[] { kRaw, idxRawPages, posBase, m, idxDim, dPos });
    }

    public void Q4IdxKPool(IntPtr idxRawPages, IntPtr idxPoolPages, IntPtr idxKNorm, IntPtr freqs,
        int bFirst, int bLast, int idxDim, int ropeHalf, float eps, IntPtr dPos = default, int m = 1)
    {
        int grid = dPos != IntPtr.Zero ? 1 : (bLast - bFirst + 1);
        if (grid <= 0) return;
        Cuda.Launch(_q4IdxKPool, grid, 1, 1, idxDim,
            new KArg[] { idxRawPages, idxPoolPages, idxKNorm, freqs, bFirst, idxDim, ropeHalf, eps, dPos, m });
    }

    public void Q4IdxQNormRope(IntPtr idxQ, IntPtr idxQNorm, IntPtr freqs, int posBase, int m, int idxHeads, int idxDim, int ropeHalf, float eps, IntPtr dPos = default)
    {
        Cuda.Launch(_q4IdxQNormRope, m * idxHeads, 1, 1, idxDim,
            new KArg[] { idxQ, idxQNorm, freqs, posBase, m, idxHeads, idxDim, ropeHalf, eps, dPos });
    }

    public void Q4LightningIdxScore(IntPtr idxQ, IntPtr idxPoolPages, IntPtr scores, int posBase, int m, int nvMax, int scoreStride, IntPtr dPos = default, int topKPools = 512)
    {
        if (nvMax <= 0) return;
        Cuda.Launch(_q4LightningIdxScore, (nvMax + 63) / 64, m, 1, 256,
            new KArg[] { idxQ, idxPoolPages, scores, posBase, m, nvMax, scoreStride, dPos, topKPools });
    }

    public void Q4LightningIdxScoreTc(IntPtr idxQ, IntPtr idxPoolPages, IntPtr scores, int posBase, int m, int nvMax, int scoreStride)
    {
        if (nvMax <= 0) return;
        Cuda.Launch(_q4LightningIdxScoreTc, (nvMax + 31) / 32, (m + 15) / 16, 1, 128,
            new KArg[] { idxQ, idxPoolPages, scores, posBase, m, nvMax, scoreStride });
    }

    public void Q4IdxTopk512(IntPtr scores, IntPtr topPools, int posBase, int m, int scoreStride, int topK, IntPtr dPos = default)
    {
        Cuda.Launch(_q4IdxTopk512, m, 1, 1, 512,
            new KArg[] { scores, topPools, posBase, m, scoreStride, topK, dPos });
    }

    static readonly bool _qsaTc = Environment.GetEnvironmentVariable("T4_QSA_TC") != "0";

    public void Q4QsaAttn(IntPtr q, IntPtr gate, IntPtr pagesK, IntPtr pagesV, IntPtr topPools, IntPtr partial, IntPtr outBuf,
        int posBase, int m, int heads, int kvHeads, int headDim, int topKPools, float scale, IntPtr dPos = default)
    {
        if (heads / kvHeads == 8)
        {
            if (m <= 6 && partial != IntPtr.Zero)
            {
                int nSplits = m == 1 ? 40 : (m == 2 ? 20 : (m <= 4 ? 16 : 12));
                Cuda.Launch(_q4QsaAttnSplit, nSplits, m, kvHeads, 256,
                    new KArg[] { q, pagesK, pagesV, topPools, partial, posBase, m, heads, kvHeads, headDim, topKPools, scale, dPos, nSplits });
                Cuda.Launch(_q4QsaAttnReduce, m * heads, 1, 1, 256,
                    new KArg[] { partial, gate, outBuf, m, heads, headDim, nSplits });
            }
            else if (_qsaTc && headDim == 256)
            {
                Cuda.Launch(_q4QsaAttnPrefillTc, m, kvHeads, 1, 128,
                    new KArg[] { q, gate, pagesK, pagesV, topPools, outBuf, posBase, m, heads, kvHeads, headDim, topKPools, scale });
            }
            else
            {
                Cuda.Launch(_q4QsaAttnPrefill, m, kvHeads, 1, 256,
                    new KArg[] { q, gate, pagesK, pagesV, topPools, outBuf, posBase, m, heads, kvHeads, headDim, topKPools, scale });
            }
        }
        else
        {
            Cuda.Launch(_q4QsaAttnFwd, m * heads, 1, 1, 256,
                new KArg[] { q, gate, pagesK, pagesV, topPools, outBuf, posBase, m, heads, kvHeads, headDim, topKPools, scale, dPos });
        }
    }

    public void Q4ArgmaxBatch(IntPtr logits, int n, int m, IntPtr outPairs)
    {
        Cuda.Launch(_q4ArgmaxBatch, m, 1, 1, 1024, new KArg[] { logits, n, outPairs });
    }
}