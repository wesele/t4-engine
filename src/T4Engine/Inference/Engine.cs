using System.Diagnostics;
using T4Engine.GGUF;
using T4Engine.Native;

namespace T4Engine.Inference;

/// <summary>Model hyperparameters read from GGUF metadata (Qwen3.5 and Qwen4 architectures).</summary>
public sealed class EngineConfig
{
    public string Architecture = "qwen35";
    public bool IsQwen4 => Architecture == "qwen4exp";

    public int Hidden = 2560;
    public int Ffn = 9216;
    public int Layers = 32;
    public int TrunkLayers = 32;
    public int Heads = 16;
    public int KvHeads = 4;
    public int HeadDim = 256;
    public float Eps = 1e-6f;
    public float RopeBase = 1e7f;
    public int RopeDim = 64;          // partial RoPE: first 64 of HeadDim dims
    public int NumVHeads = 32;        // GDN value heads (ssm.inner_size / head)
    public int NumKHeads = 16;        // GDN key heads (ssm.group_count)
    public int HeadKDim = 128;        // ssm.state_size
    public int HeadVDim = 128;        // inner_size / numVHeads
    public int ConvKernel = 4;
    public int Vocab = 248320;
    public int Eos = 248046;
    public int FullAttnInterval = 4;

    // ---- Qwen4 (qwen4exp) specific ----
    public int HcCount = 4;
    public int HcLowRank = 256;
    public int ExpertCount;
    public int ExpertUsed;
    public int ExpertFfn;
    public int SharedFfn;
    public float ExpertWeightsScale;
    public int IdxHeads;
    public int IdxHeadDim;
    public int IdxTopK;
    public int IdxKpool;
    public int NextnLayers;
    public int PleLayer = -1;
    public int PleHeadDim;
    public int PleHeads;
    public int PleConvKernel;
    public int PleNgram;
    public bool[] IsRecurrentLayer = Array.Empty<bool>();

    public static EngineConfig From(GgufFile g)
    {
        string arch = g.GetString("general.architecture") ?? "qwen35";
        if (arch == "qwen4exp")
            return FromQwen4(g);

        var c = new EngineConfig
        {
            Architecture = arch,
            Hidden = checked((int)g.GetU32("qwen35.embedding_length")),
            Ffn = checked((int)g.GetU32("qwen35.feed_forward_length")),
            Layers = checked((int)g.GetU32("qwen35.block_count")),
            Heads = checked((int)g.GetU32("qwen35.attention.head_count")),
            KvHeads = checked((int)g.GetU32("qwen35.attention.head_count_kv")),
            HeadDim = checked((int)g.GetU32("qwen35.attention.key_length")),
            Eps = g.GetF32("qwen35.attention.layer_norm_rms_epsilon"),
            RopeBase = g.GetF32("qwen35.rope.freq_base"),
            RopeDim = checked((int)g.GetU32("qwen35.rope.dimension_count")),
            NumKHeads = checked((int)g.GetU32("qwen35.ssm.group_count")),
            HeadKDim = checked((int)g.GetU32("qwen35.ssm.state_size")),
            FullAttnInterval = checked((int)g.GetU32("qwen35.full_attention_interval")),
            Eos = checked((int)g.GetU32("tokenizer.ggml.eos_token_id")),
        };
        c.TrunkLayers = c.Layers;
        if (c.Eps <= 0) c.Eps = 1e-6f;
        c.NumVHeads = checked((int)g.GetU32("qwen35.ssm.time_step_rank"));
        c.HeadVDim = checked((int)g.GetU32("qwen35.ssm.inner_size")) / c.NumVHeads;
        c.ConvKernel = checked((int)g.GetU32("qwen35.ssm.conv_kernel"));
        return c;
    }

    static EngineConfig FromQwen4(GgufFile g)
    {
        int totalLayers = checked((int)g.GetU32("qwen4exp.block_count"));
        int nextn = (int)g.GetU32("qwen4exp.nextn_predict_layers");
        int trunk = totalLayers - nextn;
        var recr = g.GetBoolArray("qwen4exp.attention.recurrent_layers");
        int fullInt = (int)g.GetU32("qwen4exp.full_attention_interval");
        if (fullInt <= 0) fullInt = 4;
        if (recr == null || recr.Length < totalLayers)
        {
            recr = new bool[totalLayers];
            for (int i = 0; i < trunk; i++) recr[i] = ((i + 1) % fullInt) != 0;
        }
        var comp = g.GetU32Array("qwen4exp.attention.compress_ratios");
        int kpool = 0;
        if (comp != null)
            foreach (var r in comp) if (r > 0) { kpool = (int)r; break; }

        var pleLayers = g.GetU32Array("qwen4exp.ple.layers");
        int pleLayer = (pleLayers != null && pleLayers.Length > 0) ? (int)pleLayers[0] : -1;
        int pleNgram = (int)g.GetU32("qwen4exp.ple.ngram_size");
        int pleHpn = (int)g.GetU32("qwen4exp.ple.heads_per_ngram");

        int numVHeads = checked((int)g.GetU32("qwen4exp.ssm.time_step_rank"));
        int innerSize = checked((int)g.GetU32("qwen4exp.ssm.inner_size"));
        float eps = g.GetF32("qwen4exp.attention.layer_norm_rms_epsilon");
        if (eps <= 0) eps = 1e-6f;

        var c = new EngineConfig
        {
            Architecture = "qwen4exp",
            Hidden = checked((int)g.GetU32("qwen4exp.embedding_length")),
            Layers = totalLayers,
            TrunkLayers = trunk,
            NextnLayers = nextn,
            Heads = checked((int)g.GetU32("qwen4exp.attention.head_count")),
            KvHeads = checked((int)g.GetU32("qwen4exp.attention.head_count_kv")),
            HeadDim = checked((int)g.GetU32("qwen4exp.attention.key_length")),
            Eps = eps,
            RopeBase = g.GetF32("qwen4exp.rope.freq_base"),
            RopeDim = checked((int)g.GetU32("qwen4exp.rope.dimension_count")),
            NumKHeads = checked((int)g.GetU32("qwen4exp.ssm.group_count")),
            HeadKDim = checked((int)g.GetU32("qwen4exp.ssm.state_size")),
            NumVHeads = numVHeads,
            HeadVDim = innerSize / numVHeads,
            ConvKernel = checked((int)g.GetU32("qwen4exp.ssm.conv_kernel")),
            FullAttnInterval = fullInt,
            Eos = checked((int)g.GetU32("tokenizer.ggml.eos_token_id")),
            HcCount = checked((int)g.GetU32("qwen4exp.hyper_connection.count")),
            HcLowRank = checked((int)g.GetU32("qwen4exp.hyper_connection.low_rank")),
            ExpertCount = checked((int)g.GetU32("qwen4exp.expert_count")),
            ExpertUsed = checked((int)g.GetU32("qwen4exp.expert_used_count")),
            ExpertFfn = checked((int)g.GetU32("qwen4exp.expert_feed_forward_length")),
            SharedFfn = checked((int)g.GetU32("qwen4exp.expert_shared_feed_forward_length")),
            ExpertWeightsScale = g.GetF32("qwen4exp.expert_weights_scale"),
            IdxHeads = checked((int)g.GetU32("qwen4exp.attention.indexer.head_count")),
            IdxHeadDim = checked((int)g.GetU32("qwen4exp.attention.indexer.key_length")),
            IdxTopK = checked((int)g.GetU32("qwen4exp.attention.indexer.top_k")),
            IdxKpool = kpool,
            PleLayer = pleLayer,
            PleHeadDim = (int)g.GetU32("qwen4exp.embedding_length_per_layer_input"),
            PleNgram = pleNgram,
            PleHeads = pleNgram > 1 ? (pleNgram - 1) * pleHpn : 0,
            PleConvKernel = (int)g.GetU32("qwen4exp.ple.conv_kernel"),
            IsRecurrentLayer = recr,
        };
        c.Ffn = c.SharedFfn;
        return c;
    }
}

public sealed class Tp2Peer
{
    public int Rank;
    public int VocabOffset;
    public IntPtr HostBuf0;
    public IntPtr HostBuf1;
    public IntPtr Seq0;
    public IntPtr Seq1;
    public IntPtr[] PfDev0;
    public IntPtr[] PfDev1;
    public IntPtr[] PfCpuHost0;
    public IntPtr[] PfCpuHost1;
    public IntPtr[] EvWrite0;
    public IntPtr[] EvWrite1;
    public IntPtr[] EvRead0;
    public IntPtr[] EvRead1;
    public Barrier SyncBarrier;
    public bool UseP2p;
    public uint Epoch;
    public long PfStep;
}

/// <summary>
/// Inference engine for Qwen3.5-4B (GDN hybrid), supporting both single-GPU and
/// dual-GPU Tensor Parallelism (TP=2 via <see cref="Tp2Peer"/>).
/// </summary>
public sealed class Engine : IInferenceEngine
{
    public Cuda Cuda;
    public GpuKernels K;
    public WeightStore WS;
    public EngineConfig Cfg { get; }
    public int MaxSeq { get; }

    /// <summary>Number of tokens processed so far (== position of the next token).</summary>
    public int Pos { get; private set; }

    readonly Tp2Peer _tp;
    IntPtr _dArEpoch;
    readonly float[] _argmaxValHost = new float[1];

    // ---- per-layer device state ----
    public const int KvPageSize = 256;
    readonly bool[] _isAttn;
    readonly IntPtr[] _gdnState = new IntPtr[64];   // [32 heads][128*128] f32, transposed per head
    readonly IntPtr[] _gdnAbW16 = new IntPtr[64];   // [64, 2560] f16 pre-dequantized alpha+beta weights
    readonly IntPtr[] _convRing = new IntPtr[64];   // [3][8192] f32
    readonly IntPtr[] _convWT = new IntPtr[64];     // [4][8192] f32 (tap-major)
    readonly int[] _convWrite = new int[64];

    // Paged KV cache: each page holds [kvHeads][256][headDim] f16 (allocated on demand up to MaxSeq, e.g. 307200)
    readonly int _kvMaxPages;
    int _kvAllocatedPages;
    readonly ulong[][] _kvHostPagesK = new ulong[64][];
    readonly ulong[][] _kvHostPagesV = new ulong[64][];
    readonly IntPtr[] _kvDevPagesK = new IntPtr[64];
    readonly IntPtr[] _kvDevPagesV = new IntPtr[64];
    IntPtr _fdPartial;

    // ---- per-layer tensor views ----
    sealed class LayerT
    {
        public TensorView Norm, PostNorm, FfnGate, FfnUp, FfnDown;
        // GDN
        public TensorView Qkv, Gate, Alpha, Beta, SsmA, DtBias, SsmNorm, SsmOut;
        // attention
        public TensorView Q, K, V, QNorm, KNorm, Out;
    }
    readonly LayerT[] _lt;

    // ---- scratch ----
    IntPtr _x, _n1, _n2, _qkv, _z, _convOut, _gated, _proj;
    IntPtr _qf, _q, _gate, _k, _v, _attnOut, _g, _u;
    IntPtr _logits, _tokIds, _dPos, _freqs, _argmaxIdx, _argmaxVal;
    readonly int[] _argmaxHost = new int[1];
    IntPtr _xqEo, _xqSeq, _xmeta;
    IntPtr _decodeGraph;
    TensorView _emb, _outNorm;

    // ---- batched-prefill scratch (lazily allocated, sized for the largest chunk) ----
    int _pfCap;
    readonly List<IntPtr> _pfBufs = new();
    IntPtr _pfTok, _pfX, _pfN1, _pfN2, _pfProj, _pfQkv, _pfConvOut, _pfZ, _pfGated,
           _pfQf, _pfK, _pfV, _pfG, _pfU,
           _pfN1x16, _pfN2x16, _pfGatedx16, _pfUx16, _pfAttnOutx16;
    IntPtr _pfN1x8, _pfN2x8, _pfGatedx8, _pfUx8, _pfAttnOutx8;
    IntPtr _pfN1Scale, _pfN2Scale, _pfGatedScale, _pfUScale, _pfAttnOutScale, _pfPartial16;
    // chunked-GDN prep scratch (batched path): precomputed q/k norms + decay/beta + WY buffers
    IntPtr _pfQkN, _pfDecay, _pfBeta, _pfAb, _pfGdnGamma, _pfGdnM, _pfGdnU, _pfGdnW;
    // per-layer f32 dequant scratch for the Q8_0 alpha/beta projections (gdn_wdeq);
    // refilled per layer just before gdn_ab, so one pair suffices for all layers.
    IntPtr _pfWdeqA, _pfWdeqB;

    double _hostAttnGemmMs;
    int _hostAttnGemmCalls;
    readonly List<IntPtr> _hgPairs = new();

    // ---- optional coarse phase profiling (decode) ----
    public bool Prof { get; set; }
    IntPtr _evA, _evB, _evC;

    public Engine(Cuda cuda, GpuKernels kernels, WeightStore ws, EngineConfig cfg, int maxSeq, Tp2Peer tp = null)
    {
        Cuda = cuda; K = kernels; WS = ws; Cfg = cfg; MaxSeq = maxSeq; _tp = tp;
        cuda.BindContext();
        _isAttn = new bool[cfg.Layers];
        _lt = new LayerT[cfg.Layers];

        _emb = ws.Get("token_embd.weight");
        _outNorm = ws.Get("output_norm.weight");
        cfg.Vocab = _emb.Rows;   // tied LM head: vocab == token_embd rows

        int qkvDim = cfg.HeadKDim * cfg.NumKHeads * 2 + cfg.HeadVDim * cfg.NumVHeads; // 8192
        int zDim = cfg.HeadVDim * cfg.NumVHeads;                                       // 4096
        _kvMaxPages = (maxSeq + KvPageSize - 1) / KvPageSize;

        for (int l = 0; l < cfg.Layers; l++)
        {
            string p = $"blk.{l}.";
            var t = new LayerT
            {
                Norm = ws.Get(p + "attn_norm.weight"),
                PostNorm = ws.Get(p + "post_attention_norm.weight"),
                FfnGate = ws.Get(p + "ffn_gate.weight"),
                FfnUp = ws.Get(p + "ffn_up.weight"),
                FfnDown = ws.Get(p + "ffn_down.weight"),
            };
            bool attn = ws.TryGet(p + "attn_q.weight", out var aq);
            _isAttn[l] = attn;
            if (attn)
            {
                t.Q = aq;
                t.K = ws.Get(p + "attn_k.weight");
                t.V = ws.Get(p + "attn_v.weight");
                t.QNorm = ws.Get(p + "attn_q_norm.weight");
                t.KNorm = ws.Get(p + "attn_k_norm.weight");
                t.Out = ws.Get(p + "attn_output.weight");
                _kvHostPagesK[l] = new ulong[_kvMaxPages];
                _kvHostPagesV[l] = new ulong[_kvMaxPages];
                _kvDevPagesK[l] = cuda.Alloc((long)_kvMaxPages * 8);
                _kvDevPagesV[l] = cuda.Alloc((long)_kvMaxPages * 8);
            }
            else
            {
                t.Qkv = ws.Get(p + "attn_qkv.weight");
                t.Gate = ws.Get(p + "attn_gate.weight");
                t.Alpha = ws.Get(p + "ssm_alpha.weight");
                t.Beta = ws.Get(p + "ssm_beta.weight");
                t.SsmA = ws.Get(p + "ssm_a");
                t.DtBias = ws.Get(p + "ssm_dt.bias");
                t.SsmNorm = ws.Get(p + "ssm_norm.weight");
                t.SsmOut = ws.Get(p + "ssm_out.weight");

                _gdnState[l] = cuda.Alloc((long)cfg.NumVHeads * cfg.HeadKDim * cfg.HeadVDim * 4);
                _gdnAbW16[l] = cuda.Alloc(2L * cfg.NumVHeads * cfg.Hidden * 2);
                K.GdnAbDeqF16(t.Alpha.Dev, t.Beta.Dev, t.Alpha.RowBytes, _gdnAbW16[l], cfg.NumVHeads, cfg.Hidden);
                _convRing[l] = cuda.Alloc(3L * qkvDim * 4);
                _convWT[l] = cuda.Alloc(4L * qkvDim * 4);
                // transpose conv1d [8192x4] -> WT [4x8192] (tap-major)
                K.ConvTranspose(ws.Get(p + "ssm_conv1d.weight").Dev, _convWT[l], qkvDim, cfg.ConvKernel);
            }
            _lt[l] = t;
            // Precompute per-row INT8 scales for W8A8 prefill GEMMs (~9 MB total across 200 tensors)
            K.EnsureRowScales(t.FfnGate);
            K.EnsureRowScales(t.FfnUp);
            K.EnsureRowScales(t.FfnDown);
            if (attn)
            {
                K.EnsureRowScales(t.Q);
                K.EnsureRowScales(t.K);
                K.EnsureRowScales(t.V);
                K.EnsureRowScales(t.Out);
            }
            else
            {
                K.EnsureRowScales(t.Qkv);
                K.EnsureRowScales(t.Gate);
                K.EnsureRowScales(t.SsmOut);
            }
        }

        // scratch
        _x = cuda.Alloc(cfg.Hidden * 4L);
        _n1 = cuda.Alloc(cfg.Hidden * 4L);
        _n2 = cuda.Alloc(cfg.Hidden * 4L);
        _qkv = cuda.Alloc(qkvDim * 4L);
        _z = cuda.Alloc(zDim * 4L);
        _convOut = cuda.Alloc(qkvDim * 4L);
        _gated = cuda.Alloc(zDim * 4L);
        _proj = cuda.Alloc(cfg.Hidden * 4L);
        _qf = cuda.Alloc(cfg.Heads * 2 * cfg.HeadDim * 4L);
        _q = cuda.Alloc(cfg.Heads * cfg.HeadDim * 4L);
        _gate = cuda.Alloc(cfg.Heads * cfg.HeadDim * 4L);
        _k = cuda.Alloc(cfg.KvHeads * cfg.HeadDim * 4L);
        _v = cuda.Alloc(cfg.KvHeads * cfg.HeadDim * 4L);
        _attnOut = cuda.Alloc(cfg.Heads * cfg.HeadDim * 4L);
        _g = cuda.Alloc(cfg.Ffn * 4L);
        _u = cuda.Alloc(cfg.Ffn * 4L);
        _logits = cuda.Alloc(cfg.Vocab * 4L);
        _tokIds = cuda.Alloc(4);
        _dPos = cuda.Alloc(4);
        _dArEpoch = cuda.Alloc(4);
        cuda.Memset(_dArEpoch, 0, 4);
        int maxQuantCols = Math.Max(cfg.Ffn, Math.Max(cfg.Hidden, zDim));
        _xqEo = cuda.Alloc(maxQuantCols);
        _xqSeq = cuda.Alloc(maxQuantCols);
        _xmeta = cuda.Alloc((maxQuantCols / 32) * 8L);
        _freqs = cuda.Alloc((cfg.RopeDim / 2) * 4L);
        _argmaxIdx = cuda.Alloc(4);
        _argmaxVal = cuda.Alloc(4);
        _fdPartial = cuda.Alloc((long)cfg.Heads * 16 * 258 * 4);

        // rope frequencies: freqs[i] = base^(-2i/ropeDim)
        var freqs = new float[cfg.RopeDim / 2];
        for (int i = 0; i < freqs.Length; i++)
            freqs[i] = (float)(1.0 / Math.Pow(cfg.RopeBase, 2.0 * i / cfg.RopeDim));
        cuda.HtoD(_freqs, freqs);

        // Pre-allocate first 16 pages (4096 tokens) so short prompts have zero page-alloc jitter
        EnsureKvPages(Math.Min(maxSeq, 4096));

        Cuda.Sync();
        WarmCublas();
    }

    public void EnsureKvPages(int totalTokens)
    {
        if (totalTokens > MaxSeq)
            throw new InvalidOperationException($"sequence length {totalTokens} exceeds configured max-seq {MaxSeq}");
        int needPages = (totalTokens + KvPageSize - 1) / KvPageSize;
        if (needPages <= _kvAllocatedPages) return;
        long pageBytes = (long)Cfg.KvHeads * KvPageSize * Cfg.HeadDim * 2;
        int oldPages = _kvAllocatedPages;
        for (int l = 0; l < Cfg.Layers; l++)
        {
            if (!_isAttn[l]) continue;
            for (int p = oldPages; p < needPages; p++)
            {
                _kvHostPagesK[l][p] = (ulong)Cuda.Alloc(pageBytes).ToInt64();
                _kvHostPagesV[l][p] = (ulong)Cuda.Alloc(pageBytes).ToInt64();
            }
            Cuda.HtoD(_kvDevPagesK[l], _kvHostPagesK[l], needPages);
            Cuda.HtoD(_kvDevPagesV[l], _kvHostPagesV[l], needPages);
        }
        _kvAllocatedPages = needPages;
    }

    /// <summary>
    /// One-time cuBLAS initialization: the first GemmEx of a process pays handle
    /// creation, workspace setup and kernel/heuristic loading (~160 ms measured on
    /// T4). Absorb that here (engine init, like the weight upload) with a small
    /// representative GEMM so the first batched-prefill GEMM runs at full speed.
    /// </summary>
    void WarmCublas()
    {
        const int m = 256, n = 8192, k = 2560;
        IntPtr a = Cuda.Alloc((long)m * k * 2), b = Cuda.Alloc((long)n * k * 2), c = Cuda.Alloc((long)m * n * 4);
        Cuda.Memset(a, 0, (long)m * k * 2);
        Cuda.Memset(b, 0, (long)n * k * 2);
        var sw = System.Diagnostics.Stopwatch.StartNew();
        Cuda.GemmF16F32(a, b, c, m, n, k);
        Cuda.GemmI8I32(a, b, c, m, n, k);
        Cuda.Sync();
        sw.Stop();
        Console.Error.WriteLine($"[init] cublas warmup {m}x{n}x{k}: {sw.Elapsed.TotalMilliseconds:F1} ms (one-time)");
        Cuda.Free(a); Cuda.Free(b); Cuda.Free(c);
    }

    /// <summary>Zero all recurrent state (GDN state, conv rings) and reset position.</summary>
    public void Reset()
    {
        int qkvDim = Cfg.HeadKDim * Cfg.NumKHeads * 2 + Cfg.HeadVDim * Cfg.NumVHeads;
        for (int l = 0; l < Cfg.Layers; l++)
        {
            if (_isAttn[l]) continue;
            Cuda.Memset(_gdnState[l], 0, (long)Cfg.NumVHeads * Cfg.HeadKDim * Cfg.HeadVDim * 4);
            Cuda.Memset(_convRing[l], 0, 3L * qkvDim * 4);
            _convWrite[l] = 0;
        }
        Pos = 0;
        if (_tp != null) _tp.PfStep = 0;
        Cuda.Sync();
    }

    /// <summary>Run one full forward pass for a single token; leaves logits in device buffer.</summary>
    public void ForwardToken(int tokenId)
    {
        var c = Cfg;
        if (Pos >= MaxSeq)
            throw new InvalidOperationException($"sequence position {Pos} reached max-seq {MaxSeq}");
        EnsureKvPages(Pos + 1);

        bool useDp4a = Environment.GetEnvironmentVariable("T4_DECODE_FP32") != "1";
        bool useGraph = Environment.GetEnvironmentVariable("T4_GRAPH") != "0"
                     && !Prof && !K.Prof && c.ConvKernel == 4;

        Cuda.MemsetU32Async(_tokIds, (uint)tokenId);
        Cuda.MemsetU32Async(_dPos, (uint)Pos);
        if (_tp != null)
        {
            _tp.Epoch++;
            Cuda.MemsetU32Async(_dArEpoch, _tp.Epoch);
        }

        if (Prof && _evA == IntPtr.Zero) { _evA = Cuda.CreateEvent(); _evB = Cuda.CreateEvent(); _evC = Cuda.CreateEvent(); }

        if (useGraph)
        {
            if (_decodeGraph == IntPtr.Zero)
            {
                Cuda.Sync();
                Cuda.BeginCapture();
                EmitForwardTokenKernels(useDp4a, useDevicePos: true);
                _decodeGraph = Cuda.EndCaptureInstantiate();
            }
            Cuda.LaunchGraph(_decodeGraph);
        }
        else
        {
            EmitForwardTokenKernels(useDp4a, useDevicePos: false);
        }

        Pos++;
        for (int l = 0; l < c.Layers; l++)
            if (!_isAttn[l]) _convWrite[l] = (_convWrite[l] + 1) % (c.ConvKernel - 1);
    }

    void EmitForwardTokenKernels(bool useDp4a, bool useDevicePos)
    {
        var c = Cfg;
        int qkvDim = c.HeadKDim * c.NumKHeads * 2 + c.HeadVDim * c.NumVHeads;
        int zDim = c.HeadVDim * c.NumVHeads;
        int qkDim = c.HeadKDim * c.NumKHeads;   // 2048
        int vDim = c.HeadVDim * c.NumVHeads;    // 4096
        IntPtr dPos = useDevicePos ? _dPos : IntPtr.Zero;

        int vocabOff = _tp != null ? _tp.VocabOffset : 0;
        if (Prof) Cuda.RecordEvent(_evA);
        if (_emb.PlaneMode == 4) K.EmbedPlane(_tokIds, _emb.PQ, _emb.PSC, _x, 1, c.Hidden, _emb.Rows, vocabOff);
        else if (_emb.PlaneMode == 5) K.EmbedPlane2P(_tokIds, _emb.PQ, _emb.PSC, _x, 1, c.Hidden, _emb.Rows, vocabOff);
        else K.Embed(_tokIds, _emb.Dev, _emb.RowBytes, _x, 1, c.Hidden, _emb.Rows, vocabOff);

        if (_tp != null)
        {
            if (useDp4a)
                K.Tp2AllReduceRmsNormQ8(_x, _lt[0].Norm.Dev, !_isAttn[0] ? _n1 : IntPtr.Zero, _xqEo, IntPtr.Zero, _xmeta,
                    _tp.HostBuf0, _tp.HostBuf1, _tp.Seq0, _tp.Seq1, _dArEpoch, _tp.Rank, 0, c.Hidden, c.Eps);
            else
                K.Tp2AllReduceRmsNorm(_x, _lt[0].Norm.Dev, _n1, IntPtr.Zero,
                    _tp.HostBuf0, _tp.HostBuf1, _tp.Seq0, _tp.Seq1, _dArEpoch, _tp.Rank, 0, c.Hidden, c.Eps);
        }
        else if (useDp4a)
            K.RmsNormQ8(_x, _lt[0].Norm.Dev, !_isAttn[0] ? _n1 : IntPtr.Zero, _xqEo, IntPtr.Zero, _xmeta, c.Hidden, c.Eps);
        else
            K.RmsNorm(_x, _lt[0].Norm.Dev, _n1, IntPtr.Zero, 1, c.Hidden, c.Eps);

        for (int l = 0; l < c.Layers; l++)
        {
            var t = _lt[l];

            if (!_isAttn[l])
            {
                if (useDp4a)
                {
                    K.GemvDp4a(t.Qkv, _xqEo, _xqSeq, _xmeta, _qkv);
                    K.GemvDp4a(t.Gate, _xqEo, _xqSeq, _xmeta, _z);
                }
                else
                {
                    K.GemvQ(t.Qkv, _n1, _qkv);
                    K.GemvQ(t.Gate, _n1, _z);
                }

                K.ConvStep(_qkv, _convWT[l], _convRing[l], _convOut, 1, _convWrite[l], qkvDim, dPos);

                K.GdnStep(_convOut, _z, t.SsmA.Dev, t.DtBias.Dev, t.SsmNorm.Dev,
                          t.Alpha.Dev, t.Beta.Dev, t.Alpha.RowBytes, _n1, c.Hidden,
                          _gdnState[l], _gated, 1, qkDim, vDim, zDim,
                          c.NumVHeads, c.NumKHeads, c.HeadKDim, c.HeadVDim, c.Eps);

                if (useDp4a)
                {
                    K.QuantizeX(_gated, _xqEo, _xqSeq, _xmeta, zDim);
                    K.GemvDp4a(t.SsmOut, _xqEo, _xqSeq, _xmeta, _proj);
                }
                else
                {
                    K.GemvQ(t.SsmOut, _gated, _proj);
                }
            }
            else
            {
                if (useDp4a)
                {
                    K.GemvDp4a(t.Q, _xqEo, _xqSeq, _xmeta, _qf);
                    K.GemvDp4a(t.K, _xqEo, _xqSeq, _xmeta, _k);
                    K.GemvDp4a(t.V, _xqEo, _xqSeq, _xmeta, _v);
                }
                else
                {
                    K.GemvQ(t.Q, _n1, _qf);
                    K.GemvQ(t.K, _n1, _k);
                    K.GemvQ(t.V, _n1, _v);
                }

                int ropeHalf = c.RopeDim / 2;
                K.QkNormRopeStrided(_qf, t.QNorm.Dev, _freqs, dPos, Pos, 1, c.Heads, c.HeadDim, c.HeadDim * 2, ropeHalf, c.Eps);
                K.QkNormRopeStrided(_k, t.KNorm.Dev, _freqs, dPos, Pos, 1, c.KvHeads, c.HeadDim, c.HeadDim, ropeHalf, c.Eps);

                K.KvAppendPaged(_k, _v, _kvDevPagesK[l], _kvDevPagesV[l], dPos, Pos, 1, c.KvHeads, c.HeadDim);

                float scale = 1.0f / (float)Math.Sqrt(c.HeadDim);
                K.FlashDecode(_qf, c.HeadDim * 2, _kvDevPagesK[l], _kvDevPagesV[l], _fdPartial,
                              Cuda.Ptr(_qf, c.HeadDim * 4L), c.HeadDim * 2, _attnOut,
                              dPos, Pos, c.Heads, c.KvHeads, scale);

                if (useDp4a)
                {
                    K.QuantizeX(_attnOut, _xqEo, _xqSeq, _xmeta, c.Heads * c.HeadDim);
                    K.GemvDp4a(t.Out, _xqEo, _xqSeq, _xmeta, _proj);
                }
                else
                {
                    K.GemvQ(t.Out, _attnOut, _proj);
                }
            }

            if (useDp4a)
            {
                if (_tp != null)
                    K.Tp2AddRmsNormQ8(_x, _proj, t.PostNorm.Dev, IntPtr.Zero, _xqEo, IntPtr.Zero, _xmeta,
                        _tp.HostBuf0, _tp.HostBuf1, _tp.Seq0, _tp.Seq1, _dArEpoch, _tp.Rank, 1 + 2 * l, c.Hidden, c.Eps);
                else
                    K.AddRmsNormQ8(_x, _proj, t.PostNorm.Dev, IntPtr.Zero, _xqEo, IntPtr.Zero, _xmeta, c.Hidden, c.Eps);
                K.GemvDp4a(t.FfnGate, _xqEo, _xqSeq, _xmeta, _g);
                K.GemvDp4aSil(t.FfnUp, _xqEo, _xmeta, _u, _g);
                K.QuantizeX(_u, _xqEo, _xqSeq, _xmeta, c.Ffn);
                K.GemvDp4a(t.FfnDown, _xqEo, _xqSeq, _xmeta, _proj);
            }
            else
            {
                if (_tp != null)
                    K.Tp2AddRmsNorm(_x, _proj, t.PostNorm.Dev, _n2, IntPtr.Zero,
                        _tp.HostBuf0, _tp.HostBuf1, _tp.Seq0, _tp.Seq1, _dArEpoch, _tp.Rank, 1 + 2 * l, c.Hidden, c.Eps);
                else
                    K.AddRmsNorm(_x, _proj, t.PostNorm.Dev, _n2, IntPtr.Zero, 1, c.Hidden, c.Eps);
                K.GemvQ(t.FfnGate, _n2, _g);
                K.GemvSilPlane(t.FfnUp, _n2, _u, _g);
                K.GemvQ(t.FfnDown, _u, _proj);
            }

            IntPtr nextNorm = (l + 1 < c.Layers) ? _lt[l + 1].Norm.Dev : _outNorm.Dev;
            if (_tp != null)
            {
                if (useDp4a && l + 1 < c.Layers)
                    K.Tp2AddRmsNormQ8(_x, _proj, nextNorm, !_isAttn[l + 1] ? _n1 : IntPtr.Zero, _xqEo, IntPtr.Zero, _xmeta,
                        _tp.HostBuf0, _tp.HostBuf1, _tp.Seq0, _tp.Seq1, _dArEpoch, _tp.Rank, 2 + 2 * l, c.Hidden, c.Eps);
                else if (useDp4a && _emb.PlaneMode == 5)
                    K.Tp2AddRmsNormQ8(_x, _proj, nextNorm, IntPtr.Zero, IntPtr.Zero, _xqSeq, _xmeta,
                        _tp.HostBuf0, _tp.HostBuf1, _tp.Seq0, _tp.Seq1, _dArEpoch, _tp.Rank, 2 + 2 * l, c.Hidden, c.Eps);
                else
                    K.Tp2AddRmsNorm(_x, _proj, nextNorm, _n1, IntPtr.Zero,
                        _tp.HostBuf0, _tp.HostBuf1, _tp.Seq0, _tp.Seq1, _dArEpoch, _tp.Rank, 2 + 2 * l, c.Hidden, c.Eps);
            }
            else if (useDp4a)
            {
                if (l + 1 < c.Layers)
                    K.AddRmsNormQ8(_x, _proj, nextNorm, !_isAttn[l + 1] ? _n1 : IntPtr.Zero, _xqEo, IntPtr.Zero, _xmeta, c.Hidden, c.Eps);
                else if (_emb.PlaneMode == 5)
                    K.AddRmsNormQ8(_x, _proj, nextNorm, IntPtr.Zero, IntPtr.Zero, _xqSeq, _xmeta, c.Hidden, c.Eps);
                else
                    K.AddRmsNorm(_x, _proj, nextNorm, _n1, IntPtr.Zero, 1, c.Hidden, c.Eps);
            }
            else
            {
                K.AddRmsNorm(_x, _proj, nextNorm, _n1, IntPtr.Zero, 1, c.Hidden, c.Eps);
            }
        }

        if (Prof) Cuda.RecordEvent(_evB);
        if (useDp4a && _emb.PlaneMode == 5)
            K.GemvDp4a(_emb, _xqEo, _xqSeq, _xmeta, _logits);
        else
            K.GemvQ(_emb, _n1, _logits);
        if (Prof) Cuda.RecordEvent(_evC);
    }

    // ---- batched prefill ----

    IntPtr PfAlloc(long bytes)
    {
        IntPtr p = Cuda.Alloc(bytes);
        _pfBufs.Add(p);
        return p;
    }

    /// <summary>(Re)allocate the batched-prefill multi-row buffers for a chunk of `chunk` tokens.</summary>
    void EnsurePrefillBuffers(int chunk)
    {
        if (_pfTok != IntPtr.Zero && _pfCap >= chunk) return;
        foreach (var p in _pfBufs) Cuda.Free(p);   // a larger chunk was requested
        _pfBufs.Clear();
        var c = Cfg;
        long H = c.Hidden;                                                          // 2560
        int qkvD = c.HeadKDim * c.NumKHeads * 2 + c.HeadVDim * c.NumVHeads;        // 8192
        int zD = c.HeadVDim * c.NumVHeads;                                         // 4096
        int qfD = c.Heads * 2 * c.HeadDim;                                         // 8192
        int qD = c.Heads * c.HeadDim;                                              // 4096
        int kvD = c.KvHeads * c.HeadDim;                                           // 1024
        int ff = c.Ffn;                                                            // 9216
        int pChunk = (chunk + 3) & ~3;   // +3 padding for IMMA INT8 alignment
        _pfTok = PfAlloc(pChunk * 4L);
        _pfX = PfAlloc(pChunk * H * 4);
        _pfN1 = PfAlloc(pChunk * H * 4);
        _pfN2 = PfAlloc(pChunk * H * 4);
        _pfProj = PfAlloc(pChunk * H * 4);
        _pfQkv = PfAlloc(pChunk * qkvD * 4L);
        _pfConvOut = PfAlloc(pChunk * qkvD * 4L);
        _pfQf = PfAlloc(pChunk * qfD * 4L);
        _pfZ = PfAlloc(pChunk * zD * 4L);
        _pfGated = PfAlloc(pChunk * zD * 4L);
        _pfK = PfAlloc(pChunk * kvD * 4L);
        _pfV = PfAlloc(pChunk * kvD * 4L);
        _pfG = PfAlloc(pChunk * ff * 4L);
        _pfU = PfAlloc(pChunk * ff * 4L);
        _pfN1x16 = PfAlloc(pChunk * H * 2);
        _pfN2x16 = PfAlloc(pChunk * H * 2);
        _pfGatedx16 = PfAlloc(pChunk * zD * 2);
        _pfUx16 = PfAlloc(pChunk * ff * 2);
        _pfAttnOutx16 = PfAlloc(pChunk * qD * 2);
        _pfN1x8 = PfAlloc(pChunk * H);
        _pfN2x8 = PfAlloc(pChunk * H);
        _pfGatedx8 = PfAlloc(pChunk * zD);
        _pfUx8 = PfAlloc(pChunk * ff);
        _pfAttnOutx8 = PfAlloc(pChunk * qD);
        _pfN1Scale = PfAlloc(pChunk * 4L);
        _pfN2Scale = PfAlloc(pChunk * 4L);
        _pfGatedScale = PfAlloc(pChunk * 4L);
        _pfUScale = PfAlloc(pChunk * 4L);
        _pfAttnOutScale = PfAlloc(pChunk * 4L);
        _pfPartial16 = _tp != null ? PfAlloc(pChunk * H * 2) : IntPtr.Zero;
        // chunked-GDN prep: q/k norms [chunk][2][kHeads][hkd] f32 + decay/beta [chunk][vHeads] + WY buffers
        _pfQkN = PfAlloc((long)chunk * 2 * c.NumKHeads * c.HeadKDim * 4);
        _pfDecay = PfAlloc((long)chunk * c.NumVHeads * 4);
        _pfBeta = PfAlloc((long)chunk * c.NumVHeads * 4);
        _pfAb = PfAlloc((long)chunk * 2 * c.NumVHeads * 4);
        int gdnChunks = (chunk + 63) / 64;
        _pfGdnGamma = PfAlloc((long)gdnChunks * c.NumVHeads * 64 * 4);
        _pfGdnM = PfAlloc((long)gdnChunks * c.NumVHeads * 64 * 64 * 2);
        _pfGdnU = PfAlloc((long)gdnChunks * c.NumVHeads * 64 * 128 * 2);
        _pfGdnW = PfAlloc((long)gdnChunks * c.NumVHeads * 64 * 128 * 2);
        _pfWdeqA = PfAlloc((long)c.NumVHeads * c.Hidden * 4);
        _pfWdeqB = PfAlloc((long)c.NumVHeads * c.Hidden * 4);
        long scratch = 48L << 20;
        K.SetGemmScratch(PfAlloc(scratch), scratch);
        if (Environment.GetEnvironmentVariable("T4_DEQ_OVERLAP") == "1")
            K.SetGemmScratch2(PfAlloc(scratch), scratch);
        _pfCap = chunk;
    }

    /// <summary>
    /// Batched prefill: process the prompt in chunks of `chunk` tokens. Uses Paged KV
    /// cache + sm_75 Tensor-Core FlashAttention-2 (zero O(m*nCols) scores/probs),
    /// supporting up to 300K+ context.
    /// </summary>
    IntPtr Tp2ExchangeF16(int m, int hidden, out int slot)
    {
        long step = _tp.PfStep++;
        slot = (int)(step & 1);
        IntPtr myCpu = (_tp.Rank == 0 ? _tp.PfCpuHost0 : _tp.PfCpuHost1)[slot];
        IntPtr myEvW = (_tp.Rank == 0 ? _tp.EvWrite0 : _tp.EvWrite1)[slot];
        IntPtr peerEvW = (_tp.Rank == 0 ? _tp.EvWrite1 : _tp.EvWrite0)[slot];
        IntPtr peerEvR = (_tp.Rank == 0 ? _tp.EvRead1 : _tp.EvRead0)[slot];
        IntPtr peerDev = (_tp.Rank == 0 ? _tp.PfDev1 : _tp.PfDev0)[slot];
        if (step >= 2)
            Cuda.StreamWaitEvent(Cuda.Stream, peerEvR);
        Cuda.DtoHAsync(myCpu, _pfPartial16, (long)m * hidden * 2);
        Cuda.RecordEvent(myEvW);
        _tp.SyncBarrier.SignalAndWait();
        Cuda.StreamWaitEvent(Cuda.Stream, peerEvW);
        return peerDev;
    }

    void Tp2MarkReadDone(int slot)
    {
        Cuda.RecordEvent((_tp.Rank == 0 ? _tp.EvRead0 : _tp.EvRead1)[slot]);
    }

    public void Prefill(int[] ids, int chunk = 2048, Action<int, int> onProgress = null)
    {
        if (ids == null || ids.Length == 0) return;
        if (_tp != null && chunk > 4096) chunk = 4096;
        var c = Cfg;
        if (Pos + ids.Length > MaxSeq)
            throw new InvalidOperationException($"prefill ({Pos} + {ids.Length}) exceeds configured max-seq {MaxSeq}");
        EnsureKvPages(Pos + ids.Length);

        _hostAttnGemmMs = 0; _hostAttnGemmCalls = 0;
        foreach (var ev in _hgPairs) Cuda.DestroyEvent(ev);
        _hgPairs.Clear();
        int qkvDim = c.HeadKDim * c.NumKHeads * 2 + c.HeadVDim * c.NumVHeads;   // 8192
        int zDim = c.HeadVDim * c.NumVHeads;                                    // 4096
        int qkDim = c.HeadKDim * c.NumKHeads;                                   // 2048
        EnsurePrefillBuffers(Math.Min(chunk, ids.Length));

        int pos = Pos;
        int mLast = 0;
        int totalChunks = (ids.Length + chunk - 1) / chunk;
        int chunkIdx = 0;
        int vocabOff = _tp != null ? _tp.VocabOffset : 0;
        for (int start = 0; start < ids.Length; start += chunk)
        {
            chunkIdx++;
            int m = Math.Min(chunk, ids.Length - start);
            mLast = m;
            Cuda.HtoD(_pfTok, ids, start, m);

            // embedding -> _pfX
            if (_emb.PlaneMode == 4) K.EmbedPlane(_pfTok, _emb.PQ, _emb.PSC, _pfX, m, c.Hidden, _emb.Rows, vocabOff);
            else if (_emb.PlaneMode == 5) K.EmbedPlane2P(_pfTok, _emb.PQ, _emb.PSC, _pfX, m, c.Hidden, _emb.Rows, vocabOff);
            else K.Embed(_pfTok, _emb.Dev, _emb.RowBytes, _pfX, m, c.Hidden, _emb.Rows, vocabOff);

            if (_tp != null)
            {
                K.Tp2F32ToF16(_pfX, _pfPartial16, (long)m * c.Hidden);
                IntPtr peerPf = Tp2ExchangeF16(m, c.Hidden, out int slot);
                K.Tp2PfEmbedAdd(_pfX, peerPf, (long)m * c.Hidden);
                Tp2MarkReadDone(slot);
            }

            bool useInt8 = Environment.GetEnvironmentVariable("T4_PREFILL_FP16") != "1"
                        && c.HeadKDim == 128 && c.HeadVDim == 128;

            if (useInt8)
            {
                K.RmsNormI8(_pfX, _lt[0].Norm.Dev, _pfN1, _pfN1x16, _pfN1x8, _pfN1Scale, m, c.Hidden, c.Eps);

                for (int l = 0; l < c.Layers; l++)
                {
                    var t = _lt[l];
                    if (!_isAttn[l])
                    {
                        K.GemmBatchedI8(t.Qkv, _pfN1x8, _pfQkv, m);
                        K.GemmBatchedI8(t.Gate, _pfN1x8, _pfZ, m);

                        K.ConvStepI32(_pfQkv, _pfN1Scale, t.Qkv.WScale, _convWT[l], _convRing[l], _pfConvOut, m, _convWrite[l], qkvDim);
                        _convWrite[l] = (_convWrite[l] + m) % (c.ConvKernel - 1);

                        K.GdnChunked(_pfConvOut, _pfQkN, _pfAb, _pfDecay, _pfBeta,
                                     _pfGdnGamma, _pfGdnM, _pfGdnU, _pfGdnW,
                                     _gdnAbW16[l], _pfN1x16, IntPtr.Zero, t.SsmA.Dev, t.DtBias.Dev, t.SsmNorm.Dev,
                                     _gdnState[l], _pfGatedx16,
                                     m, c.Hidden, qkDim, zDim, zDim, c.NumVHeads, c.NumKHeads, c.Eps,
                                     _pfZ, _pfN1Scale, t.Gate.WScale);
                        K.F16ToI8Row(_pfGatedx16, _pfGatedx8, _pfGatedScale, m, zDim);

                        K.GemmBatchedI8(t.SsmOut, _pfGatedx8, _pfProj, m);
                        if (_tp != null)
                        {
                            K.DeqI32ToF16(_pfProj, _pfGatedScale, t.SsmOut.WScale, _pfPartial16, m, c.Hidden);
                            IntPtr peerPf = Tp2ExchangeF16(m, c.Hidden, out int slot);
                            K.Tp2AddF16RmsNormI8(_pfX, _pfPartial16, peerPf, t.PostNorm.Dev,
                                                  IntPtr.Zero, IntPtr.Zero, _pfN2x8, _pfN2Scale, m, c.Hidden, c.Eps);
                            Tp2MarkReadDone(slot);
                        }
                        else
                        {
                            K.AddRmsNormI32I8(_pfX, _pfProj, _pfGatedScale, t.SsmOut.WScale, t.PostNorm.Dev,
                                              IntPtr.Zero, IntPtr.Zero, _pfN2x8, _pfN2Scale, m, c.Hidden, c.Eps);
                        }
                    }
                    else
                    {
                        K.GemmBatchedI8(t.Q, _pfN1x8, _pfQf, m);
                        K.GemmBatchedI8(t.K, _pfN1x8, _pfK, m);
                        K.GemmBatchedI8(t.V, _pfN1x8, _pfV, m);

                        int ropeHalf = c.RopeDim / 2;
                        K.QkNormRopeStridedI32(_pfQf, _pfN1Scale, t.Q.WScale, _pfQf, t.QNorm.Dev, _freqs, pos, m, c.Heads, c.HeadDim, c.HeadDim * 2, ropeHalf, c.Eps);
                        K.QkNormRopeStridedI32(_pfK, _pfN1Scale, t.K.WScale, _pfK, t.KNorm.Dev, _freqs, pos, m, c.KvHeads, c.HeadDim, c.HeadDim, ropeHalf, c.Eps);

                        K.KvAppendPagedI32(_pfK, _pfV, _pfN1Scale, t.V.WScale, _kvDevPagesK[l], _kvDevPagesV[l], pos, m, c.KvHeads, c.HeadDim);

                        float scale = 1.0f / (float)Math.Sqrt(c.HeadDim);
                        K.FlashAttnPrefill(_pfQf, _kvDevPagesK[l], _kvDevPagesV[l], _pfAttnOutx16, pos, m, c.Heads, c.KvHeads, scale);
                        K.F16ToI8Row(_pfAttnOutx16, _pfAttnOutx8, _pfAttnOutScale, m, c.Heads * c.HeadDim);

                        K.GemmBatchedI8(t.Out, _pfAttnOutx8, _pfProj, m);
                        if (_tp != null)
                        {
                            K.DeqI32ToF16(_pfProj, _pfAttnOutScale, t.Out.WScale, _pfPartial16, m, c.Hidden);
                            IntPtr peerPf = Tp2ExchangeF16(m, c.Hidden, out int slot);
                            K.Tp2AddF16RmsNormI8(_pfX, _pfPartial16, peerPf, t.PostNorm.Dev,
                                                  IntPtr.Zero, IntPtr.Zero, _pfN2x8, _pfN2Scale, m, c.Hidden, c.Eps);
                            Tp2MarkReadDone(slot);
                        }
                        else
                        {
                            K.AddRmsNormI32I8(_pfX, _pfProj, _pfAttnOutScale, t.Out.WScale, t.PostNorm.Dev,
                                              IntPtr.Zero, IntPtr.Zero, _pfN2x8, _pfN2Scale, m, c.Hidden, c.Eps);
                        }
                    }

                    K.GemmBatchedI8(t.FfnGate, _pfN2x8, _pfG, m);
                    K.GemmBatchedI8(t.FfnUp, _pfN2x8, _pfU, m);
                    K.SiluMulI32I8(_pfG, _pfU, _pfN2Scale, t.FfnGate.WScale, t.FfnUp.WScale, _pfUx8, _pfUScale, m, c.Ffn);
                    K.GemmBatchedI8(t.FfnDown, _pfUx8, _pfProj, m);

                    IntPtr nextNorm = (l + 1 < c.Layers) ? _lt[l + 1].Norm.Dev : _outNorm.Dev;
                    if (_tp != null)
                    {
                        K.DeqI32ToF16(_pfProj, _pfUScale, t.FfnDown.WScale, _pfPartial16, m, c.Hidden);
                        IntPtr peerPf = Tp2ExchangeF16(m, c.Hidden, out int slot);
                        if (l + 1 < c.Layers)
                            K.Tp2AddF16RmsNormI8(_pfX, _pfPartial16, peerPf, nextNorm, _pfN1, _pfN1x16, _pfN1x8, _pfN1Scale, m, c.Hidden, c.Eps);
                        else
                            K.Tp2AddF16RmsNormI8(_pfX, _pfPartial16, peerPf, nextNorm, _pfN1, IntPtr.Zero, IntPtr.Zero, IntPtr.Zero, m, c.Hidden, c.Eps);
                        Tp2MarkReadDone(slot);
                    }
                    else
                    {
                        if (l + 1 < c.Layers)
                            K.AddRmsNormI32I8(_pfX, _pfProj, _pfUScale, t.FfnDown.WScale, nextNorm, _pfN1, _pfN1x16, _pfN1x8, _pfN1Scale, m, c.Hidden, c.Eps);
                        else
                            K.AddRmsNormI32I8(_pfX, _pfProj, _pfUScale, t.FfnDown.WScale, nextNorm, _pfN1, IntPtr.Zero, IntPtr.Zero, IntPtr.Zero, m, c.Hidden, c.Eps);
                    }
                }
                pos += m;
                if (totalChunks > 1)
                {
                    Cuda.Sync();
                    onProgress?.Invoke(start + m, ids.Length);
                }
                continue;
            }

            // layer-0 input norm (+ fused f16 copy for this chunk's GEMMs)
            K.RmsNorm(_pfX, _lt[0].Norm.Dev, _pfN1, _pfN1x16, m, c.Hidden, c.Eps);

            for (int l = 0; l < c.Layers; l++)
            {
                var t = _lt[l];
                if (!_isAttn[l])
                {
                    // ---- GDN layer ----
                    K.GemmBatched(t.Qkv, _pfN1x16, _pfQkv, m);
                    K.GemmBatched(t.Gate, _pfN1x16, _pfZ, m);

                    K.ConvStep(_pfQkv, _convWT[l], _convRing[l], _pfConvOut, m, _convWrite[l], qkvDim);
                    _convWrite[l] = (_convWrite[l] + m) % (c.ConvKernel - 1);

                    if (c.HeadKDim == 128 && c.HeadVDim == 128)
                    {
                        K.GdnChunked(_pfConvOut, _pfQkN, _pfAb, _pfDecay, _pfBeta,
                                     _pfGdnGamma, _pfGdnM, _pfGdnU, _pfGdnW,
                                     _gdnAbW16[l], _pfN1x16, _pfZ, t.SsmA.Dev, t.DtBias.Dev, t.SsmNorm.Dev,
                                     _gdnState[l], _pfGatedx16,
                                     m, c.Hidden, qkDim, zDim, zDim, c.NumVHeads, c.NumKHeads, c.Eps);
                    }
                    else
                    {
                        K.GdnStepPrep(_pfConvOut, _pfQkN, _pfDecay, _pfBeta, _pfZ,
                                  t.SsmA.Dev, t.DtBias.Dev, t.SsmNorm.Dev,
                                  t.Alpha.Dev, t.Beta.Dev, t.Alpha.RowBytes, _pfWdeqA, _pfWdeqB,
                                  _pfN1, c.Hidden,
                                  _gdnState[l], _pfGated, _pfGatedx16, m, qkDim, zDim, zDim,
                                  c.NumVHeads, c.NumKHeads, c.HeadKDim, c.HeadVDim, c.Eps);
                    }

                    K.GemmBatched(t.SsmOut, _pfGatedx16, _pfProj, m);
                }
                else
                {
                    // ---- full attention layer (FlashAttention-2 + Paged KV, fused deint/gate) ----
                    K.GemmBatched(t.Q, _pfN1x16, _pfQf, m);
                    K.GemmBatched(t.K, _pfN1x16, _pfK, m);
                    K.GemmBatched(t.V, _pfN1x16, _pfV, m);

                    int ropeHalf = c.RopeDim / 2;
                    K.QkNormRopeStrided(_pfQf, t.QNorm.Dev, _freqs, IntPtr.Zero, pos, m, c.Heads, c.HeadDim, c.HeadDim * 2, ropeHalf, c.Eps);
                    K.QkNormRopeStrided(_pfK, t.KNorm.Dev, _freqs, IntPtr.Zero, pos, m, c.KvHeads, c.HeadDim, c.HeadDim, ropeHalf, c.Eps);

                    K.KvAppendPaged(_pfK, _pfV, _kvDevPagesK[l], _kvDevPagesV[l], IntPtr.Zero, pos, m, c.KvHeads, c.HeadDim);

                    float scale = 1.0f / (float)Math.Sqrt(c.HeadDim);
                    K.FlashAttnPrefill(_pfQf, _kvDevPagesK[l], _kvDevPagesV[l], _pfAttnOutx16, pos, m, c.Heads, c.KvHeads, scale);
                    K.GemmBatched(t.Out, _pfAttnOutx16, _pfProj, m);
                }

                // residual add + post-norm, fused
                if (_tp != null)
                {
                    K.Tp2F32ToF16(_pfProj, _pfPartial16, (long)m * c.Hidden);
                    IntPtr peerPf = Tp2ExchangeF16(m, c.Hidden, out int slot);
                    K.Tp2AddF16RmsNormI8(_pfX, _pfPartial16, peerPf, t.PostNorm.Dev, IntPtr.Zero, _pfN2x16, IntPtr.Zero, IntPtr.Zero, m, c.Hidden, c.Eps);
                    Tp2MarkReadDone(slot);
                }
                else
                {
                    K.AddRmsNorm(_pfX, _pfProj, t.PostNorm.Dev, IntPtr.Zero, _pfN2x16, m, c.Hidden, c.Eps);
                }

                // FFN: g = gate(n2), u = up(n2), u = silu(g)*u, proj = down(u)
                K.GemmBatched(t.FfnGate, _pfN2x16, _pfG, m);
                K.GemmBatched(t.FfnUp, _pfN2x16, _pfU, m);
                K.SiluMul(_pfG, _pfU, IntPtr.Zero, _pfUx16, (long)m * c.Ffn);
                K.GemmBatched(t.FfnDown, _pfUx16, _pfProj, m);

                // residual add + next layer's input norm
                IntPtr nextNorm = (l + 1 < c.Layers) ? _lt[l + 1].Norm.Dev : _outNorm.Dev;
                if (_tp != null)
                {
                    K.Tp2F32ToF16(_pfProj, _pfPartial16, (long)m * c.Hidden);
                    IntPtr peerPf = Tp2ExchangeF16(m, c.Hidden, out int slot);
                    if (l + 1 < c.Layers)
                        K.Tp2AddF16RmsNormI8(_pfX, _pfPartial16, peerPf, nextNorm, _pfN1, _pfN1x16, IntPtr.Zero, IntPtr.Zero, m, c.Hidden, c.Eps);
                    else
                        K.Tp2AddF16RmsNormI8(_pfX, _pfPartial16, peerPf, nextNorm, _pfN1, IntPtr.Zero, IntPtr.Zero, IntPtr.Zero, m, c.Hidden, c.Eps);
                    Tp2MarkReadDone(slot);
                }
                else
                {
                    if (l + 1 < c.Layers)
                        K.AddRmsNorm(_pfX, _pfProj, nextNorm, _pfN1, _pfN1x16, m, c.Hidden, c.Eps);
                    else
                        K.AddRmsNorm(_pfX, _pfProj, nextNorm, _pfN1, IntPtr.Zero, m, c.Hidden, c.Eps);
                }
            }

            pos += m;
            if (totalChunks > 1)
            {
                Cuda.Sync();
                onProgress?.Invoke(start + m, ids.Length);
            }
        }

        // tied LM head on the final hidden row
        IntPtr lastN1 = Cuda.Ptr(_pfN1, (long)(mLast - 1) * c.Hidden * 4);
        if (_emb.PlaneMode == 5)
        {
            K.QuantizeX(lastN1, _xqEo, _xqSeq, _xmeta, c.Hidden);
            K.GemvDp4a(_emb, _xqEo, _xqSeq, _xmeta, _logits);
        }
        else
        {
            K.GemvQ(_emb, lastN1, _logits);
        }
        Pos = pos;
    }

    /// <summary>After a sync, read the coarse phase timings of the last ForwardToken (ms).</summary>
    public (double layers, double head) ReadProfile()
    {
        if (_evA == IntPtr.Zero) return (0, 0);
        double layers = Cuda.ElapsedMs(_evA, _evB);
        double head = Cuda.ElapsedMs(_evB, _evC);
        return (layers, head);
    }

    /// <summary>Host-side issue time (ms) + call count of the strided-batched attention GEMMs
    /// accumulated over the last Prefill (reset at each Prefill start). GPU times of the QK and
    /// PV regions are computed from the pooled events here — call only after a stream sync.</summary>
    public (double ms, int calls, double qkMs, double pvMs) ReadHostAttnGemm()
    {
        double qk = 0, pv = 0;
        for (int i = 0; i + 3 < _hgPairs.Count; i += 4)
        {
            qk += Cuda.ElapsedMs(_hgPairs[i], _hgPairs[i + 1]);
            pv += Cuda.ElapsedMs(_hgPairs[i + 2], _hgPairs[i + 3]);
        }
        return (_hostAttnGemmMs, _hostAttnGemmCalls, qk, pv);
    }

    public void BindContext() => Cuda.BindContext();

    public void Sync() => Cuda.Sync();

    /// <summary>Greedy argmax over the current logits (device) -&gt; host token id.</summary>
    public int GreedyNext()
    {
        K.Argmax(_logits, Cfg.Vocab, _argmaxIdx, _argmaxVal);
        Cuda.Sync();
        Cuda.DtoH(_argmaxIdx, _argmaxHost);
        return _argmaxHost[0];
    }

    public (float val, int idx) GreedyLocal()
    {
        K.Argmax(_logits, Cfg.Vocab, _argmaxIdx, _argmaxVal);
        Cuda.Sync();
        Cuda.DtoH(_argmaxIdx, _argmaxHost);
        Cuda.DtoH(_argmaxVal, _argmaxValHost);
        return (_argmaxValHost[0], _argmaxHost[0]);
    }

    public float[] GetLogits()
    {
        Cuda.Sync();
        var buf = new float[Cfg.Vocab];
        Cuda.DtoH(_logits, buf);
        return buf;
    }

    public void GetLogits(float[] dst)
    {
        Cuda.Sync();
        Cuda.DtoH(_logits, dst, Cfg.Vocab);
    }

    public void GetLogits(float[] dst, int dstOffset)
    {
        Cuda.Sync();
        Cuda.DtoH(_logits, dst, dstOffset, Cfg.Vocab);
    }

    public object CaptureSnapshotObj(int[] tokens, bool includeLogits = true) => CaptureSnapshot(tokens, includeLogits);

    public void RestoreSnapshotObj(object snapshot) => RestoreSnapshot((RecurrentSnapshot)snapshot);

    public void SetLogits(float[] src)
    {
        Cuda.HtoD(_logits, src, Cfg.Vocab);
    }

    public sealed class RecurrentSnapshot
    {
        public int Pos;
        public int[] ConvWrite;
        public byte[] GdnData;
        public byte[] ConvData;
        public float[] Logits;
        public int[] Tokens;
    }

    public RecurrentSnapshot CaptureSnapshot(int[] tokens, bool includeLogits = true)
    {
        Cuda.Sync();
        var c = Cfg;
        int qkvDim = c.HeadKDim * c.NumKHeads * 2 + c.HeadVDim * c.NumVHeads;
        int gdnLayerBytes = c.NumVHeads * c.HeadKDim * c.HeadVDim * 4;
        int convLayerBytes = 3 * qkvDim * 4;
        int gdnCount = 0;
        for (int l = 0; l < c.Layers; l++) if (!_isAttn[l]) gdnCount++;

        var gdnData = new byte[(long)gdnCount * gdnLayerBytes];
        var convData = new byte[(long)gdnCount * convLayerBytes];
        int gOff = 0, cOff = 0;
        for (int l = 0; l < c.Layers; l++)
        {
            if (_isAttn[l]) continue;
            Cuda.DtoH(_gdnState[l], gdnData, gOff, gdnLayerBytes);
            Cuda.DtoH(_convRing[l], convData, cOff, convLayerBytes);
            gOff += gdnLayerBytes;
            cOff += convLayerBytes;
        }
        float[] logits = null;
        if (includeLogits)
        {
            logits = new float[c.Vocab];
            Cuda.DtoH(_logits, logits, c.Vocab);
        }
        return new RecurrentSnapshot
        {
            Pos = Pos,
            ConvWrite = (int[])_convWrite.Clone(),
            GdnData = gdnData,
            ConvData = convData,
            Logits = logits,
            Tokens = (int[])tokens.Clone(),
        };
    }

    public void RestoreSnapshot(RecurrentSnapshot snap)
    {
        var c = Cfg;
        int qkvDim = c.HeadKDim * c.NumKHeads * 2 + c.HeadVDim * c.NumVHeads;
        int gdnLayerBytes = c.NumVHeads * c.HeadKDim * c.HeadVDim * 4;
        int convLayerBytes = 3 * qkvDim * 4;
        int gOff = 0, cOff = 0;
        for (int l = 0; l < c.Layers; l++)
        {
            if (_isAttn[l]) continue;
            Cuda.HtoD(_gdnState[l], snap.GdnData, gOff, gdnLayerBytes);
            Cuda.HtoD(_convRing[l], snap.ConvData, cOff, convLayerBytes);
            gOff += gdnLayerBytes;
            cOff += convLayerBytes;
        }
        Array.Copy(snap.ConvWrite, _convWrite, c.Layers);
        Pos = snap.Pos;
        if (snap.Logits != null)
            Cuda.HtoD(_logits, snap.Logits, c.Vocab);
        Cuda.Sync();
    }

    /// <summary>Top-N logits (value, id) descending — debug aid.</summary>
    public (float val, int id)[] TopK(int n)
    {
        var all = GetLogits();
        var idx = Enumerable.Range(0, all.Length).OrderByDescending(i => all[i]).Take(n).ToArray();
        return idx.Select(i => (all[i], i)).ToArray();
    }

    public void Dispose()
    {
        Cuda.DestroyGraphExec(_decodeGraph);
        _decodeGraph = IntPtr.Zero;
        if (_evA != IntPtr.Zero) Cuda.DestroyEvent(_evA);
        if (_evB != IntPtr.Zero) Cuda.DestroyEvent(_evB);
        if (_evC != IntPtr.Zero) Cuda.DestroyEvent(_evC);
        foreach (var ev in _hgPairs) Cuda.DestroyEvent(ev);
        _hgPairs.Clear();
    }
}