#nullable enable
using System.Runtime.InteropServices;
using T4Engine.GGUF;
using T4Engine.Native;

namespace T4Engine.Inference;

/// <summary>
/// Inference engine for Qwen4-35B-A3B (qwen4exp):
///   - Hyper-Connections (hc=4, low_rank=256)
///   - Host-RAM n-gram PLE on blk.1 (dilated causal depthwise conv kern=4, dil=3)
///   - GDN with sigmoid(z) gate (chunked Tensor-Core WY prefill + __dp4a/SIMT decode)
///   - QSA sparse attention with Lightning Indexer (kpool=4, top_k=2048 -> 512 pools)
///   - 256-expert MoE (top-8 softmax) + sigmoid-gated shared expert
///   - Built-in NextN MTP (blk.40) speculative drafting & 4-token verification
/// Supports both single-GPU and TP=2 (<see cref="Tp2Peer"/>).
/// </summary>
public sealed class Qwen4Engine : IInferenceEngine, IMtpEngine
{
    public Cuda Cuda { get; }
    public GpuKernels K { get; }
    public WeightStore WS { get; }
    public EngineConfig Cfg { get; }
    public int MaxSeq { get; }
    public int Pos { get; private set; }
    public bool Prof { get; set; }

    public bool HasMtp => _hasMtp;
    public bool MtpEnabled { get; set; }
    public int LastDraftCount { get; private set; }
    public int LastAcceptedCount { get; private set; }

    readonly Tp2Peer? _tp;
    readonly HostPleTable? _pleTable;
    readonly IntPtr _dArEpoch;
    readonly List<int> _tokHistory = new();
    readonly int _trunkLayers;
    readonly bool _hasMtp;

    // ---- per-layer tensor views ----
    sealed class LayerT
    {
        public TensorView HcAttnNorm = null!, HcAttnDownInject = null!, HcAttnUp = null!;
        public TensorView HcFfnNorm = null!, HcFfnDownInject = null!, HcFfnUp = null!;
        public bool IsRecr;
        // PLE (blk.1)
        public bool HasPle;
        public TensorView? PleKey, PleVal, PleNormKey, PleNormQuery, PleNormConv, PleConv1d;
        // GDN
        public TensorView? Qkvz, Conv1d, Ba, SsmA, DtBias, SsmNorm, SsmOut;
        // QSA
        public TensorView? Q, K, V, QNorm, KNorm, AttnOut;
        public TensorView? IdxQProj, IdxKProj, IdxQNorm, IdxKNorm;
        // MoE
        public TensorView MoeRouter = null!, MoeGate = null!, MoeUp = null!, MoeDown = null!;
        public TensorView ShGateInp = null!, ShGate = null!, ShUp = null!, ShDown = null!;
    }

    sealed class MtpT
    {
        public TensorView EhProj = null!, Enorm = null!, Hnorm = null!;
        public TensorView HcHeadNorm = null!, HcHeadDown = null!, HcHeadUp = null!;
    }

    readonly LayerT[] _lt;
    readonly MtpT? _mtp;
    readonly TensorView _emb, _outWeight, _outHcNorm, _outHcDown, _outHcUp;

    // ---- recurrent / paged KV / indexer state ----
    public const int KvPageSize = 256;
    public const int IdxRawPageSize = 256;
    public const int IdxPoolPageSize = 64; // 64 pools = 256 tokens

    readonly IntPtr[] _gdnState;
    readonly IntPtr[] _gdnAbW16;
    readonly IntPtr[] _convRing;
    readonly IntPtr[] _convWT;
    readonly int[] _convWrite;

    readonly IntPtr _pleRing;
    int _pleWrite;

    // MTP verify snapshots (3 slots for m<=4 tokens t=0,1,2)
    readonly IntPtr _snapPleRing;
    readonly IntPtr[] _snapConvRing;
    readonly IntPtr[] _snapGdnState;
    readonly IntPtr _rbDstPtrs, _rbSrcBasePtrs, _rbSizesBytes;
    readonly int _rbCount;

    // Paged KV + Indexer raw/pool caches for all QSA layers (trunk + MTP)
    readonly int _kvMaxPages;
    readonly int _idxPoolMaxPages;
    int _kvAllocatedPages;
    int _idxPoolAllocatedPages;
    readonly ulong[][] _kvHostPagesK, _kvHostPagesV;
    readonly IntPtr[] _kvDevPagesK, _kvDevPagesV;
    readonly ulong[][] _idxRawHostPages, _idxPoolHostPages;
    readonly IntPtr[] _idxRawDevPages, _idxPoolDevPages;

    // ---- decode / verify scratch (sized for m <= 6) ----
    public const int MaxSmallM = 6;
    readonly IntPtr _tokIds, _dPos, _embBuf, _resHc, _xn, _loInject, _lo, _inject, _hcGate, _mixed, _proj;
    readonly IntPtr _decIdxScores;
    readonly IntPtr[,] _fwdGraphs = new IntPtr[6, 2]; // [m-1, saveSnaps ? 1 : 0]
    IntPtr _mtpDraftGraph0, _mtpDraftGraphN;
    readonly IntPtr[] _mtpFusedDraftGraphs = new IntPtr[5]; // [m-2] for fused catchup+draft0 (m=2..6)
    readonly IntPtr[] _mtpCatchupGraphs = new IntPtr[5]; // [m-1] for m=1..5
    readonly IntPtr _xqSeq, _xmeta, _hcLoXq, _hcLoXm;
    readonly IntPtr _pleEmb, _pleKey, _pleVal, _pleGated, _pleNormConv;
    readonly IntPtr _qkvz, _qkv, _z, _convOut, _ba, _gated;
    readonly IntPtr _qf, _q, _qGate, _k, _v, _attnOut, _fdPartial;
    readonly IntPtr _idxQ, _idxKRaw, _idxTopPools;
    readonly IntPtr _moeLogits, _moeTopIdx, _moeTopW, _moeHidden, _shGate, _shUp, _shOut, _shGateLogit;
    readonly IntPtr _moeUniqExp, _moeUniqCnt, _moeUniqSlots, _moeNumUniq, _moeTicket;
    readonly IntPtr _logits, _argmaxPairs;
    readonly IntPtr _draftOutPQ, _draftOutPSC;
    readonly IntPtr _dPendingH, _mtpH, _mtpEh, _mtpLogits, _mtpOutH;

    IntPtr _idxScores;
    long _idxScoresCapFloats;

    readonly int[] _argmaxPairsHost = new int[MaxSmallM * 3];
    readonly float[] _pleHostSmall;
    readonly int[] _pleIdxSmall;
    readonly IntPtr _pinnedSmallHost;
    readonly List<IntPtr> _ownedAllocs = new();

    // ---- MTP runtime state ----
    int _mtpPos;
    bool _hasPendingH;
    int _lastLogitRow;
    readonly int[] _mtpDeferredIds = new int[6];
    int _mtpDeferredCount;

    // ---- GEMM dequant scratch ----
    readonly IntPtr _gemmScratch, _gemmScratch2;

    // ---- batched prefill scratch ----
    int _pfCap;
    readonly List<IntPtr> _pfBufs = new();
    IntPtr _pfTok, _pfEmb, _pfResHc, _pfXn, _pfLoInject, _pfLo, _pfInject, _pfHcGate, _pfMixed, _pfProj;
    IntPtr _pfX16, _pfPartial16, _pfPeerBuf;
    IntPtr _pfXqSeq, _pfXmeta;
    IntPtr _pfPleEmb, _pfPleKey, _pfPleVal, _pfPleGated, _pfPleNormConv;
    IntPtr _pfQkvz, _pfQkv, _pfZ, _pfConvOut, _pfGated, _pfGated16;
    IntPtr _pfQkN, _pfAb, _pfDecay, _pfBeta, _pfGdnGamma, _pfGdnM, _pfGdnU, _pfGdnW;
    IntPtr _pfQf, _pfQ, _pfQGate, _pfK, _pfV, _pfAttnOut;
    IntPtr _pfIdxQ, _pfIdxKRaw, _pfIdxTopPools;
    IntPtr _pfMoeLogits, _pfMoeTopIdx, _pfMoeTopW, _pfMoeExpOffsets, _pfMoeSortedTok, _pfMoeSortedSlot, _pfMoeSlotToP, _pfMoeSortedW, _pfMoeHidden, _pfMoeTmp16;
    IntPtr _pfShGate, _pfShUp, _pfShOut, _pfShGateLogit;
    IntPtr _pfMtpH, _pfMtpEh;

    bool _q4Prof => Prof || Environment.GetEnvironmentVariable("T4_Q4_PROF")?.Trim() == "1";
    IntPtr _pEv0, _pEv1;
    internal static readonly bool HostProf = Environment.GetEnvironmentVariable("T4_HOST_PROF")?.Trim() == "1";
    IntPtr _hpEv0, _hpEv1;
    internal float LastForwardGpuMs()
    {
        if (_hpEv1 == IntPtr.Zero) return 0;
        Cuda.SyncEvent(_hpEv1);
        return Cuda.ElapsedMs(_hpEv0, _hpEv1);
    }
    void Q4ProfMark(ref double acc, Action body)
    {
        if (!_q4Prof || (_tp != null && _tp.Rank != 0)) { body(); return; }
        if (_pEv0 == IntPtr.Zero) { _pEv0 = Cuda.CreateEvent(); _pEv1 = Cuda.CreateEvent(); }
        Cuda.RecordEvent(_pEv0);
        body();
        Cuda.RecordEvent(_pEv1);
        Cuda.SyncEvent(_pEv1);
        acc += Cuda.ElapsedMs(_pEv0, _pEv1);
    }

    public Qwen4Engine(Cuda cuda, GpuKernels kernels, WeightStore ws, EngineConfig cfg, int maxSeq,
        HostPleTable? pleTable, Tp2Peer? tp = null)
    {
        Cuda = cuda;
        K = kernels;
        WS = ws;
        Cfg = cfg;
        MaxSeq = maxSeq;
        _pleTable = pleTable;
        _tp = tp;

        cuda.BindContext();
        K.EnsureQwen4();

        _trunkLayers = cfg.TrunkLayers;
        _hasMtp = cfg.NextnLayers > 0 && ws.TryGet($"blk.{_trunkLayers}.nextn.eh_proj.weight", out _);
        MtpEnabled = _hasMtp && Environment.GetEnvironmentVariable("T4_MTP") != "0";

        _emb = ws.Get("token_embd.weight");
        _outWeight = ws.Get("output.weight");
        _outHcNorm = ws.Get("output_hc_norm.weight");
        _outHcDown = ws.Get("output_hc_down.weight");
        _outHcUp = ws.Get("output_hc_up.weight");
        cfg.Vocab = _emb.Rows;

        int totalLayers = _hasMtp ? _trunkLayers + 1 : _trunkLayers;
        _lt = new LayerT[totalLayers];

        int qkDim = cfg.NumKHeads * cfg.HeadKDim;
        int vDim = cfg.NumVHeads * cfg.HeadVDim;
        int qkvDim = 2 * qkDim + vDim;
        int hc = cfg.HcCount;
        int hcDim = hc * cfg.Hidden;
        int hcLr = cfg.HcLowRank;

        _gdnState = new IntPtr[totalLayers];
        _gdnAbW16 = new IntPtr[totalLayers];
        _convRing = new IntPtr[totalLayers];
        _convWT = new IntPtr[totalLayers];
        _convWrite = new int[totalLayers];
        _snapConvRing = new IntPtr[totalLayers];
        _snapGdnState = new IntPtr[totalLayers];

        _kvMaxPages = (maxSeq + KvPageSize - 1) / KvPageSize;
        int maxPools = (maxSeq + Math.Max(1, cfg.IdxKpool) - 1) / Math.Max(1, cfg.IdxKpool);
        _idxPoolMaxPages = Math.Max(1, (maxPools + IdxPoolPageSize - 1) / IdxPoolPageSize);

        _kvHostPagesK = new ulong[totalLayers][];
        _kvHostPagesV = new ulong[totalLayers][];
        _kvDevPagesK = new IntPtr[totalLayers];
        _kvDevPagesV = new IntPtr[totalLayers];
        _idxRawHostPages = new ulong[totalLayers][];
        _idxPoolHostPages = new ulong[totalLayers][];
        _idxRawDevPages = new IntPtr[totalLayers];
        _idxPoolDevPages = new IntPtr[totalLayers];

        for (int l = 0; l < totalLayers; l++)
        {
            bool recr = l < cfg.IsRecurrentLayer.Length && cfg.IsRecurrentLayer[l];
            var t = new LayerT
            {
                IsRecr = recr,
                HcAttnNorm = ws.Get($"blk.{l}.hc_attn_norm.weight"),
                HcAttnDownInject = ws.Get($"blk.{l}.hc_attn_down_inject.weight"),
                HcAttnUp = ws.Get($"blk.{l}.hc_attn_up.weight"),
                HcFfnNorm = ws.Get($"blk.{l}.hc_ffn_norm.weight"),
                HcFfnDownInject = ws.Get($"blk.{l}.hc_ffn_down_inject.weight"),
                HcFfnUp = ws.Get($"blk.{l}.hc_ffn_up.weight"),
                MoeRouter = ws.Get($"blk.{l}.ffn_gate_inp.weight"),
                MoeGate = ws.Get($"blk.{l}.ffn_gate_exps.weight"),
                MoeUp = ws.Get($"blk.{l}.ffn_up_exps.weight"),
                MoeDown = ws.Get($"blk.{l}.ffn_down_exps.weight"),
                ShGateInp = ws.Get($"blk.{l}.ffn_gate_inp_shexp.weight"),
                ShGate = ws.Get($"blk.{l}.ffn_gate_shexp.weight"),
                ShUp = ws.Get($"blk.{l}.ffn_up_shexp.weight"),
                ShDown = ws.Get($"blk.{l}.ffn_down_shexp.weight"),
            };

            // Convert F32 MoE router -> F16 once at init (halves router DRAM traffic: 84 -> 42 MB/step, skips prefill dequant)
            if (t.MoeRouter.Type == GgmlType.F32 && t.MoeRouter.PlaneMode == 0 && Environment.GetEnvironmentVariable("T4_ROUTER_F16") != "0")
            {
                long nElems = (long)t.MoeRouter.Rows * t.MoeRouter.Cols;
                IntPtr f16Dev = Alloc(nElems * 2);
                K.F32ToF16(t.MoeRouter.Dev, f16Dev, nElems);
                t.MoeRouter = new TensorView
                {
                    Name = t.MoeRouter.Name,
                    Type = GgmlType.F16,
                    Shape = t.MoeRouter.Shape,
                    Elements = t.MoeRouter.Elements,
                    Bytes = nElems * 2,
                    ExpertCount = 1,
                    Rows = t.MoeRouter.Rows,
                    Cols = t.MoeRouter.Cols,
                    RowBytes = t.MoeRouter.Cols * 2L,
                    Dev = f16Dev,
                };
            }

            if (l == cfg.PleLayer)
            {
                t.HasPle = true;
                t.PleKey = ws.Get($"blk.{l}.ple_key.weight");
                t.PleVal = ws.Get($"blk.{l}.ple_value.weight");
                t.PleNormKey = ws.Get($"blk.{l}.ple_norm_key.weight");
                t.PleNormQuery = ws.Get($"blk.{l}.ple_norm_query.weight");
                t.PleNormConv = ws.Get($"blk.{l}.ple_norm_conv.weight");
                t.PleConv1d = ws.Get($"blk.{l}.ple_conv1d.weight");
            }

            if (recr)
            {
                t.Qkvz = ws.Get($"blk.{l}.attn_qkv_gate.weight");
                t.Conv1d = ws.Get($"blk.{l}.ssm_conv1d.weight");
                t.Ba = ws.Get($"blk.{l}.ssm_beta_alpha.weight");
                t.SsmA = ws.Get($"blk.{l}.ssm_a");
                t.DtBias = ws.Get($"blk.{l}.ssm_dt.bias");
                t.SsmNorm = ws.Get($"blk.{l}.ssm_norm.weight");
                t.SsmOut = ws.Get($"blk.{l}.ssm_out.weight");

                _gdnState[l] = Alloc((long)cfg.NumVHeads * cfg.HeadKDim * cfg.HeadVDim * 4);
                _convRing[l] = Alloc((long)(cfg.ConvKernel - 1) * qkvDim * 4);
                _convWT[l] = Alloc((long)cfg.ConvKernel * qkvDim * 4);
                K.ConvTranspose(t.Conv1d.Dev, _convWT[l], qkvDim, cfg.ConvKernel);

                _gdnAbW16[l] = Alloc((long)2 * cfg.NumVHeads * cfg.Hidden * 2);
                K.DeqQ80To(t.Ba, _gdnAbW16[l]);

                if (_hasMtp)
                {
                    _snapConvRing[l] = Alloc(5L * (cfg.ConvKernel - 1) * qkvDim * 4);
                    _snapGdnState[l] = Alloc(5L * cfg.NumVHeads * cfg.HeadKDim * cfg.HeadVDim * 4);
                }
            }
            else
            {
                t.Q = ws.Get($"blk.{l}.attn_q.weight");
                t.K = ws.Get($"blk.{l}.attn_k.weight");
                t.V = ws.Get($"blk.{l}.attn_v.weight");
                t.QNorm = ws.Get($"blk.{l}.attn_q_norm.weight");
                t.KNorm = ws.Get($"blk.{l}.attn_k_norm.weight");
                t.AttnOut = ws.Get($"blk.{l}.attn_output.weight");
                t.IdxQProj = ws.Get($"blk.{l}.indexer.q_proj.weight");
                t.IdxKProj = ws.Get($"blk.{l}.indexer.k_proj.weight");
                t.IdxQNorm = ws.Get($"blk.{l}.indexer.q_norm.weight");
                t.IdxKNorm = ws.Get($"blk.{l}.indexer.k_norm.weight");

                _kvHostPagesK[l] = new ulong[_kvMaxPages];
                _kvHostPagesV[l] = new ulong[_kvMaxPages];
                _kvDevPagesK[l] = Alloc((long)_kvMaxPages * 8);
                _kvDevPagesV[l] = Alloc((long)_kvMaxPages * 8);
                _idxRawHostPages[l] = new ulong[_kvMaxPages];
                _idxPoolHostPages[l] = new ulong[_idxPoolMaxPages];
                _idxRawDevPages[l] = Alloc((long)_kvMaxPages * 8);
                _idxPoolDevPages[l] = Alloc((long)_idxPoolMaxPages * 8);
            }
            _lt[l] = t;
            MaybeRepackHcUpI8(t.HcAttnUp);
            MaybeRepackHcUpI8(t.HcFfnUp);
        }

        MaybeRepackHcUpI8(_outHcUp);

        if (_hasMtp)
        {
            _mtp = new MtpT
            {
                EhProj = ws.Get($"blk.{_trunkLayers}.nextn.eh_proj.weight"),
                Enorm = ws.Get($"blk.{_trunkLayers}.nextn.enorm.weight"),
                Hnorm = ws.Get($"blk.{_trunkLayers}.nextn.hnorm.weight"),
                HcHeadNorm = ws.Get($"blk.{_trunkLayers}.nextn.hc_head_norm.weight"),
                HcHeadDown = ws.Get($"blk.{_trunkLayers}.nextn.hc_head_down.weight"),
                HcHeadUp = ws.Get($"blk.{_trunkLayers}.nextn.hc_head_up.weight"),
            };
            MaybeRepackHcUpI8(_mtp.HcHeadUp);
        }

        int pleHist = cfg.PleLayer >= 0 ? (cfg.PleConvKernel - 1) * cfg.PleNgram : 0;
        if (pleHist > 0)
        {
            _pleRing = Alloc((long)pleHist * hcDim * 4);
            if (_hasMtp)
                _snapPleRing = Alloc(5L * pleHist * hcDim * 4);
        }

        if (_hasMtp)
        {
            var rbDst = new List<ulong>();
            var rbSrc = new List<ulong>();
            var rbSz = new List<int>();
            if (_pleRing != IntPtr.Zero)
            {
                rbDst.Add((ulong)_pleRing.ToInt64());
                rbSrc.Add((ulong)_snapPleRing.ToInt64());
                rbSz.Add(checked(pleHist * hcDim * 4));
            }
            int convBytes = checked((cfg.ConvKernel - 1) * qkvDim * 4);
            int gdnBytes = checked(cfg.NumVHeads * cfg.HeadKDim * cfg.HeadVDim * 4);
            for (int l = 0; l < _trunkLayers; l++)
            {
                if (!_lt[l].IsRecr) continue;
                rbDst.Add((ulong)_convRing[l].ToInt64());
                rbSrc.Add((ulong)_snapConvRing[l].ToInt64());
                rbSz.Add(convBytes);
                rbDst.Add((ulong)_gdnState[l].ToInt64());
                rbSrc.Add((ulong)_snapGdnState[l].ToInt64());
                rbSz.Add(gdnBytes);
            }
            _rbCount = rbDst.Count;
            if (_rbCount > 0)
            {
                _rbDstPtrs = Alloc((long)_rbCount * 8);
                _rbSrcBasePtrs = Alloc((long)_rbCount * 8);
                _rbSizesBytes = Alloc((long)_rbCount * 4);
                Cuda.HtoD(_rbDstPtrs, rbDst.ToArray());
                Cuda.HtoD(_rbSrcBasePtrs, rbSrc.ToArray());
                Cuda.HtoD(_rbSizesBytes, rbSz.ToArray());
            }
        }

        if (_tp != null)
        {
            _dArEpoch = Alloc(4);
            Cuda.Memset(_dArEpoch, 0, 4);
        }

        // ---- decode / verify scratch (m <= 6) ----
        const int maxM = MaxSmallM;
        int H = cfg.Hidden;
        _tokIds = Alloc(maxM * 4);
        _dPos = Alloc(4);
        _embBuf = Alloc((long)maxM * H * 4);
        _resHc = Alloc((long)maxM * hcDim * 4);
        _xn = Alloc((long)maxM * hcDim * 4);
        _loInject = Alloc((long)maxM * (hcLr + hc) * 4);
        _lo = Alloc((long)maxM * hcLr * 4);
        _inject = Alloc((long)maxM * hc * 4);
        _hcGate = Alloc((long)maxM * hcDim * 4);
        _mixed = Alloc((long)maxM * H * 4);
        _proj = Alloc((long)maxM * H * 4);

        // Enough for max(m=6, cols=8192) and max(slots=48, cols=512)
        _xqSeq = Alloc(48L * (8192 / 32) * 4 * 8);
        _xmeta = Alloc(48L * (8192 / 32) * 8);
        _hcLoXq = Alloc((long)maxM * Math.Max(1, hcLr / 32) * 4 * 8);
        _hcLoXm = Alloc((long)maxM * Math.Max(1, hcLr / 32) * 8);

        int pleDim = Math.Max(1, cfg.PleHeads * cfg.PleHeadDim);
        _pleEmb = Alloc((long)maxM * pleDim * 4);
        _pleKey = Alloc((long)maxM * hcDim * 4);
        _pleVal = Alloc((long)maxM * H * 4);
        _pleGated = Alloc((long)maxM * hcDim * 4);
        _pleNormConv = Alloc((long)maxM * hcDim * 4);

        _qkvz = Alloc((long)maxM * (qkvDim + vDim) * 4);
        _qkv = Alloc((long)maxM * qkvDim * 4);
        _z = Alloc((long)maxM * vDim * 4);
        _convOut = Alloc((long)maxM * qkvDim * 4);
        _ba = Alloc((long)maxM * 2 * cfg.NumVHeads * 4);
        _gated = Alloc((long)maxM * vDim * 4);

        int qDim = cfg.Heads * cfg.HeadDim;
        int kvDim = cfg.KvHeads * cfg.HeadDim;
        _qf = Alloc((long)maxM * 2 * qDim * 4);
        _q = Alloc((long)maxM * qDim * 4);
        _qGate = Alloc((long)maxM * qDim * 4);
        _k = Alloc((long)maxM * kvDim * 4);
        _v = Alloc((long)maxM * kvDim * 4);
        _attnOut = Alloc((long)maxM * qDim * 4);
        _fdPartial = Alloc((long)maxM * cfg.Heads * 40 * 260 * 4);

        _idxQ = Alloc((long)maxM * cfg.IdxHeads * cfg.IdxHeadDim * 4);
        _idxKRaw = Alloc((long)maxM * cfg.IdxHeadDim * 4);
        int topKPools = cfg.IdxTopK / Math.Max(1, cfg.IdxKpool);
        _idxTopPools = Alloc((long)maxM * Math.Max(1, topKPools) * 4);
        _decIdxScores = Alloc((long)maxM * Math.Max(1, maxPools) * 4);

        _moeLogits = Alloc((long)maxM * cfg.ExpertCount * 4);
        _moeTopIdx = Alloc((long)maxM * cfg.ExpertUsed * 4);
        _moeTopW = Alloc((long)maxM * cfg.ExpertUsed * 4);
        _moeHidden = Alloc((long)maxM * cfg.ExpertUsed * cfg.ExpertFfn * 4);
        _moeUniqExp = Alloc(48 * 4);
        _moeUniqCnt = Alloc(48 * 4);
        _moeUniqSlots = Alloc(48 * 6 * 4);
        _moeNumUniq = Alloc(4);
        _moeTicket = Alloc(4);
        Cuda.Memset(_moeTicket, 0, 4);
        _shGate = Alloc((long)maxM * cfg.SharedFfn * 4);
        _shUp = Alloc((long)maxM * cfg.SharedFfn * 4);
        _shOut = Alloc((long)maxM * H * 4);
        _shGateLogit = Alloc(maxM * 4);

        _logits = Alloc((long)maxM * cfg.Vocab * 4);
        _argmaxPairs = Alloc(maxM * 12L);

        // Optional Q4_0 2-plane copy of output.weight for MTP Draft only (143 MB/GPU; Verify still uses Q6_K -> 100% lossless!)
        if (_hasMtp && _outWeight.Type == GgmlType.Q6_K && _outWeight.PlaneMode == 5
            && Environment.GetEnvironmentVariable("T4_MTP_DRAFT_Q4") != "0")
        {
            long nBlocks = (long)_outWeight.Rows * (_outWeight.Cols >> 5);
            _draftOutPQ = Alloc(nBlocks * 16);
            _draftOutPSC = Alloc(nBlocks * 2);
            K.Q4Q6K2PToQ40_2P(_outWeight, _draftOutPQ, _draftOutPSC);
        }

        _dPendingH = Alloc((long)hcDim * 4);
        _mtpH = Alloc((long)maxM * hcDim * 4);
        _mtpEh = Alloc((long)maxM * hc * 2 * H * 4);
        _mtpLogits = Alloc((long)cfg.Vocab * 4);
        _mtpOutH = Alloc((long)hcDim * 4);

        _pleHostSmall = new float[maxM * pleDim];
        _pleIdxSmall = new int[maxM * Math.Max(1, cfg.PleHeads)];
        _pinnedSmallHost = Cuda.AllocHostPinned(64L + (long)maxM * pleDim * 4, deviceMap: false);

        // GEMM dequant scratch sized for largest non-vocab 2D projection
        long maxGemmElems = 12288L * H;
        foreach (var tv in ws.ByName.Values)
        {
            if (tv.ExpertCount != 1) continue;
            if (tv.Name == "token_embd.weight" || tv.Name == "output.weight") continue;
            long e = (long)tv.Rows * tv.Cols;
            if (e > maxGemmElems) maxGemmElems = e;
        }
        _gemmScratch = Alloc(maxGemmElems * 2);
        K.SetGemmScratch(_gemmScratch, maxGemmElems * 2);
        if (Environment.GetEnvironmentVariable("T4_DEQ_OVERLAP") != "0")
        {
            _gemmScratch2 = Alloc(maxGemmElems * 2);
            K.SetGemmScratch2(_gemmScratch2, maxGemmElems * 2);
        }

        // Precompute RoPE inverse frequencies (shared by QSA headDim=256 and Indexer headDim=128)
        int ropeHalf = cfg.RopeDim / 2;
        var freqs = new float[ropeHalf];
        for (int i = 0; i < ropeHalf; i++)
            freqs[i] = 1.0f / (float)Math.Pow(cfg.RopeBase, 2.0 * i / cfg.RopeDim);
        IntPtr fBuf = Alloc(ropeHalf * 4L);
        Cuda.HtoD(fBuf, freqs);
        _freqs = fBuf;

        // Warm up cuBLAS once during init so the first prefill chunk doesn't pay ~230 ms lazy init
        Cuda.Memset(_gemmScratch, 0, 16 * 16 * 2);
        Cuda.GemmF16F32(_gemmScratch, _gemmScratch, _proj, 16, 16, 16);
        Cuda.Sync();

        Reset();
    }

    readonly IntPtr _freqs;

    IntPtr Alloc(long bytes)
    {
        IntPtr p = Cuda.Alloc(Math.Max(bytes, 4));
        _ownedAllocs.Add(p);
        return p;
    }

    static readonly bool _hcUpI8 = Environment.GetEnvironmentVariable("T4_HC_UP_I8") != "0";
    static readonly bool _hcFuseDown = Environment.GetEnvironmentVariable("T4_HC_FUSE_DOWN") != "0";
    static readonly bool _draftFuseArgmax = Environment.GetEnvironmentVariable("T4_DRAFT_FUSE_ARGMAX") != "0";

    void MaybeRepackHcUpI8(TensorView tv)
    {
        if (!_hcUpI8 || Cfg.HcCount != 4 || tv.Type != GgmlType.Q6_K || tv.PlaneMode != 5 || tv.Cols != 256 || tv.Rows != 4 * Cfg.Hidden)
            return;
        int H = Cfg.Hidden;
        tv.HcUpI8Q = Alloc((long)H * 64 * 16);
        tv.HcUpI8SC = Alloc((long)H * 32 * 4);
        K.Q4RepackHcUpQ6KToI8(tv, tv.HcUpI8Q, tv.HcUpI8SC, H);
    }

    IntPtr PfAlloc(long bytes)
    {
        IntPtr p = Cuda.Alloc(Math.Max(bytes, 4));
        _pfBufs.Add(p);
        return p;
    }

    void EnsureIdxScores(int m, int nvMax)
    {
        long need = (long)m * Math.Max(1, nvMax);
        if (need <= _idxScoresCapFloats) return;
        if (_idxScores != IntPtr.Zero) Cuda.Free(_idxScores);
        _idxScores = Cuda.Alloc(need * 4);
        _idxScoresCapFloats = need;
    }

    void EnsureKvPages(int neededPos)
    {
        int pagesNeeded = (neededPos + KvPageSize - 1) / KvPageSize;
        if (pagesNeeded > _kvMaxPages)
            throw new InvalidOperationException($"sequence {neededPos} exceeds max-seq {MaxSeq}");

        var c = Cfg;
        if (pagesNeeded > _kvAllocatedPages)
        {
            long kvBytes = (long)c.KvHeads * KvPageSize * c.HeadDim * 2;
            long idxRawBytes = (long)IdxRawPageSize * c.IdxHeadDim * 2;
            for (int l = 0; l < _lt.Length; l++)
            {
                if (_lt[l].IsRecr) continue;
                for (int p = _kvAllocatedPages; p < pagesNeeded; p++)
                {
                    _kvHostPagesK[l][p] = (ulong)Cuda.Alloc(kvBytes).ToInt64();
                    _kvHostPagesV[l][p] = (ulong)Cuda.Alloc(kvBytes).ToInt64();
                    _idxRawHostPages[l][p] = (ulong)Cuda.Alloc(idxRawBytes).ToInt64();
                }
                Cuda.HtoD(_kvDevPagesK[l], _kvHostPagesK[l], pagesNeeded);
                Cuda.HtoD(_kvDevPagesV[l], _kvHostPagesV[l], pagesNeeded);
                Cuda.HtoD(_idxRawDevPages[l], _idxRawHostPages[l], pagesNeeded);
            }
            _kvAllocatedPages = pagesNeeded;
        }

        int kpool = Math.Max(1, c.IdxKpool);
        int poolsNeeded = (neededPos + kpool - 1) / kpool;
        int poolPagesNeeded = Math.Max(1, (poolsNeeded + IdxPoolPageSize - 1) / IdxPoolPageSize);
        if (poolPagesNeeded > _idxPoolAllocatedPages)
        {
            long poolBytes = (long)IdxPoolPageSize * c.IdxHeadDim * 2;
            for (int l = 0; l < _lt.Length; l++)
            {
                if (_lt[l].IsRecr) continue;
                for (int p = _idxPoolAllocatedPages; p < poolPagesNeeded; p++)
                    _idxPoolHostPages[l][p] = (ulong)Cuda.Alloc(poolBytes).ToInt64();
                Cuda.HtoD(_idxPoolDevPages[l], _idxPoolHostPages[l], poolPagesNeeded);
            }
            _idxPoolAllocatedPages = poolPagesNeeded;
        }
    }

    void EnsurePrefillBuffers(int chunk)
    {
        if (_pfTok != IntPtr.Zero && _pfCap >= chunk) return;
        foreach (var p in _pfBufs) Cuda.Free(p);
        _pfBufs.Clear();

        var c = Cfg;
        int H = c.Hidden;
        int hc = c.HcCount;
        int hcDim = hc * H;
        int hcLr = c.HcLowRank;
        int qkDim = c.NumKHeads * c.HeadKDim;
        int vDim = c.NumVHeads * c.HeadVDim;
        int qkvDim = 2 * qkDim + vDim;
        int numChunks = (chunk + 63) / 64;

        _pfTok = PfAlloc((long)chunk * 4);
        _pfEmb = PfAlloc((long)chunk * H * 4);
        _pfResHc = PfAlloc((long)chunk * hcDim * 4);
        _pfXn = PfAlloc((long)chunk * hcDim * 4);
        _pfLoInject = PfAlloc((long)chunk * (hcLr + hc) * 4);
        _pfLo = PfAlloc((long)chunk * hcLr * 4);
        _pfInject = PfAlloc((long)chunk * hc * 4);
        _pfHcGate = PfAlloc((long)chunk * hcDim * 4);
        _pfMixed = PfAlloc((long)chunk * H * 4);
        _pfProj = PfAlloc((long)chunk * H * 4);

        long x16Elems = (long)chunk * Math.Max(Math.Max(hcDim, hc * 2 * H), Math.Max(qkvDim, vDim));
        _pfX16 = PfAlloc(x16Elems * 2);
        _pfPartial16 = PfAlloc((long)chunk * H * 2);
        _pfPeerBuf = PfAlloc((long)chunk * H * 2);

        long maxQ8Cols = Math.Max(H, c.ExpertUsed * c.ExpertFfn);
        long maxQ8Rows = Math.Max(chunk, chunk * c.ExpertUsed);
        _pfXqSeq = PfAlloc(Math.Max((long)chunk * (H / 32), (long)chunk * c.ExpertUsed * (c.ExpertFfn / 32)) * 4 * 8);
        _pfXmeta = PfAlloc(Math.Max((long)chunk * (H / 32), (long)chunk * c.ExpertUsed * (c.ExpertFfn / 32)) * 8);

        int pleDim = Math.Max(1, c.PleHeads * c.PleHeadDim);
        _pfPleEmb = PfAlloc((long)chunk * pleDim * 4);
        _pfPleKey = PfAlloc((long)chunk * hcDim * 4);
        _pfPleVal = PfAlloc((long)chunk * H * 4);
        _pfPleGated = PfAlloc((long)chunk * hcDim * 4);
        _pfPleNormConv = PfAlloc((long)chunk * hcDim * 4);

        _pfQkvz = PfAlloc((long)chunk * (qkvDim + vDim) * 4);
        _pfQkv = PfAlloc((long)chunk * qkvDim * 4);
        _pfZ = PfAlloc((long)chunk * vDim * 4);
        _pfConvOut = PfAlloc((long)chunk * qkvDim * 4);
        _pfGated = PfAlloc((long)chunk * vDim * 4);
        _pfGated16 = PfAlloc((long)chunk * vDim * 2);

        _pfQkN = PfAlloc((long)chunk * 2 * qkDim * 4);
        _pfAb = PfAlloc((long)chunk * 2 * c.NumVHeads * 4);
        _pfDecay = PfAlloc((long)chunk * c.NumVHeads * 4);
        _pfBeta = PfAlloc((long)chunk * c.NumVHeads * 4);
        _pfGdnGamma = PfAlloc((long)numChunks * c.NumVHeads * 64 * 4);
        _pfGdnM = PfAlloc((long)numChunks * c.NumVHeads * 64 * 64 * 2);
        _pfGdnU = PfAlloc((long)numChunks * c.NumVHeads * 64 * 128 * 2);
        _pfGdnW = PfAlloc((long)numChunks * c.NumVHeads * 64 * 128 * 2);

        int qDim = c.Heads * c.HeadDim;
        int kvDim = c.KvHeads * c.HeadDim;
        _pfQf = PfAlloc((long)chunk * 2 * qDim * 4);
        _pfQ = PfAlloc((long)chunk * qDim * 4);
        _pfQGate = PfAlloc((long)chunk * qDim * 4);
        _pfK = PfAlloc((long)chunk * kvDim * 4);
        _pfV = PfAlloc((long)chunk * kvDim * 4);
        _pfAttnOut = PfAlloc((long)chunk * qDim * 4);

        _pfIdxQ = PfAlloc((long)chunk * c.IdxHeads * c.IdxHeadDim * 4);
        _pfIdxKRaw = PfAlloc((long)chunk * c.IdxHeadDim * 4);
        int topKPools = c.IdxTopK / Math.Max(1, c.IdxKpool);
        _pfIdxTopPools = PfAlloc((long)chunk * Math.Max(1, topKPools) * 4);

        _pfMoeLogits = PfAlloc((long)chunk * c.ExpertCount * 4);
        _pfMoeTopIdx = PfAlloc((long)chunk * c.ExpertUsed * 4);
        _pfMoeTopW = PfAlloc((long)chunk * c.ExpertUsed * 4);
        _pfMoeExpOffsets = PfAlloc((c.ExpertCount + 1) * 4L);
        _pfMoeSortedTok = PfAlloc((long)chunk * c.ExpertUsed * 4);
        _pfMoeSortedSlot = PfAlloc((long)chunk * c.ExpertUsed * 4);
        _pfMoeSlotToP = PfAlloc((long)chunk * c.ExpertUsed * 4);
        _pfMoeSortedW = PfAlloc((long)chunk * c.ExpertUsed * 4);
        _pfMoeHidden = PfAlloc((long)chunk * c.ExpertUsed * c.ExpertFfn * 4);
        _pfMoeTmp16 = PfAlloc((long)chunk * c.ExpertUsed * H * 2);

        _pfShGate = PfAlloc((long)chunk * c.SharedFfn * 4);
        _pfShUp = PfAlloc((long)chunk * c.SharedFfn * 4);
        _pfShOut = PfAlloc((long)chunk * H * 4);
        _pfShGateLogit = PfAlloc((long)chunk * 4);

        _pfMtpH = PfAlloc((long)chunk * hcDim * 4);
        _pfMtpEh = PfAlloc((long)chunk * hc * 2 * H * 4);

        _pfCap = chunk;
    }

    public void BindContext() => Cuda.BindContext();
    public void Sync() => Cuda.Sync();

    public void Reset()
    {
        Pos = 0;
        _mtpPos = 0;
        _hasPendingH = false;
        _tokHistory.Clear();
        _pleWrite = 0;
        if (_pleRing != IntPtr.Zero)
        {
            int pleHist = (Cfg.PleConvKernel - 1) * Cfg.PleNgram;
            Cuda.Memset(_pleRing, 0, (long)pleHist * Cfg.HcCount * Cfg.Hidden * 4);
        }
        int qkvDim = Cfg.NumKHeads * Cfg.HeadKDim * 2 + Cfg.NumVHeads * Cfg.HeadVDim;
        for (int l = 0; l < _lt.Length; l++)
        {
            _convWrite[l] = 0;
            if (_lt[l].IsRecr)
            {
                Cuda.Memset(_gdnState[l], 0, (long)Cfg.NumVHeads * Cfg.HeadKDim * Cfg.HeadVDim * 4);
                Cuda.Memset(_convRing[l], 0, (long)(Cfg.ConvKernel - 1) * qkvDim * 4);
            }
        }
        Cuda.Memset(_dPendingH, 0, (long)Cfg.HcCount * Cfg.Hidden * 4);
        _lastLogitRow = 0;
        _mtpDeferredCount = 0;
        LastDraftCount = 0;
        LastAcceptedCount = 0;
    }

    unsafe void UploadTokIdsAsync(int[] ids, int m)
    {
        int* pTok = (int*)_pinnedSmallHost;
        for (int i = 0; i < m; i++) pTok[i] = ids[i];
        Cuda.HtoDAsync(_tokIds, _pinnedSmallHost, (long)m * 4);
    }

    internal void FlushDeferredMtpCatchup()
    {
        if (_mtpDeferredCount <= 0) return;
        int cnt = _mtpDeferredCount;
        _mtpDeferredCount = 0;
        var catchIds = new int[cnt];
        Array.Copy(_mtpDeferredIds, 0, catchIds, 0, cnt);
        RunMtpSmallBatch(catchIds, cnt, _mtpH, _mtpPos, computeLogits: false);
    }

    // ---- PLE host helper ----
    public unsafe float[] ComputePleBatchHost(int[] ids, int start, int m)
    {
        if (_pleTable == null || m <= 0) return Array.Empty<float>();
        int nHeads = _pleTable.NumHeads;
        int keep = Math.Min(_tokHistory.Count, _pleTable.NgramSize - 1);
        int histStart = _tokHistory.Count - keep;
        int len = keep + m;
        Span<int> buf = len <= 64 ? stackalloc int[len] : new int[len];
        for (int i = 0; i < keep; i++) buf[i] = _tokHistory[histStart + i];
        ids.AsSpan(start, m).CopyTo(buf.Slice(keep, m));
        int idxLen = m * nHeads;
        Span<int> idx = idxLen <= 128 ? stackalloc int[idxLen] : new int[idxLen];
        _pleTable.ComputeRowIndices(buf, keep, m, idx);
        var outF = new float[m * _pleTable.TotalDim];
        fixed (float* pOut = outF)
            _pleTable.GatherDequantF32(idx, m, pOut);
        return outF;
    }

    unsafe void UploadPleSmall(int[] ids, int m, float[]? precomputedPle)
    {
        if (_pleTable == null) return;
        int totalFloats = m * _pleTable.TotalDim;
        IntPtr dstPin = Cuda.Ptr(_pinnedSmallHost, 64);
        if (precomputedPle != null)
        {
            fixed (float* pSrc = precomputedPle)
                Buffer.MemoryCopy(pSrc, (void*)dstPin, (long)totalFloats * 4, (long)totalFloats * 4);
            Cuda.HtoDAsync(_pleEmb, dstPin, (long)totalFloats * 4);
            return;
        }
        int keep = Math.Min(_tokHistory.Count, _pleTable.NgramSize - 1);
        int histStart = _tokHistory.Count - keep;
        Span<int> histAndBatch = stackalloc int[keep + m];
        for (int i = 0; i < keep; i++) histAndBatch[i] = _tokHistory[histStart + i];
        for (int i = 0; i < m; i++) histAndBatch[keep + i] = ids[i];
        _pleTable.ComputeRowIndices(histAndBatch, keep, m, _pleIdxSmall.AsSpan(0, m * _pleTable.NumHeads));
        _pleTable.GatherDequantF32(_pleIdxSmall.AsSpan(0, m * _pleTable.NumHeads), m, (float*)dstPin);
        Cuda.HtoDAsync(_pleEmb, dstPin, (long)totalFloats * 4);
    }

    static readonly bool _pfArF16 = Environment.GetEnvironmentVariable("T4_PF_AR_F16") == "1";
    static readonly bool _pfArHtod = Environment.GetEnvironmentVariable("T4_PF_AR_HTOD") == "1";
    static readonly bool _moeDedup = Environment.GetEnvironmentVariable("T4_MOE_DEDUP") != "0";
    static readonly bool _moeFusePre = Environment.GetEnvironmentVariable("T4_MOE_FUSE_PRE") != "0";
    static readonly bool _idxTc = Environment.GetEnvironmentVariable("T4_IDX_TC") != "0";

    // ---- TP=2 prefill AllReduce helper ----
    IntPtr Tp2ExchangeBytes(long bytes, out int slot)
    {
        long step = _tp!.PfStep++;
        slot = (int)(step & 1);
        IntPtr myCpu = (_tp.Rank == 0 ? _tp.PfCpuHost0 : _tp.PfCpuHost1)[slot];
        IntPtr peerCpu = (_tp.Rank == 0 ? _tp.PfCpuHost1 : _tp.PfCpuHost0)[slot];
        IntPtr myEvW = (_tp.Rank == 0 ? _tp.EvWrite0 : _tp.EvWrite1)[slot];
        IntPtr peerEvW = (_tp.Rank == 0 ? _tp.EvWrite1 : _tp.EvWrite0)[slot];
        IntPtr peerEvR = (_tp.Rank == 0 ? _tp.EvRead1 : _tp.EvRead0)[slot];
        IntPtr peerDev = (_tp.Rank == 0 ? _tp.PfDev1 : _tp.PfDev0)[slot];
        if (step >= 2)
            Cuda.StreamWaitEvent(Cuda.Stream, peerEvR);
        Cuda.DtoHAsync(myCpu, _pfPartial16, bytes);
        Cuda.RecordEvent(myEvW);
        _tp.SyncBarrier.SignalAndWait();
        Cuda.StreamWaitEvent(Cuda.Stream, peerEvW);
        if (!_pfArHtod)
            return peerDev;
        Cuda.HtoDAsync(_pfPeerBuf, peerCpu, bytes);
        Cuda.RecordEvent((_tp.Rank == 0 ? _tp.EvRead0 : _tp.EvRead1)[slot]);
        return _pfPeerBuf;
    }

    IntPtr Tp2ExchangeF16(int m, int hidden, out int slot) =>
        Tp2ExchangeBytes((long)m * hidden * 2, out slot);

    IntPtr Tp2ExchangeQ8(int m, int hidden, out int slot) =>
        Tp2ExchangeBytes((long)m * (hidden >> 5) * 34, out slot);

    void Tp2MarkReadDone(int slot)
    {
        if (!_pfArHtod)
            Cuda.RecordEvent((_tp!.Rank == 0 ? _tp.EvRead0 : _tp.EvRead1)[slot]);
    }

    // ---- Single-token / small-batch (m <= 4) trunk forward ----

    public void ForwardToken(int tokenId) => ForwardSmallBatch(new[] { tokenId }, 1, precomputedPle: null, saveSnaps: false);

    internal void ForwardSmallBatch(int[] ids, int m, float[]? precomputedPle, bool saveSnaps)
    {
        if (_mtpDeferredCount > 0) FlushDeferredMtpCatchup();
        var c = Cfg;
        if (Pos + m > MaxSeq)
            throw new InvalidOperationException($"pos ({Pos} + {m}) exceeds max-seq {MaxSeq}");
        EnsureKvPages(Pos + m);

        bool useGraph = Environment.GetEnvironmentVariable("T4_Q4_GRAPH") != "0" && !_q4Prof && !K.Prof && m <= MaxSmallM;

        if (_tp != null)
        {
            _tp.Epoch++;
            Cuda.MemsetU32Async(_dArEpoch, _tp.Epoch);
        }

        UploadTokIdsAsync(ids, m);
        UploadPleSmall(ids, m, precomputedPle);
        Cuda.MemsetU32Async(_dPos, (uint)Pos);
        _lastLogitRow = m - 1;

        if (HostProf)
        {
            if (_hpEv0 == IntPtr.Zero) { _hpEv0 = Cuda.CreateEvent(); _hpEv1 = Cuda.CreateEvent(); }
            Cuda.RecordEvent(_hpEv0);
        }

        if (useGraph)
        {
            int snapSlot = (saveSnaps && m > 1) ? 1 : 0;
            ref IntPtr g = ref _fwdGraphs[m - 1, snapSlot];
            if (g == IntPtr.Zero)
            {
                Cuda.Sync();
                Cuda.BeginCapture();
                EmitForwardSmallBatchKernels(m, saveSnaps, useDevicePos: true);
                g = Cuda.EndCaptureInstantiate();
            }
            Cuda.LaunchGraph(g);
        }
        else
        {
            EmitForwardSmallBatchKernels(m, saveSnaps, useDevicePos: false);
        }
        if (HostProf) Cuda.RecordEvent(_hpEv1);

        if (c.PleLayer >= 0)
            _pleWrite = (_pleWrite + m) % ((c.PleConvKernel - 1) * c.PleNgram);
        for (int l = 0; l < _trunkLayers; l++)
            if (_lt[l].IsRecr) _convWrite[l] = (_convWrite[l] + m) % (c.ConvKernel - 1);
        _hasPendingH = true;
        for (int i = 0; i < m; i++) _tokHistory.Add(ids[i]);
        Pos += m;
    }

    void EmitForwardSmallBatchKernels(int m, bool saveSnaps, bool useDevicePos)
    {
        var c = Cfg;
        int H = c.Hidden;
        int hc = c.HcCount;
        int hcDim = hc * H;
        int hcLr = c.HcLowRank;
        int qkDim = c.NumKHeads * c.HeadKDim;
        int vDim = c.NumVHeads * c.HeadVDim;
        int qkvDim = 2 * qkDim + vDim;
        int ropeHalf = c.RopeDim / 2;
        int topKPools = c.IdxTopK / Math.Max(1, c.IdxKpool);
        float attnScale = 1.0f / (float)Math.Sqrt(c.HeadDim);
        IntPtr dPos = useDevicePos ? _dPos : IntPtr.Zero;

        int vocabOff = _tp != null ? _tp.VocabOffset : 0;
        double tEmb = 0, tPle = 0, tHc = 0, tGdn = 0, tQsa = 0, tMoe = 0, tAr = 0, tHead = 0;

        Q4ProfMark(ref tEmb, () =>
        {
            if (_tp != null)
            {
                K.Q4EmbedQ5KHc(_tokIds, _emb, _embBuf, IntPtr.Zero, H, vocabOff, hc, m);
                K.Q4Tp2ArEmbedHc(_embBuf, _resHc, _tp.HostBuf0, _tp.HostBuf1, _tp.Seq0, _tp.Seq1, _dArEpoch, _tp.Rank, 0, m, H, hc);
            }
            else
            {
                K.Q4EmbedQ5KHc(_tokIds, _emb, IntPtr.Zero, _resHc, H, vocabOff, hc, m);
            }
            K.Q4HcGroupedRmsNorm(_resHc, _lt[0].HcAttnNorm.Dev, _xn, m, hc, H, c.Eps, _xqSeq, _xmeta);
        });

        for (int l = 0; l < _trunkLayers; l++)
        {
            var t = _lt[l];

            if (t.HasPle)
            {
                Q4ProfMark(ref tPle, () =>
                {
                    K.Q4Linear(t.PleKey!, _pleEmb, IntPtr.Zero, IntPtr.Zero, _pleKey, m);
                    K.Q4Linear(t.PleVal!, _pleEmb, IntPtr.Zero, IntPtr.Zero, _pleVal, m);
                    K.Q4PleGateNorm(_pleKey, _resHc, _pleVal, t.PleNormKey!.Dev, t.PleNormQuery!.Dev, t.PleNormConv!.Dev,
                        _pleGated, _pleNormConv, m, hc, H, c.Eps);
                    K.Q4PleConvSiluAdd(_pleNormConv, _pleGated, t.PleConv1d!.Dev, _pleRing, _resHc,
                        saveSnaps && m > 1 ? _snapPleRing : IntPtr.Zero, m, _pleWrite, hcDim, dPos);
                    K.Q4HcGroupedRmsNorm(_resHc, t.HcAttnNorm.Dev, _xn, m, hc, H, c.Eps, _xqSeq, _xmeta);
                });
            }

            // HC Attn mix (_xn is already quantized in _xqSeq/_xmeta; fuses _mixed Q8_1 quantization!)
            Q4ProfMark(ref tHc, () =>
                RunHcMixSmallBatch(t.HcAttnDownInject, t.HcAttnUp, _xn, _inject, m, hcLr, hc, H, hcLr + hc, quantizeMixed: true));

            if (t.IsRecr)
            {
                Q4ProfMark(ref tGdn, () =>
                {
                    K.Q4Linear(t.Qkvz!, _mixed, _xqSeq, _xmeta, _qkvz, m);
                    K.Q4Linear(t.Ba!, _mixed, _xqSeq, _xmeta, _ba, m);
                    K.Q4ConvStepSnap(_qkvz, _convWT[l], _convRing[l], _convOut,
                        saveSnaps && m > 1 ? _snapConvRing[l] : IntPtr.Zero, m, _convWrite[l], qkvDim, qkvDim + vDim, dPos);

                    K.Q4GdnStepSig(_convOut, _ba, t.SsmA!.Dev, t.DtBias!.Dev,
                        _gdnState[l], _gated, saveSnaps && m > 1 ? _snapGdnState[l] : IntPtr.Zero,
                        m, qkDim, vDim, c.NumVHeads, c.NumKHeads, c.Eps);

                    IntPtr gatedOut = t.SsmOut!.Type is GgmlType.F32 or GgmlType.F16 or GgmlType.BF16 ? _gated : IntPtr.Zero;
                    K.Q4GdnRmsNormSigQ8(_gated, _qkvz, t.SsmNorm!.Dev, _xqSeq, _xmeta, gatedOut,
                        m, qkvDim, vDim, c.NumVHeads, c.Eps);
                    K.Q4Linear(t.SsmOut!, _gated, _xqSeq, _xmeta, _proj, m);
                });
            }
            else
            {
                Q4ProfMark(ref tQsa, () => RunQsaSmallBatch(l, t, Pos, m, ropeHalf, topKPools, attnScale, dPos));
            }

            // Combine attn + norm for FFN
            Q4ProfMark(ref tAr, () =>
            {
                if (_tp != null)
                {
                    K.Q4Tp2ArHcCombineNorm(_proj, _resHc, _inject, t.HcFfnNorm.Dev, _xn,
                        _tp.HostBuf0, _tp.HostBuf1, _tp.Seq0, _tp.Seq1, _dArEpoch, _tp.Rank, 1 + 2 * l,
                        m, hc, H, c.Eps, _xqSeq, _xmeta, _tp.UseP2p);
                }
                else
                {
                    K.Q4HcCombine(_resHc, _proj, _inject, m, hc, H);
                    K.Q4HcGroupedRmsNorm(_resHc, t.HcFfnNorm.Dev, _xn, m, hc, H, c.Eps, _xqSeq, _xmeta);
                }
            });

            // HC FFN mix (_xn is already quantized in _xqSeq/_xmeta)
            Q4ProfMark(ref tHc, () =>
                RunHcMixSmallBatch(t.HcFfnDownInject, t.HcFfnUp, _xn, _inject, m, hcLr, hc, H, hcLr + hc));

            // MoE + Shared expert
            Q4ProfMark(ref tMoe, () => RunMoeSmallBatch(t, m));

            // Combine FFN + optional norm for next layer (skip norm if next layer is PLE!)
            bool nextHasPle = (l + 1 < _trunkLayers) && _lt[l + 1].HasPle;
            IntPtr nextNormW = (l + 1 < _trunkLayers)
                ? (nextHasPle ? IntPtr.Zero : _lt[l + 1].HcAttnNorm.Dev)
                : _outHcNorm.Dev;
            IntPtr nextXn = nextNormW != IntPtr.Zero ? _xn : IntPtr.Zero;
            IntPtr nextXq = nextNormW != IntPtr.Zero ? _xqSeq : IntPtr.Zero;
            IntPtr nextXm = nextNormW != IntPtr.Zero ? _xmeta : IntPtr.Zero;

            Q4ProfMark(ref tAr, () =>
            {
                if (_tp != null)
                {
                    K.Q4Tp2ArHcCombineNorm(_proj, _resHc, _inject, nextNormW, nextXn,
                        _tp.HostBuf0, _tp.HostBuf1, _tp.Seq0, _tp.Seq1, _dArEpoch, _tp.Rank, 2 + 2 * l,
                        m, hc, H, c.Eps, nextXq, nextXm, _tp.UseP2p);
                }
                else
                {
                    K.Q4HcCombine(_resHc, _proj, _inject, m, hc, H);
                    if (nextNormW != IntPtr.Zero)
                        K.Q4HcGroupedRmsNorm(_resHc, nextNormW, _xn, m, hc, H, c.Eps, _xqSeq, _xmeta);
                }
            });
        }

        // Save last token's res_hc -> _dPendingH
        Cuda.DtoDAsync(_dPendingH, Cuda.Ptr(_resHc, (long)(m - 1) * hcDim * 4), (long)hcDim * 4);

        // Output HC head + LM head logits for all m tokens (_xn is already quantized in _xqSeq/_xmeta)
        Q4ProfMark(ref tHead, () =>
        {
            RunHcMixSmallBatch(_outHcDown, _outHcUp, _xn, IntPtr.Zero, m, hcLr, hc, H, hcLr, quantizeMixed: true);

            K.Q4Linear(_outWeight, _mixed, _xqSeq, _xmeta, _logits, m);
            if (saveSnaps)
                K.Q4ArgmaxBatch(_logits, Cfg.Vocab, m, _argmaxPairs);
        });

        if (_q4Prof && (_tp == null || _tp.Rank == 0))
            Console.Error.WriteLine($"[q4-dec-prof m={m} pos={Pos}] emb={tEmb:F2} ple={tPle:F2} hc={tHc:F2} gdn={tGdn:F2} qsa={tQsa:F2} moe={tMoe:F2} ar={tAr:F2} head={tHead:F2} sum={tEmb+tPle+tHc+tGdn+tQsa+tMoe+tAr+tHead:F2} ms");
    }

    void RunHcMixSmallBatch(TensorView hcDown, TensorView hcUp, IntPtr xn, IntPtr injectOut, int m, int hcLr, int hc, int H, int stride, bool quantizeMixed = false)
    {
        if (_hcFuseDown && hcLr == 256 && m <= MaxSmallM
            && hcDown.Type == GgmlType.Q8_0 && hcDown.PlaneMode == 6 && hcDown.Cols >= 4096 && (hcDown.Cols & 31) == 0
            && hcDown.Rows == stride)
        {
            K.Q4HcDownSiluQ8(hcDown, _xqSeq, _xmeta, _loInject, _hcLoXq, _hcLoXm, injectOut, _moeTicket, m, hc);
        }
        else
        {
            K.Q4Linear(hcDown, xn, _xqSeq, _xmeta, _loInject, m);
            if (hcLr == 256)
            {
                K.Q4HcLoSiluQ8(_loInject, _hcLoXq, _hcLoXm, injectOut, m, hcLr, hc, stride);
            }
            else
            {
                K.Q4HcLoSilu(_loInject, _lo, injectOut, m, hcLr, hc, stride);
                K.Q4QuantizeXBatch(_lo, _hcLoXq, _hcLoXm, m, hcLr);
            }
        }
        K.Q4HcUpPreGated(hcUp, _lo, _hcLoXq, _hcLoXm, xn, _hcGate, _mixed, m, hc, H,
            quantizeMixed ? _xqSeq : IntPtr.Zero, quantizeMixed ? _xmeta : IntPtr.Zero);
    }

    void RunQsaSmallBatch(int l, LayerT t, int posBase, int m, int ropeHalf, int topKPools, float attnScale, IntPtr dPos)
    {
        var c = Cfg;
        // Indexer
        K.Q4Linear(t.IdxKProj!, _mixed, IntPtr.Zero, IntPtr.Zero, _idxKRaw, m);
        K.Q4IdxKAppend(_idxKRaw, _idxRawDevPages[l], posBase, m, c.IdxHeadDim, dPos);
        if (dPos != IntPtr.Zero)
        {
            K.Q4IdxKPool(_idxRawDevPages[l], _idxPoolDevPages[l], t.IdxKNorm!.Dev, _freqs,
                0, 0, c.IdxHeadDim, ropeHalf, c.Eps, dPos, m);
        }
        else
        {
            int bFirst = posBase >> 2;
            int bLast = ((posBase + m) >> 2) - 1;
            if (bLast >= bFirst)
                K.Q4IdxKPool(_idxRawDevPages[l], _idxPoolDevPages[l], t.IdxKNorm!.Dev, _freqs,
                    bFirst, bLast, c.IdxHeadDim, ropeHalf, c.Eps);
        }

        K.Q4Linear(t.IdxQProj!, _mixed, IntPtr.Zero, IntPtr.Zero, _idxQ, m);
        K.Q4IdxQNormRope(_idxQ, t.IdxQNorm!.Dev, _freqs, posBase, m, c.IdxHeads, c.IdxHeadDim, ropeHalf, c.Eps, dPos);

        if (dPos != IntPtr.Zero)
        {
            int nvCap = (MaxSeq + Math.Max(1, c.IdxKpool) - 1) / Math.Max(1, c.IdxKpool);
            if (nvCap > topKPools)
            {
                K.Q4LightningIdxScore(_idxQ, _idxPoolDevPages[l], _decIdxScores, 0, m, nvCap, nvCap, dPos, topKPools);
                K.Q4IdxTopk512(_decIdxScores, _idxTopPools, 0, m, nvCap, topKPools, dPos);
            }
        }
        else
        {
            int nvMax = (posBase + m) >> 2;
            if (nvMax > topKPools)
            {
                K.Q4LightningIdxScore(_idxQ, _idxPoolDevPages[l], _decIdxScores, posBase, m, nvMax, nvMax);
                K.Q4IdxTopk512(_decIdxScores, _idxTopPools, posBase, m, nvMax, topKPools);
            }
        }

        // Q, K, V
        K.Q4Linear(t.Q!, _mixed, _xqSeq, _xmeta, _qf, m);
        K.Q4Linear(t.K!, _mixed, _xqSeq, _xmeta, _k, m);
        K.Q4Linear(t.V!, _mixed, _xqSeq, _xmeta, _v, m);

        K.Q4QsaQkNormRope(_qf, _k, _q, _qGate, t.QNorm!.Dev, t.KNorm!.Dev, _freqs,
            posBase, m, c.Heads, c.KvHeads, c.HeadDim, ropeHalf, c.Eps, dPos);
        K.KvAppendPaged(_k, _v, _kvDevPagesK[l], _kvDevPagesV[l], dPos, posBase, m, c.KvHeads, c.HeadDim);

        K.Q4QsaAttn(_q, _qGate, _kvDevPagesK[l], _kvDevPagesV[l], _idxTopPools, _fdPartial, _attnOut,
            posBase, m, c.Heads, c.KvHeads, c.HeadDim, topKPools, attnScale, dPos);

        K.Q4QuantizeXBatch(_attnOut, _xqSeq, _xmeta, m, c.Heads * c.HeadDim);
        K.Q4Linear(t.AttnOut!, _attnOut, _xqSeq, _xmeta, _proj, m);
    }

    void RunMoeSmallBatch(LayerT t, int m)
    {
        var c = Cfg;
        bool dedup = _moeDedup && m >= 2 && m <= MaxSmallM;
        bool fusedPre = _moeFusePre && m <= MaxSmallM && c.ExpertCount == 256 && c.ExpertUsed == 8 && c.Hidden % 256 == 0
            && t.MoeRouter.Type == GgmlType.F16 && t.MoeRouter.PlaneMode == 0
            && t.ShGateInp.Type == GgmlType.F32 && t.ShGateInp.Rows == 1;
        if (fusedPre)
        {
            K.Q4MoePre(t.MoeRouter, t.ShGateInp, _mixed, _moeLogits, _shGateLogit, _xqSeq, _xmeta, _moeTopIdx, _moeTopW,
                dedup ? _moeUniqExp : IntPtr.Zero, _moeUniqCnt, _moeUniqSlots, _moeNumUniq, _moeTicket, m, c.Hidden);
        }
        else
        {
            K.Q4Linear(t.MoeRouter, _mixed, IntPtr.Zero, IntPtr.Zero, _moeLogits, m);
            K.Q4MoeRouterTopk8(_moeLogits, _moeTopIdx, _moeTopW, m, c.ExpertCount);
            if (dedup)
                K.Q4MoeDedupSlots(_moeTopIdx, _moeUniqExp, _moeUniqCnt, _moeUniqSlots, _moeNumUniq, m * c.ExpertUsed);
            K.Q4QuantizeXBatch(_mixed, _xqSeq, _xmeta, m, c.Hidden);
        }

        if (dedup)
            K.Q4MoeGateUpDedup(t.MoeGate, t.MoeUp, _xqSeq, _xmeta, _moeUniqExp, _moeUniqCnt, _moeUniqSlots, _moeHidden, m);
        else
            K.Q4MoeGateUpDp4a(t.MoeGate, t.MoeUp, _xqSeq, _xmeta, _moeTopIdx, _moeHidden, m);

        // Shared expert (reuses _xqSeq/_xmeta of _mixed!)
        if (m <= MaxSmallM && t.ShGate.Type == GgmlType.Q8_0 && t.ShGate.PlaneMode == 6
            && t.ShUp.Type == GgmlType.Q8_0 && t.ShUp.PlaneMode == 6 && t.ShGate.Cols % 32 == 0)
        {
            K.Q4ShGateUpSilu(t.ShGate, t.ShUp, _xqSeq, _xmeta, _shGate, m);
        }
        else
        {
            K.Q4Linear(t.ShGate, _mixed, _xqSeq, _xmeta, _shGate, m);
            K.Q4Linear(t.ShUp, _mixed, _xqSeq, _xmeta, _shUp, m);
            K.Q4SiluMul(_shGate, _shUp, _shGate, (long)m * c.SharedFfn);
        }
        if (!fusedPre)
            K.Q4Linear(t.ShGateInp, _mixed, IntPtr.Zero, IntPtr.Zero, _shGateLogit, m);

        K.Q4QuantizeXBatch(_shGate, _xqSeq, _xmeta, m, c.SharedFfn);
        K.Q4Linear(t.ShDown, _shGate, _xqSeq, _xmeta, _shOut, m);

        // Quantize _moeHidden[m*8, ExpertFfn] -> MoE down + add gated shared expert
        K.Q4QuantizeXBatch(_moeHidden, _xqSeq, _xmeta, m * c.ExpertUsed, c.ExpertFfn);
        if (dedup)
            K.Q4MoeDownDedupAddSh(t.MoeDown, _xqSeq, _xmeta, _moeUniqExp, _moeUniqCnt, _moeUniqSlots, _moeNumUniq, _moeTopW, _shOut, _shGateLogit, _proj, m);
        else
            K.Q4MoeDownDp4aAddSh(t.MoeDown, _xqSeq, _xmeta, _moeTopIdx, _moeTopW, _shOut, _shGateLogit, _proj, m);
    }

    // ---- Batched Prefill ----

    public void Prefill(int[] ids, int chunk = 2048, Action<int, int>? onProgress = null)
    {
        if (ids == null || ids.Length == 0) return;
        if (chunk <= 0) chunk = 512;
        if (_tp != null && chunk > 4096) chunk = 4096;
        if (Pos + ids.Length > MaxSeq)
            throw new InvalidOperationException($"prefill ({Pos} + {ids.Length}) exceeds max-seq {MaxSeq}");

        EnsureKvPages(Pos + ids.Length);
        EnsurePrefillBuffers(Math.Min(chunk, ids.Length));

        for (int start = 0; start < ids.Length; start += chunk)
        {
            int m = Math.Min(chunk, ids.Length - start);
            bool isLastChunk = (start + m == ids.Length);
            PrefillChunkInternal(ids, start, m, isLastChunk, precomputedPle: null);
            onProgress?.Invoke(start + m, ids.Length);
        }
    }

    internal void PreparePrefill(int totalIds, int chunk)
    {
        if (Pos + totalIds > MaxSeq)
            throw new InvalidOperationException($"prefill ({Pos} + {totalIds}) exceeds max-seq {MaxSeq}");
        EnsureKvPages(Pos + totalIds);
        EnsurePrefillBuffers(Math.Min(chunk, totalIds));
    }

    internal void PrefillChunkInternal(int[] ids, int start, int m, bool isLastChunk, float[]? precomputedPle)
    {
        var c = Cfg;
        int H = c.Hidden;
        int hc = c.HcCount;
        int hcDim = hc * H;
        int hcLr = c.HcLowRank;
        int qkDim = c.NumKHeads * c.HeadKDim;
        int vDim = c.NumVHeads * c.HeadVDim;
        int qkvDim = 2 * qkDim + vDim;
        int ropeHalf = c.RopeDim / 2;
        int topKPools = c.IdxTopK / Math.Max(1, c.IdxKpool);
        float attnScale = 1.0f / (float)Math.Sqrt(c.HeadDim);
        int vocabOff = _tp != null ? _tp.VocabOffset : 0;

        int pos = Pos;
        if (_mtpDeferredCount > 0) FlushDeferredMtpCatchup();

        if (m <= MaxSmallM)
        {
            var sub = new int[m];
            Array.Copy(ids, start, sub, 0, m);
            if (_hasMtp && MtpEnabled)
            {
                // Save old _dPendingH as h_prev[0] BEFORE ForwardSmallBatch overwrites _dPendingH & _resHc!
                Cuda.DtoDAsync(_mtpH, _dPendingH, (long)hcDim * 4);
                ForwardSmallBatch(sub, m, precomputedPle, saveSnaps: false);
                if (m > 1)
                    Cuda.DtoDAsync(Cuda.Ptr(_mtpH, (long)hcDim * 4), _resHc, (long)(m - 1) * hcDim * 4);
                RunMtpSmallBatch(sub, m, _mtpH, pos, computeLogits: false);
            }
            else
            {
                ForwardSmallBatch(sub, m, precomputedPle, saveSnaps: false);
            }
            return;
        }
        _lastLogitRow = 0;

        Cuda.HtoD(_pfTok, ids, start, m);
        if (_pleTable != null)
        {
            float[] ple = precomputedPle ?? ComputePleBatchHost(ids, start, m);
            Cuda.HtoD(_pfPleEmb, ple, 0, m * _pleTable.TotalDim);
        }

        double pEmb = 0, pPle = 0, pHc = 0, pGdn = 0, pQsa = 0, pMoe = 0, pExch = 0, pHead = 0, pMtp = 0;
        _pMoeRt = _pMoeGu = _pMoeSh = _pMoeDn = 0;

        // Embedding -> _pfEmb & _pfResHc
        Q4ProfMark(ref pEmb, () =>
        {
            if (_tp != null)
            {
                K.Q4EmbedQ5KHc(_pfTok, _emb, _pfEmb, IntPtr.Zero, H, vocabOff, hc, m);
                if (_pfArF16)
                {
                    K.F32ToF16(_pfEmb, _pfPartial16, (long)m * H);
                    IntPtr peer16 = Tp2ExchangeF16(m, H, out int arSlot);
                    K.Q4PfEmbedAddHc(_pfEmb, peer16, _pfResHc, m, hc, H);
                    Tp2MarkReadDone(arSlot);
                }
                else
                {
                    K.Q4F32ToQ80(_pfEmb, _pfPartial16, (long)m * H);
                    IntPtr peerQ8 = Tp2ExchangeQ8(m, H, out int arSlot);
                    K.Q4PfEmbedAddHcQ8(_pfEmb, peerQ8, _pfResHc, m, hc, H);
                    Tp2MarkReadDone(arSlot);
                }
            }
            else
            {
                K.Q4EmbedQ5KHc(_pfTok, _emb, _pfEmb, _pfResHc, H, vocabOff, hc, m);
            }
            K.Q4HcGroupedRmsNorm(_pfResHc, _lt[0].HcAttnNorm.Dev, _pfXn, m, hc, H, c.Eps);
        });

        for (int l = 0; l < _trunkLayers; l++)
        {
            var t = _lt[l];

            if (t.HasPle)
            {
                Q4ProfMark(ref pPle, () =>
                {
                    K.F32ToF16(_pfPleEmb, _pfX16, (long)m * _pleTable!.TotalDim);
                    K.GemmBatched(t.PleKey!, _pfX16, _pfPleKey, m);
                    K.GemmBatched(t.PleVal!, _pfX16, _pfPleVal, m);
                    K.Q4PleGateNorm(_pfPleKey, _pfResHc, _pfPleVal, t.PleNormKey!.Dev, t.PleNormQuery!.Dev, t.PleNormConv!.Dev,
                        _pfPleGated, _pfPleNormConv, m, hc, H, c.Eps);
                    K.Q4PleConvSiluAdd(_pfPleNormConv, _pfPleGated, t.PleConv1d!.Dev, _pleRing, _pfResHc,
                        IntPtr.Zero, m, _pleWrite, hcDim);
                    _pleWrite = (_pleWrite + m) % ((c.PleConvKernel - 1) * c.PleNgram);
                    K.Q4HcGroupedRmsNorm(_pfResHc, t.HcAttnNorm.Dev, _pfXn, m, hc, H, c.Eps);
                });
            }

            // HC Attn mix (cuBLAS Tensor-Core GEMMs)
            Q4ProfMark(ref pHc, () =>
            {
                K.F32ToF16(_pfXn, _pfX16, (long)m * hcDim);
                K.GemmBatched(t.HcAttnDownInject, _pfX16, _pfLoInject, m);
                K.Q4HcLoSilu(_pfLoInject, _pfLo, _pfInject, m, hcLr, hc, hcLr + hc);
                K.F32ToF16(_pfLo, _pfX16, (long)m * hcLr);
                K.GemmBatched(t.HcAttnUp, _pfX16, _pfHcGate, m);
                K.Q4HcPreGated(_pfXn, _pfHcGate, _pfMixed, m, hc, H);
                K.F32ToF16(_pfMixed, _pfX16, (long)m * H);
            });

            if (t.IsRecr)
            {
                Q4ProfMark(ref pGdn, () =>
                {
                    K.GemmBatched(t.Qkvz!, _pfX16, _pfQkvz, m);
                    K.Q4GdnSplitQkvz(_pfQkvz, _pfQkv, _pfZ, m, qkvDim, vDim);
                    K.ConvStep(_pfQkv, _convWT[l], _convRing[l], _pfConvOut, m, _convWrite[l], qkvDim);
                    _convWrite[l] = (_convWrite[l] + m) % (c.ConvKernel - 1);

                    K.GdnChunked(_pfConvOut, _pfQkN, _pfAb, _pfDecay, _pfBeta,
                        _pfGdnGamma, _pfGdnM, _pfGdnU, _pfGdnW,
                        _gdnAbW16[l], _pfX16, _pfZ, t.SsmA!.Dev, t.DtBias!.Dev, t.SsmNorm!.Dev,
                        _gdnState[l], _pfGated16,
                        m, H, qkDim, vDim, vDim, c.NumVHeads, c.NumKHeads, c.Eps,
                        sigGate: true, baOrder: true);

                    K.GemmBatched(t.SsmOut!, _pfGated16, _pfProj, m);
                });
            }
            else
            {
                Q4ProfMark(ref pQsa, () => RunQsaPrefill(l, t, pos, m, ropeHalf, topKPools, attnScale));
            }

            // Combine Attn + Norm for FFN
            Q4ProfMark(ref pExch, () =>
            {
                if (_tp != null)
                {
                    if (_pfArF16)
                    {
                        K.F32ToF16(_pfProj, _pfPartial16, (long)m * H);
                        IntPtr peer16 = Tp2ExchangeF16(m, H, out int arSlot);
                        K.Q4Tp2PfArHcCombineNorm(_pfResHc, _pfProj, peer16, _pfInject, t.HcFfnNorm.Dev, _pfXn, m, hc, H, c.Eps);
                        Tp2MarkReadDone(arSlot);
                    }
                    else
                    {
                        K.Q4F32ToQ80(_pfProj, _pfPartial16, (long)m * H);
                        IntPtr peerQ8 = Tp2ExchangeQ8(m, H, out int arSlot);
                        K.Q4Tp2PfArHcCombineNormQ8(_pfResHc, _pfProj, peerQ8, _pfInject, t.HcFfnNorm.Dev, _pfXn, m, hc, H, c.Eps);
                        Tp2MarkReadDone(arSlot);
                    }
                }
                else
                {
                    K.Q4HcCombine(_pfResHc, _pfProj, _pfInject, m, hc, H);
                    K.Q4HcGroupedRmsNorm(_pfResHc, t.HcFfnNorm.Dev, _pfXn, m, hc, H, c.Eps);
                }
            });

            // HC FFN mix
            Q4ProfMark(ref pHc, () =>
            {
                K.F32ToF16(_pfXn, _pfX16, (long)m * hcDim);
                K.GemmBatched(t.HcFfnDownInject, _pfX16, _pfLoInject, m);
                K.Q4HcLoSilu(_pfLoInject, _pfLo, _pfInject, m, hcLr, hc, hcLr + hc);
                K.F32ToF16(_pfLo, _pfX16, (long)m * hcLr);
                K.GemmBatched(t.HcFfnUp, _pfX16, _pfHcGate, m);
                K.Q4HcPreGated(_pfXn, _pfHcGate, _pfMixed, m, hc, H);
            });

            // Grouped MoE + Shared expert (RunMoePrefill updates _pMoeRt/_pMoeGu/_pMoeSh/_pMoeDn directly)
            RunMoePrefill(t, m);

            // Combine FFN + optional norm for next layer
            Q4ProfMark(ref pExch, () =>
            {
                bool hasNextNorm = l + 1 < _trunkLayers && !_lt[l + 1].HasPle;
                IntPtr nextNormW = hasNextNorm ? _lt[l + 1].HcAttnNorm.Dev : IntPtr.Zero;
                IntPtr nextXn = hasNextNorm ? _pfXn : IntPtr.Zero;

                if (_tp != null)
                {
                    if (_pfArF16)
                    {
                        K.F32ToF16(_pfProj, _pfPartial16, (long)m * H);
                        IntPtr peer16 = Tp2ExchangeF16(m, H, out int arSlot);
                        if (hasNextNorm)
                            K.Q4Tp2PfArHcCombineNorm(_pfResHc, _pfProj, peer16, _pfInject, nextNormW, nextXn, m, hc, H, c.Eps);
                        else
                            K.Q4Tp2PfArHcCombine(_pfResHc, _pfProj, peer16, _pfInject, m, hc, H);
                        Tp2MarkReadDone(arSlot);
                    }
                    else
                    {
                        K.Q4F32ToQ80(_pfProj, _pfPartial16, (long)m * H);
                        IntPtr peerQ8 = Tp2ExchangeQ8(m, H, out int arSlot);
                        if (hasNextNorm)
                            K.Q4Tp2PfArHcCombineNormQ8(_pfResHc, _pfProj, peerQ8, _pfInject, nextNormW, nextXn, m, hc, H, c.Eps);
                        else
                            K.Q4Tp2PfArHcCombineQ8(_pfResHc, _pfProj, peerQ8, _pfInject, m, hc, H);
                        Tp2MarkReadDone(arSlot);
                    }
                }
                else
                {
                    K.Q4HcCombine(_pfResHc, _pfProj, _pfInject, m, hc, H);
                    if (hasNextNorm)
                        K.Q4HcGroupedRmsNorm(_pfResHc, nextNormW, _pfXn, m, hc, H, c.Eps);
                }
            });
        }

        // Save _dPendingH (and compute final logits if last chunk) BEFORE RunMtpCatchupPrefill overwrites _pfResHc!
        if (isLastChunk)
        {
            Q4ProfMark(ref pHead, () =>
            {
                IntPtr lastResHc = Cuda.Ptr(_pfResHc, (long)(m - 1) * hcDim * 4);
                K.Q4HcGroupedRmsNorm(lastResHc, _outHcNorm.Dev, _xn, 1, hc, H, c.Eps);
                K.Q4QuantizeXBatch(_xn, _xqSeq, _xmeta, 1, hcDim);
                K.Q4Linear(_outHcDown, _xn, _xqSeq, _xmeta, _loInject, 1);
                K.Q4HcLoSilu(_loInject, _lo, IntPtr.Zero, 1, hcLr, hc, hcLr);
                K.Q4QuantizeXBatch(_lo, _xqSeq, _xmeta, 1, hcLr);
                K.Q4Linear(_outHcUp, _lo, _xqSeq, _xmeta, _hcGate, 1);
                K.Q4HcPreGated(_xn, _hcGate, _mixed, 1, hc, H);
                K.Q4QuantizeXBatch(_mixed, _xqSeq, _xmeta, 1, H);
                K.Q4Linear(_outWeight, _mixed, _xqSeq, _xmeta, _logits, 1);
            });
        }

        // MTP catch-up on blk.40 for this chunk before updating _dPendingH
        if (_hasMtp && MtpEnabled)
        {
            Q4ProfMark(ref pMtp, () =>
            {
                Cuda.DtoD(_pfMtpH, _dPendingH, (long)hcDim * 4);
                if (m > 1)
                    Cuda.DtoD(Cuda.Ptr(_pfMtpH, (long)hcDim * 4), _pfResHc, (long)(m - 1) * hcDim * 4);

                Cuda.DtoD(_dPendingH, Cuda.Ptr(_pfResHc, (long)(m - 1) * hcDim * 4), (long)hcDim * 4);
                _hasPendingH = true;

                RunMtpCatchupPrefill(pos, m, ropeHalf, topKPools, attnScale);
            });
        }
        else
        {
            Cuda.DtoD(_dPendingH, Cuda.Ptr(_pfResHc, (long)(m - 1) * hcDim * 4), (long)hcDim * 4);
            _hasPendingH = true;
        }

        pMoe = _pMoeRt + _pMoeGu + _pMoeSh + _pMoeDn;
        if (_q4Prof && (_tp == null || _tp.Rank == 0))
        {
            if (pos == 0)
            {
                var t0 = _lt[0];
                var t3 = _trunkLayers > 3 ? _lt[3] : t0;
                Console.Error.WriteLine($"[q4-types] hcDown={t0.HcAttnDownInject.Type}({t0.HcAttnDownInject.Rows}x{t0.HcAttnDownInject.Cols}) hcUp={t0.HcAttnUp.Type}({t0.HcAttnUp.Rows}x{t0.HcAttnUp.Cols}) moeRt={t0.MoeRouter.Type} moeG={t0.MoeGate.Type} moeD={t0.MoeDown.Type} shG={t0.ShGate.Type} qkvz={t0.Qkvz?.Type} ba={t0.Ba?.Type} idxQ={t3.IdxQProj?.Type} idxK={t3.IdxKProj?.Type} q={t3.Q?.Type} k={t3.K?.Type} v={t3.V?.Type} out={t3.AttnOut?.Type} outW={_outWeight.Type}");
            }
            Console.Error.WriteLine($"[q4-pf-prof m={m} pos={pos}] emb={pEmb:F1} ple={pPle:F1} hc={pHc:F1} gdn={pGdn:F1} qsa={pQsa:F1} moe={pMoe:F1}(rt={_pMoeRt:F1},gu={_pMoeGu:F1},sh={_pMoeSh:F1},dn={_pMoeDn:F1}) exch={pExch:F1} head={pHead:F1} mtp={pMtp:F1} sum={pEmb+pPle+pHc+pGdn+pQsa+pMoe+pExch+pHead+pMtp:F1} ms");
        }

        for (int i = 0; i < m; i++) _tokHistory.Add(ids[start + i]);
        Pos += m;
    }

    void RunQsaPrefill(int l, LayerT t, int posBase, int m, int ropeHalf, int topKPools, float attnScale)
    {
        var c = Cfg;
        // _pfX16 already holds f16(_pfMixed)
        K.GemmBatched(t.IdxKProj!, _pfX16, _pfIdxKRaw, m);
        K.Q4IdxKAppend(_pfIdxKRaw, _idxRawDevPages[l], posBase, m, c.IdxHeadDim);
        int bFirst = posBase >> 2;
        int bLast = ((posBase + m) >> 2) - 1;
        if (bLast >= bFirst)
            K.Q4IdxKPool(_idxRawDevPages[l], _idxPoolDevPages[l], t.IdxKNorm!.Dev, _freqs,
                bFirst, bLast, c.IdxHeadDim, ropeHalf, c.Eps);

        K.GemmBatched(t.IdxQProj!, _pfX16, _pfIdxQ, m);
        K.Q4IdxQNormRope(_pfIdxQ, t.IdxQNorm!.Dev, _freqs, posBase, m, c.IdxHeads, c.IdxHeadDim, ropeHalf, c.Eps);

        int nvMax = (posBase + m) >> 2;
        if (nvMax > topKPools)
        {
            EnsureIdxScores(m, nvMax);
            if (_idxTc && m >= 16)
                K.Q4LightningIdxScoreTc(_pfIdxQ, _idxPoolDevPages[l], _idxScores, posBase, m, nvMax, nvMax);
            else
                K.Q4LightningIdxScore(_pfIdxQ, _idxPoolDevPages[l], _idxScores, posBase, m, nvMax, nvMax);
            K.Q4IdxTopk512(_idxScores, _pfIdxTopPools, posBase, m, nvMax, topKPools);
        }

        K.GemmBatched(t.Q!, _pfX16, _pfQf, m);
        K.GemmBatched(t.K!, _pfX16, _pfK, m);
        K.GemmBatched(t.V!, _pfX16, _pfV, m);

        K.Q4QsaQkNormRope(_pfQf, _pfK, _pfQ, _pfQGate, t.QNorm!.Dev, t.KNorm!.Dev, _freqs,
            posBase, m, c.Heads, c.KvHeads, c.HeadDim, ropeHalf, c.Eps);
        K.KvAppendPaged(_pfK, _pfV, _kvDevPagesK[l], _kvDevPagesV[l], IntPtr.Zero, posBase, m, c.KvHeads, c.HeadDim);

        K.Q4QsaAttn(_pfQ, _pfQGate, _kvDevPagesK[l], _kvDevPagesV[l], _pfIdxTopPools, m <= MaxSmallM ? _fdPartial : IntPtr.Zero, _pfAttnOut,
            posBase, m, c.Heads, c.KvHeads, c.HeadDim, topKPools, attnScale);

        K.F32ToF16(_pfAttnOut, _pfX16, (long)m * c.Heads * c.HeadDim);
        K.GemmBatched(t.AttnOut!, _pfX16, _pfProj, m);
    }

    double _pMoeRt, _pMoeGu, _pMoeSh, _pMoeDn;

    static readonly bool _useTcMoe = Environment.GetEnvironmentVariable("T4_MOE_DP4A") != "1";

    void RunMoePrefill(LayerT t, int m)
    {
        var c = Cfg;
        bool tc = _useTcMoe && m >= 16 && (t.MoeGate.Type == GgmlType.IQ4_XS || t.MoeGate.Type == GgmlType.Q5_K)
                  && (t.MoeDown.Type == GgmlType.Q4_K || t.MoeDown.Type == GgmlType.Q5_K);

        Q4ProfMark(ref _pMoeRt, () =>
        {
            K.F32ToF16(_pfMixed, _pfX16, (long)m * c.Hidden);
            K.GemmBatched(t.MoeRouter, _pfX16, _pfMoeLogits, m);
            K.Q4MoeRouterTopk8(_pfMoeLogits, _pfMoeTopIdx, _pfMoeTopW, m, c.ExpertCount);
            K.Q4MoeGroupSort(_pfMoeTopIdx, _pfMoeTopW, _pfMoeExpOffsets, _pfMoeSortedTok, _pfMoeSortedSlot, _pfMoeSortedW, _pfMoeSlotToP,
                m, c.ExpertCount);
        });

        Q4ProfMark(ref _pMoeGu, () =>
        {
            if (tc)
            {
                K.Q4MoeGatherF16(_pfX16, _pfMoeSortedTok, _pfMoeTmp16, m * c.ExpertUsed, c.Hidden);
                K.Q4MoeTcGateUp(t.MoeGate, t.MoeUp, _pfMoeTmp16, _pfMoeExpOffsets, _pfMoeHidden);
            }
            else
            {
                K.Q4QuantizeXBatch(_pfMixed, _pfXqSeq, _pfXmeta, m, c.Hidden);
                K.Q4MoeGroupedGateUp(t.MoeGate, t.MoeUp, _pfXqSeq, _pfXmeta, _pfMoeExpOffsets, _pfMoeSortedTok, _pfMoeSortedSlot, _pfMoeHidden);
            }
        });

        Q4ProfMark(ref _pMoeSh, () =>
        {
            // Shared expert via cuBLAS Tensor-Core GEMMs (_pfX16 still holds f16(_pfMixed)!)
            K.GemmBatched(t.ShGateInp, _pfX16, _pfShGateLogit, m);
            K.GemmBatched(t.ShGate, _pfX16, _pfShGate, m);
            K.GemmBatched(t.ShUp, _pfX16, _pfShUp, m);
            K.Q4SiluMul(_pfShGate, _pfShUp, _pfShGate, (long)m * c.SharedFfn);
            K.F32ToF16(_pfShGate, _pfX16, (long)m * c.SharedFfn);
            K.GemmBatched(t.ShDown, _pfX16, _pfShOut, m);
        });

        Q4ProfMark(ref _pMoeDn, () =>
        {
            if (tc)
            {
                K.Q4MoeTcDown(t.MoeDown, _pfMoeHidden, _pfMoeExpOffsets, _pfMoeSortedW, _pfMoeTmp16);
                K.Q4MoeScatterAdd(_pfMoeTmp16, _pfMoeSlotToP, _pfShOut, _pfShGateLogit, _pfProj, m, c.Hidden);
            }
            else
            {
                // Grouped MoE Down -> _pfProj + add gated shared expert
                Cuda.Memset(_pfProj, 0, (long)m * c.Hidden * 4);
                K.Q4QuantizeXBatch(_pfMoeHidden, _pfXqSeq, _pfXmeta, m * c.ExpertUsed, c.ExpertFfn);
                K.Q4MoeGroupedDown(t.MoeDown, _pfXqSeq, _pfXmeta, _pfMoeExpOffsets, _pfMoeSortedTok, _pfMoeSortedSlot, _pfMoeSortedW, _pfProj);
                K.Q4AddShexpGated(_pfProj, _pfShOut, _pfShGateLogit, m, c.Hidden);
            }
        });
    }

    // ---- MTP (blk.40) helpers ----

    void RunMtpCatchupPrefill(int posBase, int m, int ropeHalf, int topKPools, float attnScale)
    {
        if (!_hasMtp || _mtp == null) return;
        var c = Cfg;
        int l = _trunkLayers;
        var t = _lt[l];
        int H = c.Hidden;
        int hc = c.HcCount;
        int hcDim = hc * H;
        int hcLr = c.HcLowRank;

        // Note: _pfEmb holds full tok_embd[0..m-1], _pfMtpH holds [0..m-1] shifted h
        K.Q4MtpEhPrep(_pfEmb, _pfMtpH, _mtp.Enorm.Dev, _mtp.Hnorm.Dev, _pfMtpEh, m, hc, H, c.Eps);
        K.F32ToF16(_pfMtpEh, _pfX16, (long)m * hc * 2 * H);
        K.GemmBatched(_mtp.EhProj, _pfX16, _pfResHc, m * hc);

        K.Q4HcGroupedRmsNorm(_pfResHc, t.HcAttnNorm.Dev, _pfXn, m, hc, H, c.Eps);
        K.F32ToF16(_pfXn, _pfX16, (long)m * hcDim);
        K.GemmBatched(t.HcAttnDownInject, _pfX16, _pfLoInject, m);
        K.Q4HcLoSilu(_pfLoInject, _pfLo, _pfInject, m, hcLr, hc, hcLr + hc);
        K.F32ToF16(_pfLo, _pfX16, (long)m * hcLr);
        K.GemmBatched(t.HcAttnUp, _pfX16, _pfHcGate, m);
        K.Q4HcPreGated(_pfXn, _pfHcGate, _pfMixed, m, hc, H);

        K.F32ToF16(_pfMixed, _pfX16, (long)m * H);
        RunQsaPrefill(l, t, posBase, m, ropeHalf, topKPools, attnScale);

        if (_tp != null)
        {
            if (_pfArF16)
            {
                K.F32ToF16(_pfProj, _pfPartial16, (long)m * H);
                IntPtr peer16 = Tp2ExchangeF16(m, H, out int arSlot);
                K.Q4Tp2PfArHcCombineNorm(_pfResHc, _pfProj, peer16, _pfInject, t.HcFfnNorm.Dev, _pfXn, m, hc, H, c.Eps);
                Tp2MarkReadDone(arSlot);
            }
            else
            {
                K.Q4F32ToQ80(_pfProj, _pfPartial16, (long)m * H);
                IntPtr peerQ8 = Tp2ExchangeQ8(m, H, out int arSlot);
                K.Q4Tp2PfArHcCombineNormQ8(_pfResHc, _pfProj, peerQ8, _pfInject, t.HcFfnNorm.Dev, _pfXn, m, hc, H, c.Eps);
                Tp2MarkReadDone(arSlot);
            }
        }
        else
        {
            K.Q4HcCombine(_pfResHc, _pfProj, _pfInject, m, hc, H);
            K.Q4HcGroupedRmsNorm(_pfResHc, t.HcFfnNorm.Dev, _pfXn, m, hc, H, c.Eps);
        }

        K.F32ToF16(_pfXn, _pfX16, (long)m * hcDim);
        K.GemmBatched(t.HcFfnDownInject, _pfX16, _pfLoInject, m);
        K.Q4HcLoSilu(_pfLoInject, _pfLo, _pfInject, m, hcLr, hc, hcLr + hc);
        K.F32ToF16(_pfLo, _pfX16, (long)m * hcLr);
        K.GemmBatched(t.HcFfnUp, _pfX16, _pfHcGate, m);
        K.Q4HcPreGated(_pfXn, _pfHcGate, _pfMixed, m, hc, H);

        RunMoePrefill(t, m);

        if (_tp != null)
        {
            if (_pfArF16)
            {
                K.F32ToF16(_pfProj, _pfPartial16, (long)m * H);
                IntPtr peer16 = Tp2ExchangeF16(m, H, out int arSlot);
                K.Q4Tp2PfArHcCombine(_pfResHc, _pfProj, peer16, _pfInject, m, hc, H);
                Tp2MarkReadDone(arSlot);
            }
            else
            {
                K.Q4F32ToQ80(_pfProj, _pfPartial16, (long)m * H);
                IntPtr peerQ8 = Tp2ExchangeQ8(m, H, out int arSlot);
                K.Q4Tp2PfArHcCombineQ8(_pfResHc, _pfProj, peerQ8, _pfInject, m, hc, H);
                Tp2MarkReadDone(arSlot);
            }
        }
        else
        {
            K.Q4HcCombine(_pfResHc, _pfProj, _pfInject, m, hc, H);
        }

        _mtpPos = posBase + m;
    }

    internal void RunMtpSmallBatch(int[] ids, int m, IntPtr hSrc, int posBase, bool computeLogits, bool argmaxLogits = false)
    {
        if (!_hasMtp || _mtp == null) return;
        EnsureKvPages(posBase + m);

        bool useGraph = Environment.GetEnvironmentVariable("T4_Q4_GRAPH") != "0" && !_q4Prof && !K.Prof
                     && ((m == 1 && computeLogits && argmaxLogits && (hSrc == _dPendingH || hSrc == _mtpOutH))
                         || (m >= 2 && m <= MaxSmallM && computeLogits && argmaxLogits && hSrc == _mtpH)
                         || (!computeLogits && m >= 1 && m <= MaxSmallM - 1 && (hSrc == _resHc || hSrc == _mtpH)));

        if (_tp != null)
        {
            _tp.Epoch++;
            Cuda.MemsetU32Async(_dArEpoch, _tp.Epoch);
        }

        UploadTokIdsAsync(ids, m);
        Cuda.MemsetU32Async(_dPos, (uint)posBase);

        if (useGraph)
        {
            if (computeLogits)
            {
                if (m == 1)
                {
                    ref IntPtr g = ref (hSrc == _dPendingH ? ref _mtpDraftGraph0 : ref _mtpDraftGraphN);
                    if (g == IntPtr.Zero)
                    {
                        Cuda.Sync();
                        Cuda.BeginCapture();
                        EmitMtpSmallBatchKernels(m, hSrc, posBase, computeLogits: true, argmaxLogits: true, useDevicePos: true);
                        g = Cuda.EndCaptureInstantiate();
                    }
                    Cuda.LaunchGraph(g);
                }
                else
                {
                    ref IntPtr g = ref _mtpFusedDraftGraphs[m - 2];
                    if (g == IntPtr.Zero)
                    {
                        Cuda.Sync();
                        Cuda.BeginCapture();
                        EmitMtpSmallBatchKernels(m, _mtpH, posBase, computeLogits: true, argmaxLogits: true, useDevicePos: true);
                        g = Cuda.EndCaptureInstantiate();
                    }
                    Cuda.LaunchGraph(g);
                }
            }
            else if (hSrc == _resHc)
            {
                ref IntPtr g = ref _mtpCatchupGraphs[m - 1];
                if (g == IntPtr.Zero)
                {
                    Cuda.Sync();
                    Cuda.BeginCapture();
                    EmitMtpSmallBatchKernels(m, hSrc, posBase, computeLogits: false, argmaxLogits: false, useDevicePos: true);
                    g = Cuda.EndCaptureInstantiate();
                }
                Cuda.LaunchGraph(g);
            }
            else
            {
                EmitMtpSmallBatchKernels(m, hSrc, posBase, computeLogits: false, argmaxLogits: false, useDevicePos: false);
            }
        }
        else
        {
            EmitMtpSmallBatchKernels(m, hSrc, posBase, computeLogits, argmaxLogits, useDevicePos: false);
        }

        _mtpPos = posBase + m;
    }

    void EmitMtpSmallBatchKernels(int m, IntPtr hSrc, int posBase, bool computeLogits, bool argmaxLogits, bool useDevicePos)
    {
        var c = Cfg;
        int l = _trunkLayers;
        var t = _lt[l];
        int H = c.Hidden;
        int hc = c.HcCount;
        int hcDim = hc * H;
        int hcLr = c.HcLowRank;
        int ropeHalf = c.RopeDim / 2;
        int topKPools = c.IdxTopK / Math.Max(1, c.IdxKpool);
        float attnScale = 1.0f / (float)Math.Sqrt(c.HeadDim);
        int vocabOff = _tp != null ? _tp.VocabOffset : 0;
        IntPtr dPos = useDevicePos ? _dPos : IntPtr.Zero;

        K.Q4EmbedQ5KHc(_tokIds, _emb, _embBuf, IntPtr.Zero, H, vocabOff, hc, m);
        if (_tp != null)
        {
            K.Q4Tp2ArF32(_embBuf, _embBuf, _tp.HostBuf0, _tp.HostBuf1, _tp.Seq0, _tp.Seq1, _dArEpoch, _tp.Rank, 0, (long)m * H);
        }

        K.Q4MtpEhPrep(_embBuf, hSrc, _mtp!.Enorm.Dev, _mtp.Hnorm.Dev, _mtpEh, m, hc, H, c.Eps);
        K.Q4QuantizeXBatch(_mtpEh, _xqSeq, _xmeta, m * hc, 2 * H);
        K.Q4Linear(_mtp.EhProj, _mtpEh, _xqSeq, _xmeta, _resHc, m * hc);

        K.Q4HcGroupedRmsNorm(_resHc, t.HcAttnNorm.Dev, _xn, m, hc, H, c.Eps, _xqSeq, _xmeta);
        RunHcMixSmallBatch(t.HcAttnDownInject, t.HcAttnUp, _xn, _inject, m, hcLr, hc, H, hcLr + hc, quantizeMixed: true);

        RunQsaSmallBatch(l, t, posBase, m, ropeHalf, topKPools, attnScale, dPos);

        if (_tp != null)
        {
            K.Q4Tp2ArHcCombineNorm(_proj, _resHc, _inject, t.HcFfnNorm.Dev, _xn,
                _tp.HostBuf0, _tp.HostBuf1, _tp.Seq0, _tp.Seq1, _dArEpoch, _tp.Rank, 1, m, hc, H, c.Eps, _xqSeq, _xmeta, _tp.UseP2p);
        }
        else
        {
            K.Q4HcCombine(_resHc, _proj, _inject, m, hc, H);
            K.Q4HcGroupedRmsNorm(_resHc, t.HcFfnNorm.Dev, _xn, m, hc, H, c.Eps, _xqSeq, _xmeta);
        }

        RunHcMixSmallBatch(t.HcFfnDownInject, t.HcFfnUp, _xn, _inject, m, hcLr, hc, H, hcLr + hc);

        RunMoeSmallBatch(t, m);

        IntPtr nextNormW = computeLogits ? _mtp.HcHeadNorm.Dev : IntPtr.Zero;
        IntPtr nextXn = computeLogits ? _xn : IntPtr.Zero;
        IntPtr nextXq = (computeLogits && m == 1) ? _xqSeq : IntPtr.Zero;
        IntPtr nextXm = (computeLogits && m == 1) ? _xmeta : IntPtr.Zero;
        if (_tp != null)
        {
            K.Q4Tp2ArHcCombineNorm(_proj, _resHc, _inject, nextNormW, nextXn,
                _tp.HostBuf0, _tp.HostBuf1, _tp.Seq0, _tp.Seq1, _dArEpoch, _tp.Rank, 2, m, hc, H, c.Eps, nextXq, nextXm, _tp.UseP2p);
        }
        else
        {
            K.Q4HcCombine(_resHc, _proj, _inject, m, hc, H);
            if (computeLogits)
                K.Q4HcGroupedRmsNorm(_resHc, nextNormW, _xn, m, hc, H, c.Eps, _xqSeq, _xmeta);
        }

        if (computeLogits)
        {
            Cuda.DtoDAsync(_mtpOutH, Cuda.Ptr(_resHc, (long)(m - 1) * hcDim * 4), (long)hcDim * 4);
            IntPtr lastXn = Cuda.Ptr(_xn, (long)(m - 1) * hcDim * 4);
            if (m > 1)
                K.Q4QuantizeXBatch(lastXn, _xqSeq, _xmeta, 1, hcDim);
            RunHcMixSmallBatch(_mtp.HcHeadDown, _mtp.HcHeadUp, lastXn, IntPtr.Zero, 1, hcLr, hc, H, hcLr, quantizeMixed: true);
            if (_draftOutPQ != IntPtr.Zero && argmaxLogits && _draftFuseArgmax)
            {
                K.Q4GemvQ40_2PArgmaxM1(_draftOutPQ, _draftOutPSC, _xqSeq, _xmeta, _mtpLogits, _argmaxPairs, _outWeight.Rows, _outWeight.Cols);
            }
            else
            {
                if (_draftOutPQ != IntPtr.Zero)
                    K.Q4GemvQ40_2PM1(_draftOutPQ, _draftOutPSC, _xqSeq, _xmeta, _mtpLogits, _outWeight.Rows, _outWeight.Cols);
                else
                    K.Q4Linear(_outWeight, _mixed, _xqSeq, _xmeta, _mtpLogits, 1);
                if (argmaxLogits)
                    K.Q4ArgmaxBatch(_mtpLogits, Cfg.Vocab, 1, _argmaxPairs);
            }
        }
    }

    internal void EnsureMtpSyncedBeforeDraft(int posTarget)
    {
        // If deferred catchup is pending from the previous step, it will be fused into Draft step 0!
        if (_mtpDeferredCount > 0 && _mtpPos + _mtpDeferredCount == posTarget) return;
        if (_mtpDeferredCount > 0) FlushDeferredMtpCatchup();
        // If ForwardToken was called outside MTP, _mtpPos might lag by 1 or more;
        // in normal Prefill -> SpeculativeStepGreedy flow, _mtpPos == Pos!
        if (_mtpPos == posTarget) return;
        // Fallback if called right after ForwardToken(id):
        if (_mtpPos == posTarget - 1 && _tokHistory.Count >= posTarget)
        {
            int tok = _tokHistory[posTarget - 1];
            RunMtpSmallBatch(new[] { tok }, 1, _dPendingH, _mtpPos, computeLogits: false);
        }
    }

    internal (float val, int id, float val2) MtpDraftStepLocal(int tok, int pos, bool usePendingH)
    {
        if (usePendingH && _mtpDeferredCount > 0)
        {
            int cnt = _mtpDeferredCount;
            _mtpDeferredCount = 0;
            int m = cnt + 1;
            var ids = new int[m];
            for (int i = 0; i < cnt; i++) ids[i] = _mtpDeferredIds[i];
            ids[cnt] = tok;
            RunMtpSmallBatch(ids, m, _mtpH, pos - cnt, computeLogits: true, argmaxLogits: true);
        }
        else
        {
            IntPtr hSrc = usePendingH ? _dPendingH : _mtpOutH;
            RunMtpSmallBatch(new[] { tok }, 1, hSrc, pos, computeLogits: true, argmaxLogits: true);
        }
        Cuda.DtoH(_argmaxPairs, _argmaxPairsHost, 3);
        return (BitConverter.Int32BitsToSingle(_argmaxPairsHost[1]), _argmaxPairsHost[0], BitConverter.Int32BitsToSingle(_argmaxPairsHost[2]));
    }

    internal void RollbackTrunkAndSyncMtp(int oldPos, int[] batchIds, int nKept, int pleWriteBefore, int[] convWriteBefore)
    {
        var c = Cfg;
        int m = batchIds.Length;
        int hcDim = c.HcCount * c.Hidden;

        if (nKept < m)
        {
            int snapIdx = nKept - 1;
            K.Q4RollbackStates(_rbDstPtrs, _rbSrcBasePtrs, _rbSizesBytes, snapIdx, _rbCount);
            if (_pleRing != IntPtr.Zero)
            {
                int pleHist = (c.PleConvKernel - 1) * c.PleNgram;
                _pleWrite = (pleWriteBefore + nKept) % pleHist;
            }
            for (int l = 0; l < _trunkLayers; l++)
            {
                if (!_lt[l].IsRecr) continue;
                _convWrite[l] = (convWriteBefore[l] + nKept) % (c.ConvKernel - 1);
            }
            _tokHistory.RemoveRange(oldPos + nKept, m - nKept);
            Pos = oldPos + nKept;
        }

        // Save trunk h_tgt[nKept - 1] -> _dPendingH asynchronously
        Cuda.DtoDAsync(_dPendingH, Cuda.Ptr(_resHc, (long)(nKept - 1) * hcDim * 4), (long)hcDim * 4);
        _hasPendingH = true;

        // Defer MTP blk.40 catchup for accepted drafts (d_0 .. d_{accepted-1}) to fuse with next Draft step 0!
        // Copy trunk h_tgt[0 .. accepted] (accepted + 1 vectors) -> _mtpH in one async DtoD!
        int accepted = nKept - 1;
        if (accepted > 0)
        {
            Cuda.DtoDAsync(_mtpH, _resHc, (long)nKept * hcDim * 4);
            for (int i = 0; i < accepted; i++) _mtpDeferredIds[i] = batchIds[1 + i];
            _mtpDeferredCount = accepted;
            _mtpPos = oldPos + 1;
        }
        else
        {
            _mtpDeferredCount = 0;
            _mtpPos = oldPos + 1;
        }

        // Point _lastLogitRow to the verified token's row so we skip copying _logits synchronously!
        _lastLogitRow = nKept - 1;
    }

    internal int CapturePleWrite() => _pleWrite;
    internal int[] CaptureConvWrites()
    {
        var cw = new int[_trunkLayers];
        Array.Copy(_convWrite, cw, _trunkLayers);
        return cw;
    }

    public int[] SpeculativeStepGreedy(int curTok, int maxDraft, int eos0, int eos1 = -1)
    {
        if (!_hasMtp || !MtpEnabled || maxDraft <= 0)
        {
            ForwardToken(curTok);
            int next = GreedyNext();
            return new[] { next };
        }
        maxDraft = Math.Min(maxDraft, MaxSmallM - 1);

        int oldPos = Pos;
        EnsureMtpSyncedBeforeDraft(oldPos);

        var drafts = new List<int>(maxDraft);
        int tok = curTok;
        for (int i = 0; i < maxDraft; i++)
        {
            var (_, d, _) = MtpDraftStepLocal(tok, oldPos + i, usePendingH: i == 0);
            drafts.Add(d);
            if (d == eos0 || (eos1 >= 0 && d == eos1)) break;
            tok = d;
        }
        LastDraftCount = drafts.Count;

        int m = 1 + drafts.Count;
        var batch = new int[m];
        batch[0] = curTok;
        for (int i = 0; i < drafts.Count; i++) batch[1 + i] = drafts[i];

        int pleBefore = _pleWrite;
        var convBefore = CaptureConvWrites();

        ForwardSmallBatch(batch, m, precomputedPle: null, saveSnaps: true);

        var vals = new float[m];
        var tids = new int[m];
        ReadBatchedArgmax(m, vals, tids);
        int accepted = 0;
        int nextTok = 0;
        for (int i = 0; i < m; i++)
        {
            int tTok = tids[i];
            if (i < drafts.Count && tTok == drafts[i])
            {
                accepted++;
            }
            else
            {
                nextTok = tTok;
                break;
            }
        }
        LastAcceptedCount = accepted;

        int nKept = 1 + accepted;
        RollbackTrunkAndSyncMtp(oldPos, batch, nKept, pleBefore, convBefore);

        var res = new int[accepted + 1];
        for (int i = 0; i < accepted; i++) res[i] = drafts[i];
        res[accepted] = nextTok;
        return res;
    }

    // ---- Argmax / Logits ----

    internal void ReadBatchedArgmax(int m, float[] vals, int[] ids)
    {
        Cuda.DtoH(_argmaxPairs, _argmaxPairsHost, m * 3);
        for (int i = 0; i < m; i++)
        {
            ids[i] = _argmaxPairsHost[i * 3 + 0];
            vals[i] = BitConverter.Int32BitsToSingle(_argmaxPairsHost[i * 3 + 1]);
        }
    }

    internal (float val, int id) GreedyLocalRow(int row)
    {
        IntPtr src = Cuda.Ptr(_logits, (long)row * Cfg.Vocab * 4);
        K.Q4ArgmaxBatch(src, Cfg.Vocab, 1, _argmaxPairs);
        Cuda.DtoH(_argmaxPairs, _argmaxPairsHost, 3);
        return (BitConverter.Int32BitsToSingle(_argmaxPairsHost[1]), _argmaxPairsHost[0]);
    }

    internal (float val, int id) GreedyLocalLast() => GreedyLocalRow(_lastLogitRow);

    public int GreedyNext() => GreedyLocalRow(_lastLogitRow).id;

    public float[] GetLogits()
    {
        var a = new float[Cfg.Vocab];
        GetLogits(a);
        return a;
    }

    public void GetLogits(float[] dst) => GetLogits(dst, 0);

    internal void GetLogits(float[] dst, int dstOffset)
    {
        IntPtr src = Cuda.Ptr(_logits, (long)_lastLogitRow * Cfg.Vocab * 4);
        Cuda.DtoH(src, dst, dstOffset, Cfg.Vocab);
    }

    public (float val, int id)[] TopK(int n)
    {
        var l = GetLogits();
        var idx = Enumerable.Range(0, l.Length).OrderByDescending(i => l[i]).Take(n).ToArray();
        return idx.Select(i => (l[i], i)).ToArray();
    }

    // ---- Snapshot / Restore ----

    public sealed class Qwen4Snapshot
    {
        public int Pos;
        public int MtpPos;
        public bool HasPendingH;
        public int[] TokHistory = Array.Empty<int>();
        public int PleWrite;
        public byte[]? PleRing;
        public int[] ConvWrite = Array.Empty<int>();
        public byte[][] ConvRings = Array.Empty<byte[]>();
        public byte[][] GdnStates = Array.Empty<byte[]>();
        public int KvPages;
        public int PoolPages;
        public byte[][][] KvPagesK = Array.Empty<byte[][]>();
        public byte[][][] KvPagesV = Array.Empty<byte[][]>();
        public byte[][][] IdxRawPages = Array.Empty<byte[][]>();
        public byte[][][] IdxPoolPages = Array.Empty<byte[][]>();
        public byte[] PendingH = Array.Empty<byte>();
        public float[]? Logits;
    }

    public object CaptureSnapshotObj(int[] tokens, bool includeLogits = true) => CaptureSnapshot(includeLogits);
    public void RestoreSnapshotObj(object snapshot) => RestoreSnapshot((Qwen4Snapshot)snapshot);

    internal Qwen4Snapshot CaptureSnapshot(bool includeLogits = true)
    {
        if (_mtpDeferredCount > 0) FlushDeferredMtpCatchup();
        Cuda.Sync();
        var c = Cfg;
        int L = _lt.Length;
        int qkvDim = 2 * c.NumKHeads * c.HeadKDim + c.NumVHeads * c.HeadVDim;
        long hcBytes = (long)c.HcCount * c.Hidden * 4;

        int kvPages = (Pos + KvPageSize - 1) / KvPageSize;
        int kpool = Math.Max(1, c.IdxKpool);
        int pools = (Pos + kpool - 1) / kpool;
        int poolPages = pools > 0 ? (pools + IdxPoolPageSize - 1) / IdxPoolPageSize : 0;

        long kvBytes = (long)c.KvHeads * KvPageSize * c.HeadDim * 2;
        long rawBytes = (long)IdxRawPageSize * c.IdxHeadDim * 2;
        long poolBytes = (long)IdxPoolPageSize * c.IdxHeadDim * 2;

        byte[]? pleRing = null;
        if (_pleRing != IntPtr.Zero)
        {
            long prb = (long)(c.PleConvKernel - 1) * c.PleNgram * hcBytes;
            pleRing = new byte[prb];
            Cuda.DtoH(pleRing, _pleRing);
        }

        var s = new Qwen4Snapshot
        {
            Pos = Pos,
            MtpPos = _mtpPos,
            HasPendingH = _hasPendingH,
            TokHistory = _tokHistory.ToArray(),
            PleWrite = _pleWrite,
            PleRing = pleRing,
            ConvWrite = (int[])_convWrite.Clone(),
            ConvRings = new byte[L][],
            GdnStates = new byte[L][],
            KvPages = kvPages,
            PoolPages = poolPages,
            KvPagesK = new byte[L][][],
            KvPagesV = new byte[L][][],
            IdxRawPages = new byte[L][][],
            IdxPoolPages = new byte[L][][],
            PendingH = new byte[hcBytes],
            Logits = includeLogits ? GetLogits() : null,
        };

        Cuda.DtoH(s.PendingH, _dPendingH);

        for (int l = 0; l < L; l++)
        {
            if (_lt[l].IsRecr)
            {
                s.ConvRings[l] = new byte[(c.ConvKernel - 1) * qkvDim * 4];
                s.GdnStates[l] = new byte[(long)c.NumVHeads * c.HeadKDim * c.HeadVDim * 4];
                Cuda.DtoH(s.ConvRings[l], _convRing[l]);
                Cuda.DtoH(s.GdnStates[l], _gdnState[l]);
            }
            else
            {
                s.KvPagesK[l] = new byte[kvPages][];
                s.KvPagesV[l] = new byte[kvPages][];
                s.IdxRawPages[l] = new byte[kvPages][];
                s.IdxPoolPages[l] = new byte[poolPages][];
                for (int p = 0; p < kvPages; p++)
                {
                    s.KvPagesK[l][p] = new byte[kvBytes];
                    s.KvPagesV[l][p] = new byte[kvBytes];
                    s.IdxRawPages[l][p] = new byte[rawBytes];
                    Cuda.DtoH(s.KvPagesK[l][p], (IntPtr)(long)_kvHostPagesK[l][p]);
                    Cuda.DtoH(s.KvPagesV[l][p], (IntPtr)(long)_kvHostPagesV[l][p]);
                    Cuda.DtoH(s.IdxRawPages[l][p], (IntPtr)(long)_idxRawHostPages[l][p]);
                }
                for (int p = 0; p < poolPages; p++)
                {
                    s.IdxPoolPages[l][p] = new byte[poolBytes];
                    Cuda.DtoH(s.IdxPoolPages[l][p], (IntPtr)(long)_idxPoolHostPages[l][p]);
                }
            }
        }
        return s;
    }

    internal void RestoreSnapshot(Qwen4Snapshot s)
    {
        EnsureKvPages(Math.Max(1, s.Pos));
        Pos = s.Pos;
        _mtpPos = s.MtpPos;
        _hasPendingH = s.HasPendingH;
        _mtpDeferredCount = 0;
        _lastLogitRow = 0;
        _tokHistory.Clear();
        _tokHistory.AddRange(s.TokHistory);
        _pleWrite = s.PleWrite;
        if (_pleRing != IntPtr.Zero && s.PleRing != null)
            Cuda.HtoD(_pleRing, s.PleRing);

        Cuda.HtoD(_dPendingH, s.PendingH);

        for (int l = 0; l < _lt.Length; l++)
        {
            _convWrite[l] = s.ConvWrite[l];
            if (_lt[l].IsRecr)
            {
                Cuda.HtoD(_convRing[l], s.ConvRings[l]);
                Cuda.HtoD(_gdnState[l], s.GdnStates[l]);
            }
            else
            {
                for (int p = 0; p < s.KvPages; p++)
                {
                    Cuda.HtoD((IntPtr)(long)_kvHostPagesK[l][p], s.KvPagesK[l][p]);
                    Cuda.HtoD((IntPtr)(long)_kvHostPagesV[l][p], s.KvPagesV[l][p]);
                    Cuda.HtoD((IntPtr)(long)_idxRawHostPages[l][p], s.IdxRawPages[l][p]);
                }
                for (int p = 0; p < s.PoolPages; p++)
                    Cuda.HtoD((IntPtr)(long)_idxPoolHostPages[l][p], s.IdxPoolPages[l][p]);
            }
        }

        if (s.Logits != null)
            Cuda.HtoD(_logits, s.Logits, 0, Cfg.Vocab);
        Cuda.Sync();
    }

    public void Dispose()
    {
        Cuda.BindContext();
        for (int i = 0; i < MaxSmallM; i++)
            for (int j = 0; j < 2; j++)
            {
                Cuda.DestroyGraphExec(_fwdGraphs[i, j]);
                _fwdGraphs[i, j] = IntPtr.Zero;
            }
        Cuda.DestroyGraphExec(_mtpDraftGraph0); _mtpDraftGraph0 = IntPtr.Zero;
        Cuda.DestroyGraphExec(_mtpDraftGraphN); _mtpDraftGraphN = IntPtr.Zero;
        for (int i = 0; i < MaxSmallM - 1; i++)
        {
            Cuda.DestroyGraphExec(_mtpFusedDraftGraphs[i]);
            _mtpFusedDraftGraphs[i] = IntPtr.Zero;
            Cuda.DestroyGraphExec(_mtpCatchupGraphs[i]);
            _mtpCatchupGraphs[i] = IntPtr.Zero;
        }
        if (_pinnedSmallHost != IntPtr.Zero) Cuda.FreeHostPinned(_pinnedSmallHost);
        foreach (var p in _pfBufs) Cuda.Free(p);
        _pfBufs.Clear();
        if (_idxScores != IntPtr.Zero) Cuda.Free(_idxScores);
        for (int l = 0; l < _lt.Length; l++)
        {
            if (_lt[l].IsRecr) continue;
            for (int p = 0; p < _kvAllocatedPages; p++)
            {
                Cuda.Free((IntPtr)(long)_kvHostPagesK[l][p]);
                Cuda.Free((IntPtr)(long)_kvHostPagesV[l][p]);
                Cuda.Free((IntPtr)(long)_idxRawHostPages[l][p]);
            }
            for (int p = 0; p < _idxPoolAllocatedPages; p++)
                Cuda.Free((IntPtr)(long)_idxPoolHostPages[l][p]);
        }
        foreach (var p in _ownedAllocs) Cuda.Free(p);
        _ownedAllocs.Clear();
    }
}
