#nullable enable
using System.Runtime.InteropServices;
using T4Engine.Native;

namespace T4Engine.Inference;

/// <summary>
/// Dual-GPU TP=2 orchestrator for <see cref="Qwen4Engine"/> (qwen4exp), with shared host-RAM PLE table
/// and built-in NextN MTP (blk.40) speculative drafting &amp; 4-token verification.
/// </summary>
public sealed class Tp2Qwen4Engine : IInferenceEngine, IMtpEngine
{
    public EngineConfig Cfg { get; }
    public int MaxSeq { get; }
    public int Pos => _engines[0].Pos;
    public bool Prof
    {
        get => _engines[0].Prof;
        set { _engines[0].Prof = value; _engines[1].Prof = value; }
    }

    public bool HasMtp => _engines[0].HasMtp;
    public bool MtpEnabled
    {
        get => _engines[0].MtpEnabled;
        set { _engines[0].MtpEnabled = value; _engines[1].MtpEnabled = value; }
    }
    public int LastDraftCount { get; private set; }
    public int LastAcceptedCount { get; private set; }

    readonly Cuda[] _cudas = new Cuda[2];
    readonly Qwen4Engine[] _engines = new Qwen4Engine[2];
    readonly Tp2Peer[] _peers = new Tp2Peer[2];
    readonly HostPleTable? _pleTable;
    readonly IntPtr _pinnedHost;
    readonly IntPtr _p2pSeq0, _p2pSeq1, _p2pBuf0, _p2pBuf1;
    readonly bool _useP2p;
    readonly Barrier _syncBarrier = new(2);

    readonly Thread[] _threads = new Thread[2];
    readonly ManualResetEventSlim[] _go = { new(false), new(false) };
    readonly ManualResetEventSlim[] _done = { new(false), new(false) };
    volatile Action<int>? _work;
    readonly Exception?[] _workErr = new Exception?[2];
    volatile bool _stop;

    public Tp2Qwen4Engine(
        Cuda cuda0, Cuda cuda1,
        GpuKernels k0, GpuKernels k1,
        WeightStore ws0, WeightStore ws1,
        EngineConfig fullCfg, int maxSeq,
        HostPleTable? pleTable)
    {
        Cfg = fullCfg;
        MaxSeq = maxSeq;
        _pleTable = pleTable;
        _cudas[0] = cuda0;
        _cudas[1] = cuda1;

        const int maxSlots = 96;
        long seqRegionBytes = maxSlots * 256L;
        long hbBytes = (long)maxSlots * Qwen4Engine.MaxSmallM * fullCfg.Hidden * 4L; // supports m <= 6 P2P/UVA F32 AllReduce
        long pfBytes = 4096L * fullCfg.Hidden * 2L;
        long totalPinned = seqRegionBytes + 2 * hbBytes + 4 * pfBytes;

        cuda0.BindContext();
        _pinnedHost = cuda0.AllocHostPinned(totalPinned, deviceMap: true);
        unsafe { NativeMemory.Clear((void*)_pinnedHost, (nuint)totalPinned); }

        IntPtr d0 = cuda0.HostGetDevicePointer(_pinnedHost);
        cuda1.BindContext();
        IntPtr d1 = cuda1.HostGetDevicePointer(_pinnedHost);
        if (d0 != d1)
            throw new InvalidOperationException($"UVA mismatch between GPUs: d0={d0.ToInt64():X} d1={d1.ToInt64():X}");

        cuda0.BindContext();
        var evW0 = new[] { cuda0.CreateEvent(), cuda0.CreateEvent() };
        var evR0 = new[] { cuda0.CreateEvent(), cuda0.CreateEvent() };
        cuda1.BindContext();
        var evW1 = new[] { cuda1.CreateEvent(), cuda1.CreateEvent() };
        var evR1 = new[] { cuda1.CreateEvent(), cuda1.CreateEvent() };

        long offSeq0 = 0;
        long offSeq1 = 128;
        long offHb0 = seqRegionBytes;
        long offHb1 = offHb0 + hbBytes;
        long offPf0A = offHb1 + hbBytes;
        long offPf0B = offPf0A + pfBytes;
        long offPf1A = offPf0B + pfBytes;
        long offPf1B = offPf1A + pfBytes;

        IntPtr arSeq0 = Cuda.Ptr(d0, offSeq0);
        IntPtr arSeq1 = Cuda.Ptr(d0, offSeq1);
        IntPtr arBuf0 = Cuda.Ptr(d0, offHb0);
        IntPtr arBuf1 = Cuda.Ptr(d0, offHb1);

        // When hardware P2P is available (e.g. PCIe PHB/PIX/NVLink), use Direct GPU-to-GPU Push:
        // GPU 0 pushes directly into GPU 1's VRAM (_p2pBuf1/_p2pSeq1) and polls/reads its own local VRAM (_p2pBuf0/_p2pSeq0).
        // Eliminates PCIe read-polling and host RAM roundtrips on all 93 AllReduces per MTP step!
        bool wantP2p = Environment.GetEnvironmentVariable("T4_TP2_P2P") != "0";
        if (wantP2p && cuda0.CanAccessPeer(cuda1) && cuda1.CanAccessPeer(cuda0))
        {
            cuda0.EnablePeerAccess(cuda1);
            cuda1.EnablePeerAccess(cuda0);

            cuda0.BindContext();
            _p2pSeq0 = cuda0.Alloc(seqRegionBytes);
            _p2pBuf0 = cuda0.Alloc(hbBytes);
            cuda0.Memset(_p2pSeq0, 0, seqRegionBytes);
            cuda0.Memset(_p2pBuf0, 0, hbBytes);

            cuda1.BindContext();
            _p2pSeq1 = cuda1.Alloc(seqRegionBytes);
            _p2pBuf1 = cuda1.Alloc(hbBytes);
            cuda1.Memset(_p2pSeq1, 0, seqRegionBytes);
            cuda1.Memset(_p2pBuf1, 0, hbBytes);

            // Swap destination pointers so myBuf/mySeq -> peer VRAM (posted write), peerBuf/peerSeq -> OWN local VRAM (local read/spin!)
            arSeq0 = _p2pSeq1;
            arSeq1 = _p2pSeq0;
            arBuf0 = _p2pBuf1;
            arBuf1 = _p2pBuf0;
            _useP2p = true;
            Console.Error.WriteLine($"[tp=2] P2P direct GPU-to-GPU Push AllReduce enabled ({hbBytes / 1024.0:F0} KB/GPU inbox)");
        }

        int localVocab = ws0.Get("token_embd.weight").Rows;
        fullCfg.Vocab = localVocab + ws1.Get("token_embd.weight").Rows;

        for (int r = 0; r < 2; r++)
        {
            _peers[r] = new Tp2Peer
            {
                Rank = r,
                VocabOffset = r * localVocab,
                Seq0 = arSeq0,
                Seq1 = arSeq1,
                HostBuf0 = arBuf0,
                HostBuf1 = arBuf1,
                PfDev0 = new[] { Cuda.Ptr(d0, offPf0A), Cuda.Ptr(d0, offPf0B) },
                PfDev1 = new[] { Cuda.Ptr(d0, offPf1A), Cuda.Ptr(d0, offPf1B) },
                PfCpuHost0 = new[] { Cuda.Ptr(_pinnedHost, offPf0A), Cuda.Ptr(_pinnedHost, offPf0B) },
                PfCpuHost1 = new[] { Cuda.Ptr(_pinnedHost, offPf1A), Cuda.Ptr(_pinnedHost, offPf1B) },
                EvWrite0 = evW0,
                EvWrite1 = evW1,
                EvRead0 = evR0,
                EvRead1 = evR1,
                SyncBarrier = _syncBarrier,
                UseP2p = _useP2p,
            };
        }

        EngineConfig ShardCfg(EngineConfig f, WeightStore ws) => new()
        {
            Architecture = f.Architecture,
            Layers = f.Layers,
            TrunkLayers = f.TrunkLayers,
            NextnLayers = f.NextnLayers,
            Hidden = f.Hidden,
            Ffn = f.SharedFfn / 2,
            Heads = f.Heads / 2,
            KvHeads = f.KvHeads / 2,
            HeadDim = f.HeadDim,
            RopeDim = f.RopeDim,
            RopeBase = f.RopeBase,
            Eps = f.Eps,
            Vocab = ws.Get("token_embd.weight").Rows,
            Eos = f.Eos,
            FullAttnInterval = f.FullAttnInterval,
            NumVHeads = f.NumVHeads / 2,
            NumKHeads = f.NumKHeads / 2,
            HeadKDim = f.HeadKDim,
            HeadVDim = f.HeadVDim,
            ConvKernel = f.ConvKernel,
            HcCount = f.HcCount,
            HcLowRank = f.HcLowRank,
            ExpertCount = f.ExpertCount,
            ExpertUsed = f.ExpertUsed,
            ExpertFfn = f.ExpertFfn / 2,
            SharedFfn = f.SharedFfn / 2,
            ExpertWeightsScale = f.ExpertWeightsScale,
            IdxHeads = f.IdxHeads,
            IdxHeadDim = f.IdxHeadDim,
            IdxTopK = f.IdxTopK,
            IdxKpool = f.IdxKpool,
            PleLayer = f.PleLayer,
            PleHeadDim = f.PleHeadDim,
            PleHeads = f.PleHeads,
            PleConvKernel = f.PleConvKernel,
            PleNgram = f.PleNgram,
            IsRecurrentLayer = f.IsRecurrentLayer,
        };

        _engines[0] = new Qwen4Engine(cuda0, k0, ws0, ShardCfg(fullCfg, ws0), maxSeq, pleTable, _peers[0]);
        _engines[1] = new Qwen4Engine(cuda1, k1, ws1, ShardCfg(fullCfg, ws1), maxSeq, pleTable, _peers[1]);

        for (int r = 0; r < 2; r++)
        {
            int rank = r;
            _threads[r] = new Thread(() => WorkerLoop(rank))
            {
                IsBackground = true,
                Name = $"t4-tp2-qwen4-gpu{rank}"
            };
            _threads[r].Start();
        }
    }

    void WorkerLoop(int rank)
    {
        _cudas[rank].BindContext();
        while (true)
        {
            _go[rank].Wait();
            _go[rank].Reset();
            if (_stop) return;
            try
            {
                _workErr[rank] = null;
                _work?.Invoke(rank);
            }
            catch (Exception ex)
            {
                _workErr[rank] = ex;
            }
            _done[rank].Set();
        }
    }

    void RunParallel(Action<int> work)
    {
        _work = work;
        _done[0].Reset();
        _done[1].Reset();
        _go[0].Set();
        _go[1].Set();
        _done[0].Wait();
        _done[1].Wait();
        if (_workErr[0] != null) throw new AggregateException(_workErr[0]!);
        if (_workErr[1] != null) throw new AggregateException(_workErr[1]!);
    }

    public void BindContext() { }
    public void Sync() => RunParallel(r => _engines[r].Sync());
    public void Reset() => RunParallel(r => _engines[r].Reset());

    public void ForwardToken(int tokenId)
    {
        long t0 = Qwen4Engine.HostProf ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        if (Qwen4Engine.HostProf && _hpLastEnd != 0) _hpGap += Ms(_hpLastEnd, t0);
        KProfTick();
        var ids = new[] { tokenId };
        float[] ple = _engines[0].ComputePleBatchHost(ids, 0, 1);
        long t1 = Qwen4Engine.HostProf ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        RunParallel(r => _engines[r].ForwardSmallBatch(ids, 1, ple, saveSnaps: false));
        if (Qwen4Engine.HostProf)
        {
            long t2 = System.Diagnostics.Stopwatch.GetTimestamp();
            _hpPle += Ms(t0, t1); _hpLaunch += Ms(t1, t2);
            _hpPending = true;
        }
    }

    static readonly bool _kprof = Environment.GetEnvironmentVariable("T4_KPROF")?.Trim() == "1";
    int _kpStep;
    const int KpStart = 8, KpSteps = 16;

    void KProfTick()
    {
        if (!_kprof) return;
        _kpStep++;
        if (_kpStep == KpStart)
            _cudas[0].KProfOn = true;
        else if (_kpStep == KpStart + KpSteps)
        {
            _cudas[0].KProfOn = false;
            List<string> lines = null!;
            RunParallel(r => { if (r == 0) lines = _cudas[0].KProfCollect(KpSteps); });
            foreach (var s in lines) Console.Error.WriteLine(s);
        }
    }

    static double Ms(long a, long b) => (b - a) * 1000.0 / System.Diagnostics.Stopwatch.Frequency;
    double _hpPle, _hpLaunch, _hpGreedy, _hpGpu0, _hpGpu1, _hpGap;
    long _hpLastEnd;
    int _hpN;
    bool _hpPending;

    void HostProfAfterGreedy(long tStart, long tEnd)
    {
        if (!_hpPending) return;
        _hpPending = false;
        _hpGreedy += Ms(tStart, tEnd);
        float g0 = 0, g1 = 0;
        RunParallel(r => { if (r == 0) g0 = _engines[0].LastForwardGpuMs(); else g1 = _engines[1].LastForwardGpuMs(); });
        _hpGpu0 += g0; _hpGpu1 += g1;
        _hpN++;
        if (_hpN % 32 == 0)
        {
            double n = 32;
            Console.Error.WriteLine($"[host-prof n=32] ple={_hpPle / n:F3} launch={_hpLaunch / n:F3} greedy={_hpGreedy / n:F3} gpu0={_hpGpu0 / n:F3} gpu1={_hpGpu1 / n:F3} outer-gap={_hpGap / n:F3} ms");
            _hpPle = _hpLaunch = _hpGreedy = _hpGpu0 = _hpGpu1 = _hpGap = 0;
        }
        _hpLastEnd = System.Diagnostics.Stopwatch.GetTimestamp();
    }

    public void Prefill(int[] ids, int chunk = 2048, Action<int, int>? onProgress = null)
    {
        if (ids == null || ids.Length == 0) return;
        if (chunk <= 0) chunk = 512;
        if (chunk > 4096) chunk = 4096;

        RunParallel(r => _engines[r].PreparePrefill(ids.Length, chunk));

        for (int start = 0; start < ids.Length; start += chunk)
        {
            int m = Math.Min(chunk, ids.Length - start);
            bool isLast = (start + m == ids.Length);
            float[] ple = _engines[0].ComputePleBatchHost(ids, start, m);
            RunParallel(r => _engines[r].PrefillChunkInternal(ids, start, m, isLast, ple));
            onProgress?.Invoke(start + m, ids.Length);
        }
    }

    static readonly bool _mtpProf = Environment.GetEnvironmentVariable("T4_MTP_PROF")?.Trim() == "1";
    static readonly int _mtpMaxDraft = int.TryParse(Environment.GetEnvironmentVariable("T4_MTP_MAX_DRAFT"), out int md) ? md : 0;
    static readonly float _mtpConfThr = float.TryParse(Environment.GetEnvironmentVariable("T4_MTP_CONF_THR"), System.Globalization.CultureInfo.InvariantCulture, out float ct) ? ct : 0.55f;
    static readonly float _mtpExtThr = float.TryParse(Environment.GetEnvironmentVariable("T4_MTP_EXT_THR"), System.Globalization.CultureInfo.InvariantCulture, out float et) ? et : 0.88f;

    public int[] SpeculativeStepGreedy(int curTok, int maxDraft, int eos0, int eos1 = -1)
    {
        if (!HasMtp || !MtpEnabled || maxDraft <= 0)
        {
            ForwardToken(curTok);
            return new[] { GreedyNext() };
        }

        int capDraft = Math.Min(maxDraft, Qwen4Engine.MaxSmallM - 1);
        maxDraft = _mtpMaxDraft > 0 ? Math.Min(capDraft, _mtpMaxDraft) : capDraft;
        KProfTick();
        var sw = _mtpProf ? System.Diagnostics.Stopwatch.StartNew() : null;
        double tDraft = 0, tVerify = 0, tLogit = 0, tRollback = 0;

        int oldPos = Pos;
        RunParallel(r => _engines[r].EnsureMtpSyncedBeforeDraft(oldPos));

        var drafts = new List<int>(maxDraft);
        int tok = curTok;
        int vocab0 = _engines[0].Cfg.Vocab;
        float cumConf = 1.0f;
        for (int i = 0; i < maxDraft; i++)
        {
            float v0 = 0, v1 = 0, v0_2 = 0, v1_2 = 0;
            int i0 = 0, i1 = 0;
            int step = i;
            int tCur = tok;
            RunParallel(r =>
            {
                var (v, idx, v2) = _engines[r].MtpDraftStepLocal(tCur, oldPos + step, usePendingH: step == 0);
                if (r == 0) { v0 = v; i0 = idx; v0_2 = v2; }
                else { v1 = v; i1 = idx; v1_2 = v2; }
            });
            int d;
            float bestV, secondV;
            if (v0 >= v1) { d = i0; bestV = v0; secondV = MathF.Max(v0_2, v1); }
            else { d = vocab0 + i1; bestV = v1; secondV = MathF.Max(v1_2, v0); }
            drafts.Add(d);
            if (d == eos0 || (eos1 >= 0 && d == eos1)) break;
            if (_mtpConfThr > 0f && _mtpMaxDraft <= 0)
            {
                float margin = bestV - secondV;
                float p = margin >= 16f ? 1f : (margin <= -16f ? 0f : 1f / (1f + MathF.Exp(-margin)));
                cumConf *= p;
                // Tiered MoE-aware early stop:
                //   - For drafts 1..3 (m <= 4): stop early only if confidence collapses (< _mtpConfThr, default 0.55)
                //   - Beyond draft 3 (m = 5, 6): each extra draft activates +7 unique MoE experts (+4.4 ms),
                //     so only extend past 3 when cumulative confidence is very high (>= _mtpExtThr, default 0.88)!
                float thr = drafts.Count >= 3 ? _mtpExtThr : _mtpConfThr;
                if (cumConf < thr) break;
            }
            tok = d;
        }
        LastDraftCount = drafts.Count;
        if (sw != null) { tDraft = sw.Elapsed.TotalMilliseconds; sw.Restart(); }

        int m = 1 + drafts.Count;
        var batch = new int[m];
        batch[0] = curTok;
        for (int i = 0; i < drafts.Count; i++) batch[1 + i] = drafts[i];

        int pleBefore = _engines[0].CapturePleWrite();
        var convBefore0 = _engines[0].CaptureConvWrites();
        var convBefore1 = _engines[1].CaptureConvWrites();

        float[] ple = _engines[0].ComputePleBatchHost(batch, 0, m);
        RunParallel(r => _engines[r].ForwardSmallBatch(batch, m, ple, saveSnaps: true));
        if (sw != null) { RunParallel(r => _engines[r].Sync()); tVerify = sw.Elapsed.TotalMilliseconds; sw.Restart(); }

        var v0s = new float[m];
        var v1s = new float[m];
        var i0s = new int[m];
        var i1s = new int[m];
        RunParallel(r =>
        {
            if (r == 0) _engines[0].ReadBatchedArgmax(m, v0s, i0s);
            else _engines[1].ReadBatchedArgmax(m, v1s, i1s);
        });
        if (sw != null) { tLogit = sw.Elapsed.TotalMilliseconds; sw.Restart(); }

        int accepted = 0;
        int nextTok = 0;
        for (int i = 0; i < m; i++)
        {
            int tTok = v0s[i] >= v1s[i] ? i0s[i] : (vocab0 + i1s[i]);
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
        RunParallel(r => _engines[r].RollbackTrunkAndSyncMtp(oldPos, batch, nKept, pleBefore, r == 0 ? convBefore0 : convBefore1));
        if (sw != null)
        {
            RunParallel(r => _engines[r].Sync());
            tRollback = sw.Elapsed.TotalMilliseconds;
            Console.Error.WriteLine($"[mtp-step pos={oldPos} m={m} acc={accepted}] draft={tDraft:F2} verify={tVerify:F2} logit={tLogit:F2} rb={tRollback:F2} sum={tDraft+tVerify+tLogit+tRollback:F2} ms");
        }

        var res = new int[accepted + 1];
        for (int i = 0; i < accepted; i++) res[i] = drafts[i];
        res[accepted] = nextTok;
        return res;
    }

    public int GreedyNext()
    {
        if (Qwen4Engine.HostProf)
        {
            long ts = System.Diagnostics.Stopwatch.GetTimestamp();
            int id = GreedyNextCore();
            HostProfAfterGreedy(ts, System.Diagnostics.Stopwatch.GetTimestamp());
            return id;
        }
        return GreedyNextCore();
    }

    int GreedyNextCore()
    {
        float v0 = 0, v1 = 0;
        int i0 = 0, i1 = 0;
        RunParallel(r =>
        {
            var (v, i) = _engines[r].GreedyLocalLast();
            if (r == 0) { v0 = v; i0 = i; }
            else { v1 = v; i1 = i; }
        });
        return v0 >= v1 ? i0 : (_engines[0].Cfg.Vocab + i1);
    }

    public float[] GetLogits()
    {
        var dst = new float[Cfg.Vocab];
        GetLogits(dst);
        return dst;
    }

    public void GetLogits(float[] dst)
    {
        int half = _engines[0].Cfg.Vocab;
        RunParallel(r => _engines[r].GetLogits(dst, r == 0 ? 0 : half));
    }

    public (float val, int id)[] TopK(int n)
    {
        var all = GetLogits();
        var idx = Enumerable.Range(0, all.Length).OrderByDescending(i => all[i]).Take(n).ToArray();
        return idx.Select(i => (all[i], i)).ToArray();
    }

    sealed class Tp2Qwen4Snapshot
    {
        public required Qwen4Engine.Qwen4Snapshot[] Shards;
    }

    public object CaptureSnapshotObj(int[] tokens, bool includeLogits = true)
    {
        var shards = new Qwen4Engine.Qwen4Snapshot[2];
        RunParallel(r => shards[r] = _engines[r].CaptureSnapshot(includeLogits));
        return new Tp2Qwen4Snapshot { Shards = shards };
    }

    public void RestoreSnapshotObj(object snapshot)
    {
        var snap = (Tp2Qwen4Snapshot)snapshot;
        RunParallel(r => _engines[r].RestoreSnapshot(snap.Shards[r]));
    }

    public void Dispose()
    {
        _stop = true;
        _go[0].Set();
        _go[1].Set();
        foreach (var t in _threads)
            if (t.IsAlive) t.Join(2000);

        _cudas[0].BindContext();
        foreach (var e in _peers[0].EvWrite0) _cudas[0].DestroyEvent(e);
        foreach (var e in _peers[0].EvRead0) _cudas[0].DestroyEvent(e);
        _engines[0].Dispose();
        if (_p2pSeq0 != IntPtr.Zero) _cudas[0].Free(_p2pSeq0);
        if (_p2pBuf0 != IntPtr.Zero) _cudas[0].Free(_p2pBuf0);
        _cudas[0].FreeHostPinned(_pinnedHost);

        _cudas[1].BindContext();
        foreach (var e in _peers[1].EvWrite1) _cudas[1].DestroyEvent(e);
        foreach (var e in _peers[1].EvRead1) _cudas[1].DestroyEvent(e);
        _engines[1].Dispose();
        if (_p2pSeq1 != IntPtr.Zero) _cudas[1].Free(_p2pSeq1);
        if (_p2pBuf1 != IntPtr.Zero) _cudas[1].Free(_p2pBuf1);

        _pleTable?.Dispose();
        _syncBarrier.Dispose();
        _go[0].Dispose(); _go[1].Dispose();
        _done[0].Dispose(); _done[1].Dispose();
    }
}
