#nullable enable
using System.Runtime.InteropServices;
using T4Engine.GGUF;
using T4Engine.Native;

namespace T4Engine.Inference;

public sealed class Tp2Engine : IInferenceEngine
{
    public EngineConfig Cfg { get; }
    public int MaxSeq { get; }
    public int Pos => _engines[0].Pos;
    public bool Prof
    {
        get => _engines[0].Prof;
        set { _engines[0].Prof = value; _engines[1].Prof = value; }
    }

    readonly Cuda[] _cudas = new Cuda[2];
    readonly Engine[] _engines = new Engine[2];
    readonly Tp2Peer[] _peers = new Tp2Peer[2];
    readonly IntPtr _pinnedHost;
    readonly Barrier _syncBarrier = new(2);

    // Persistent GPU-bound worker threads (one per GPU)
    readonly Thread[] _threads = new Thread[2];
    readonly ManualResetEventSlim[] _go = { new(false), new(false) };
    readonly ManualResetEventSlim[] _done = { new(false), new(false) };
    volatile Action<int>? _work;
    Exception?[] _workErr = new Exception?[2];
    volatile bool _stop;

    public Tp2Engine(Cuda cuda0, Cuda cuda1, GpuKernels k0, GpuKernels k1, WeightStore ws0, WeightStore ws1, EngineConfig fullCfg, int maxSeq)
    {
        Cfg = fullCfg;
        MaxSeq = maxSeq;
        _cudas[0] = cuda0;
        _cudas[1] = cuda1;

        const int maxSlots = 66;
        long seqRegionBytes = maxSlots * 256L; // 256B per slot: seq0 at +0, seq1 at +128
        long hbBytes = (long)maxSlots * fullCfg.Hidden * 4L;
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

        int localVocab = ws0.Get("token_embd.weight").Rows;
        fullCfg.Vocab = localVocab + ws1.Get("token_embd.weight").Rows;

        for (int r = 0; r < 2; r++)
        {
            _peers[r] = new Tp2Peer
            {
                Rank = r,
                VocabOffset = r * localVocab,
                Seq0 = Cuda.Ptr(d0, offSeq0),
                Seq1 = Cuda.Ptr(d0, offSeq1),
                HostBuf0 = Cuda.Ptr(d0, offHb0),
                HostBuf1 = Cuda.Ptr(d0, offHb1),
                PfDev0 = new[] { Cuda.Ptr(d0, offPf0A), Cuda.Ptr(d0, offPf0B) },
                PfDev1 = new[] { Cuda.Ptr(d0, offPf1A), Cuda.Ptr(d0, offPf1B) },
                PfCpuHost0 = new[] { Cuda.Ptr(_pinnedHost, offPf0A), Cuda.Ptr(_pinnedHost, offPf0B) },
                PfCpuHost1 = new[] { Cuda.Ptr(_pinnedHost, offPf1A), Cuda.Ptr(_pinnedHost, offPf1B) },
                EvWrite0 = evW0,
                EvWrite1 = evW1,
                EvRead0 = evR0,
                EvRead1 = evR1,
                SyncBarrier = _syncBarrier,
            };
        }

        EngineConfig ShardCfg(EngineConfig f, WeightStore ws) => new()
        {
            Layers = f.Layers,
            Hidden = f.Hidden,
            Ffn = f.Ffn / 2,
            Heads = f.Heads / 2,
            KvHeads = f.KvHeads / 2,
            HeadDim = f.HeadDim,
            RopeDim = f.RopeDim,
            RopeBase = f.RopeBase,
            Eps = f.Eps,
            Vocab = ws.Get("token_embd.weight").Rows,
            Eos = f.Eos,
            NumVHeads = f.NumVHeads / 2,
            NumKHeads = f.NumKHeads / 2,
            HeadKDim = f.HeadKDim,
            HeadVDim = f.HeadVDim,
            ConvKernel = f.ConvKernel,
        };

        var c0 = ShardCfg(fullCfg, ws0);
        var c1 = ShardCfg(fullCfg, ws1);

        _engines[0] = new Engine(cuda0, k0, ws0, c0, maxSeq, _peers[0]);
        _engines[1] = new Engine(cuda1, k1, ws1, c1, maxSeq, _peers[1]);

        for (int r = 0; r < 2; r++)
        {
            int rank = r;
            _threads[r] = new Thread(() => WorkerLoop(rank))
            {
                IsBackground = true,
                Name = $"t4-tp2-gpu{rank}"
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

    public void BindContext() { /* Dedicated worker threads stay bound */ }

    public void Sync() => RunParallel(r => _engines[r].Sync());

    public void Reset() => RunParallel(r => _engines[r].Reset());

    public void ForwardToken(int tokenId) => RunParallel(r => _engines[r].ForwardToken(tokenId));

    public void Prefill(int[] ids, int chunk = 2048, Action<int, int>? onProgress = null)
        => RunParallel(r => _engines[r].Prefill(ids, chunk, r == 0 ? onProgress : null));

    public int GreedyNext()
    {
        float v0 = 0, v1 = 0;
        int i0 = 0, i1 = 0;
        RunParallel(r =>
        {
            var (v, i) = _engines[r].GreedyLocal();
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

    sealed class Tp2Snapshot
    {
        public required Engine.RecurrentSnapshot[] Shards;
    }

    public object CaptureSnapshotObj(int[] tokens, bool includeLogits = true)
    {
        var shards = new Engine.RecurrentSnapshot[2];
        RunParallel(r => shards[r] = _engines[r].CaptureSnapshot(tokens, includeLogits));
        return new Tp2Snapshot { Shards = shards };
    }

    public void RestoreSnapshotObj(object snapshot)
    {
        var snap = (Tp2Snapshot)snapshot;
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
        _cudas[0].FreeHostPinned(_pinnedHost);

        _cudas[1].BindContext();
        foreach (var e in _peers[1].EvWrite1) _cudas[1].DestroyEvent(e);
        foreach (var e in _peers[1].EvRead1) _cudas[1].DestroyEvent(e);
        _engines[1].Dispose();

        _syncBarrier.Dispose();
        _go[0].Dispose(); _go[1].Dispose();
        _done[0].Dispose(); _done[1].Dispose();
    }
}
