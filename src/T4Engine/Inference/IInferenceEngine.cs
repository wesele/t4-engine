#nullable enable
namespace T4Engine.Inference;

public interface IInferenceEngine : IDisposable
{
    EngineConfig Cfg { get; }
    int MaxSeq { get; }
    int Pos { get; }
    bool Prof { get; set; }

    void BindContext();
    void Sync();
    void Reset();
    void ForwardToken(int tokenId);
    void Prefill(int[] ids, int chunk = 2048, Action<int, int>? onProgress = null);
    int GreedyNext();
    float[] GetLogits();
    void GetLogits(float[] dst);
    (float val, int id)[] TopK(int n);

    object CaptureSnapshotObj(int[] tokens, bool includeLogits = true);
    void RestoreSnapshotObj(object snapshot);
}

public interface IMtpEngine
{
    bool HasMtp { get; }
    bool MtpEnabled { get; set; }
    int LastDraftCount { get; }
    int LastAcceptedCount { get; }
    int[] SpeculativeStepGreedy(int curTok, int maxDraft, int eos0, int eos1 = -1);
}
