#nullable enable
using System.Diagnostics;

namespace T4Engine.Inference;

public sealed class PrefillProgressTracker
{
    readonly string _tag;
    readonly Stopwatch _sw = Stopwatch.StartNew();
    int _prevDone;
    double _prevMs;

    public PrefillProgressTracker(string tag) { _tag = tag; }

    public void Report(int done, int total)
    {
        double now = _sw.Elapsed.TotalMilliseconds;
        int dTok = done - _prevDone;
        double dMs = now - _prevMs;
        double curTps = dMs > 0.1 && dTok > 0 ? dTok / dMs * 1000.0 : 0.0;
        double avgTps = now > 0.1 && done > 0 ? done / now * 1000.0 : 0.0;
        double etaS = avgTps > 0 ? (total - done) / avgTps : 0.0;
        Console.Error.WriteLine(
            $"{_tag} prompt eval progress: {done,6}/{total} ({100.0 * done / Math.Max(total, 1):F1}%) | " +
            $"cur={curTps,7:F1} tok/s | avg={avgTps,7:F1} tok/s | elapsed={now / 1000.0:F2}s eta={etaS:F2}s");
        _prevDone = done;
        _prevMs = now;
    }

    public static void LogDone(string tag, int prefilledTokens, int cachedTokens, double elapsedMs)
    {
        double msPerTok = prefilledTokens > 0 ? elapsedMs / prefilledTokens : 0.0;
        double tps = elapsedMs > 0 && prefilledTokens > 0 ? prefilledTokens / elapsedMs * 1000.0 : 0.0;
        string cacheNote = cachedTokens > 0 ? $" (+{cachedTokens} cached)" : "";
        Console.Error.WriteLine(
            $"{tag} prompt eval time = {elapsedMs,9:F2} ms / {prefilledTokens,5} tokens{cacheNote} " +
            $"({msPerTok,6:F2} ms per token, {tps,8:F1} tokens per second)");
    }
}

public sealed class DecodeProgressTracker
{
    readonly string _tag;
    readonly int _maxTokens;
    readonly Stopwatch _sw = Stopwatch.StartNew();
    double _lastLogMs;
    int _lastLogTokens;

    public DecodeProgressTracker(string tag, int maxTokens)
    {
        _tag = tag;
        _maxTokens = maxTokens;
    }

    public void Tick(int generatedCount)
    {
        double now = _sw.Elapsed.TotalMilliseconds;
        if (now - _lastLogMs < 500.0) return;
        int dTok = generatedCount - _lastLogTokens;
        double dMs = now - _lastLogMs;
        double curTps = dMs > 0.1 && dTok > 0 ? dTok / dMs * 1000.0 : 0.0;
        double avgTps = now > 0.1 && generatedCount > 0 ? generatedCount / now * 1000.0 : 0.0;
        double curMs = curTps > 0 ? 1000.0 / curTps : 0.0;
        Console.Error.WriteLine(
            $"{_tag} eval progress: {generatedCount,5}/{_maxTokens} tokens | " +
            $"cur={curTps,6:F1} tok/s ({curMs,5:F2} ms/tok) | avg={avgTps,6:F1} tok/s");
        _lastLogMs = now;
        _lastLogTokens = generatedCount;
    }

    public static void LogDone(string tag, int genTokens, int promptTokens, double prefillMs, double decodeMs)
    {
        double msPerTok = genTokens > 0 ? decodeMs / genTokens : 0.0;
        double tps = decodeMs > 0 && genTokens > 0 ? genTokens / decodeMs * 1000.0 : 0.0;
        Console.Error.WriteLine(
            $"{tag}        eval time = {decodeMs,9:F2} ms / {genTokens,5} runs   " +
            $"({msPerTok,6:F2} ms per token, {tps,8:F1} tokens per second)");
        Console.Error.WriteLine(
            $"{tag}       total time = {prefillMs + decodeMs,9:F2} ms / {promptTokens + genTokens,5} tokens");
    }
}
