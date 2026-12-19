#nullable enable
using System.Text;
using System.Text.RegularExpressions;
using T4Engine.GGUF;

namespace T4Engine.Tokenization;

public sealed class ChatToolCall
{
    public string? Id;
    public required string Name;
    public string ArgumentsJson = "{}";
}

public sealed class ChatMessage
{
    public required string Role;       // system | developer | user | assistant | tool
    public string Content = "";
    public string? ReasoningContent;   // assistant only
    public List<ChatToolCall>? ToolCalls; // assistant only
    public string? ToolCallId;         // tool only
}

/// <summary>
/// BPE tokenizer matching llama.cpp behavior for this GGUF.
/// Pipeline (verified against llama-tokenize.exe oracle, 24 cases):
///   1. split text on literal special-token occurrences (control/user-defined types),
///   2. GPT-2 regex pretokenize on the ORIGINAL text,
///   3. llama.cpp byte-&gt;char mapping per chunk,
///   4. direct vocab lookup, else merge-rank BPE (priority queue, vocab-checked merges).
/// </summary>
public sealed class BpeTokenizer
{
    public const int TokenNormal = 1;
    public const int TokenControl = 3;
    public const int TokenUserDefined = 4;

    private readonly string[] _vocab;
    private readonly Dictionary<string, int> _vocabLookup;
    private readonly Dictionary<string, int> _mergeLookup;
    private readonly (string token, int id)[] _specials; // vocab order
    private readonly Regex _pretokenizer;

    public int EosTokenId { get; }
    public int BosTokenId { get; }
    public int PaddingTokenId { get; }
    public bool AddBos { get; }
    public bool AddEos { get; }
    public string Pre { get; }
    public int VocabSize => _vocab.Length;

    public BpeTokenizer(GgufFile gguf)
    {
        _vocab = gguf.GetStringArray("tokenizer.ggml.tokens")
            ?? throw new InvalidDataException("tokenizer.ggml.tokens missing");
        var types = gguf.GetU32Array("tokenizer.ggml.token_type");
        var merges = gguf.GetStringArray("tokenizer.ggml.merges")
            ?? throw new InvalidDataException("tokenizer.ggml.merges missing");
        var scores = gguf.GetF32Array("tokenizer.ggml.scores"); // absent for this model
        if (scores != null)
            throw new NotSupportedException("score-based BPE not expected for this model");

        EosTokenId = gguf.Get("tokenizer.ggml.eos_token_id")?.Scalar is uint e ? (int)e : -1;
        BosTokenId = gguf.Get("tokenizer.ggml.bos_token_id")?.Scalar is uint b ? (int)b : -1;
        PaddingTokenId = gguf.Get("tokenizer.ggml.padding_token_id")?.Scalar is uint p ? (int)p : -1;
        AddBos = gguf.GetBool("tokenizer.ggml.add_bos_token");
        AddEos = gguf.GetBool("tokenizer.ggml.add_eos_token");
        Pre = gguf.GetString("tokenizer.ggml.pre") ?? "";

        _vocabLookup = new Dictionary<string, int>(_vocab.Length, StringComparer.Ordinal);
        for (int i = 0; i < _vocab.Length; i++) _vocabLookup[_vocab[i]] = i;

        _mergeLookup = new Dictionary<string, int>(merges.Length, StringComparer.Ordinal);
        for (int i = 0; i < merges.Length; i++) _mergeLookup[merges[i]] = i;

        var specials = new List<(string, int)>();
        if (types != null)
            for (int i = 0; i < _vocab.Length && i < types.Length; i++)
                if (types[i] == TokenControl || types[i] == TokenUserDefined)
                    specials.Add((_vocab[i], i));
        _specials = specials.ToArray();

        // pre=qwen35/qwen4 -> llama.cpp LLAMA_VOCAB_PRE_TYPE_QWEN35 regex (with ignore_merges=true for qwen4).
        _pretokenizer = new Regex(
            @"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
            RegexOptions.Compiled);
    }

    public int LookupToken(string token) => _vocabLookup.TryGetValue(token, out int id) ? id : -1;

    public bool IsEos(int id) => id == EosTokenId;

    /// <summary>llama.cpp byte-&gt;char mapping (identical to GPT-2 bytes_to_unicode).</summary>
    private static string NormalizeSplit(string split)
    {
        var sb = new StringBuilder(split.Length);
        foreach (byte b in Encoding.UTF8.GetBytes(split))
        {
            char r = (char)b;
            if (r == 0x00ad) r = (char)0x0143;
            else if (r <= 0x0020) r = (char)(r + 0x0100);
            else if (r >= 0x007f && r <= 0x00a0) r = (char)(r + 0x00a2);
            sb.Append(r);
        }
        return sb.ToString();
    }

    public List<int> Encode(string text, bool parseSpecial = true, bool addSpecialTokens = false)
    {
        // Special-token splitting: sequential passes, one per special token (llama.cpp/TensorSharp style).
        var fragments = new List<(string text, List<int>? ids)> { (text, null) };
        if (parseSpecial)
        {
            foreach (var (special, id) in _specials)
            {
                var newFrags = new List<(string, List<int>?)>();
                foreach (var frag in fragments)
                {
                    if (frag.ids != null) { newFrags.Add(frag); continue; }
                    int startIdx = 0;
                    while (true)
                    {
                        int idx = frag.text.IndexOf(special, startIdx, StringComparison.Ordinal);
                        if (idx < 0)
                        {
                            if (startIdx < frag.text.Length)
                                newFrags.Add((frag.text.Substring(startIdx), null));
                            break;
                        }
                        if (idx > startIdx)
                            newFrags.Add((frag.text.Substring(startIdx, idx - startIdx), null));
                        newFrags.Add((special, new List<int> { id }));
                        startIdx = idx + special.Length;
                    }
                }
                fragments = newFrags;
            }
        }

        var ids = new List<int>();
        foreach (var frag in fragments)
        {
            if (frag.ids != null) { ids.AddRange(frag.ids); continue; }
            foreach (Match m in _pretokenizer.Matches(frag.text))
            {
                string normalized = NormalizeSplit(m.Value);
                if (_vocabLookup.TryGetValue(normalized, out int directId))
                {
                    ids.Add(directId);
                    continue;
                }
                ids.AddRange(BpeMerge(normalized));
            }
        }

        if (addSpecialTokens)
        {
            if (AddBos && BosTokenId >= 0) ids.Insert(0, BosTokenId);
            if (AddEos && EosTokenId >= 0) ids.Add(EosTokenId);
        }
        return ids;
    }

    private List<int> BpeMerge(string normalized)
    {
        int n = normalized.Length;
        if (n == 0) return new List<int>();
        if (n == 1)
        {
            if (_vocabLookup.TryGetValue(normalized, out int id0))
                return new List<int> { id0 };
            return new List<int>();
        }

        var nodeRunes = new string[n];
        var prev = new int[n];
        var next = new int[n];
        var active = new bool[n];
        for (int i = 0; i < n; i++)
        {
            nodeRunes[i] = normalized.Substring(i, 1);
            prev[i] = i - 1;
            next[i] = i + 1;
            active[i] = true;
        }

        // Priority queue of candidate merges. On pop the stored rank is revalidated
        // against the pair's CURRENT rank: a node that grew since its pair was
        // enqueued carries a stale rank, and merging on stale ranks produces wrong
        // segmentations (e.g. "\u0109here" -> "her"+"e" instead of "here").
        var pq = new SortedSet<(int rank, int a, int b)>();
        for (int i = 0; i + 1 < n; i++)
        {
            int rank = GetMergeRank(nodeRunes[i], nodeRunes[i + 1]);
            if (rank >= 0) pq.Add((rank, i, i + 1));
        }

        while (pq.Count > 0)
        {
            var best = pq.Min;
            pq.Remove(best);
            int a = best.a, b = best.b;
            if (!active[a] || !active[b]) continue;

            int cur = GetMergeRank(nodeRunes[a], nodeRunes[b]);
            if (cur < 0) continue;
            if (cur != best.rank) { pq.Add((cur, a, b)); continue; }

            string merged = nodeRunes[a] + nodeRunes[b];
            if (!_vocabLookup.ContainsKey(merged)) continue;

            // relink: a absorbs b; the node after b now follows a.
            int after = next[b];
            nodeRunes[a] = merged;
            active[b] = false;
            next[a] = after;
            if (after < n) prev[after] = a;

            int p = prev[a];
            if (p >= 0 && active[p])
            {
                int rank = GetMergeRank(nodeRunes[p], nodeRunes[a]);
                if (rank >= 0) pq.Add((rank, p, a));
            }
            if (after < n && active[after])
            {
                int rank = GetMergeRank(nodeRunes[a], nodeRunes[after]);
                if (rank >= 0) pq.Add((rank, a, after));
            }
        }

        var result = new List<int>();
        for (int i = 0; i < n; i++)
            if (active[i] && _vocabLookup.TryGetValue(nodeRunes[i], out int id))
                result.Add(id);
        return result;
    }

    private int GetMergeRank(string left, string right)
        => _mergeLookup.TryGetValue(left + " " + right, out int rank) ? rank : -1;

    /// <summary>Debug: merge rank of a pair (or -1).</summary>
    public int MergeRankFor(string left, string right) => GetMergeRank(left, right);

    public sealed record SplitInfo(string Text, string Normalized, int DirectId, int[] BpeIds);

    /// <summary>Debug encode that also reports each regex split and its normalized form.</summary>
    public List<int> DebugEncode(string text, out List<SplitInfo> splits)
    {
        splits = new List<SplitInfo>();
        var ids = new List<int>();
        foreach (Match m in _pretokenizer.Matches(text))
        {
            string normalized = NormalizeSplit(m.Value);
            int directId = _vocabLookup.TryGetValue(normalized, out int did) ? did : -1;
            int[] bpeIds;
            if (directId >= 0) { ids.Add(directId); bpeIds = Array.Empty<int>(); }
            else { var b = BpeMerge(normalized); bpeIds = b.ToArray(); ids.AddRange(b); }
            splits.Add(new SplitInfo(m.Value, normalized, directId, bpeIds));
        }
        return ids;
    }

    /// <summary>Append decoded bytes of one token (reverse byte mapping).</summary>
    public void AppendTokenBytes(int tokenId, List<byte> buffer)
    {
        string token = _vocab[tokenId];
        foreach (char r in token)
        {
            if (r == 0x0100) continue;                       // NUL: llama.cpp drops it on decode
            if (r > 0x0100 && r <= 0x0120) { buffer.Add((byte)(r - 0x0100)); continue; }
            if (r >= 0x0121 && r <= 0x0142) { buffer.Add((byte)(r - 0x00A2)); continue; }
            if (r == 0x0143) { buffer.Add(0xAD); continue; }
            if (r < 0x100) { buffer.Add((byte)r); continue; }
            foreach (byte b in Encoding.UTF8.GetBytes(new[] { r })) buffer.Add(b);
        }
    }

    public string Decode(IList<int> ids)
    {
        var bytes = new List<byte>(ids.Count * 4);
        foreach (int id in ids) AppendTokenBytes(id, bytes);
        return Encoding.UTF8.GetString(bytes.ToArray());
    }
}