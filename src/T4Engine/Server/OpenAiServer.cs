#nullable enable
using System.Diagnostics;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.Json.Serialization;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;
using T4Engine.Inference;
using T4Engine.Tokenization;

namespace T4Engine.Server;

public sealed class ServeOptions
{
    public string Host = "0.0.0.0";
    public int Port = 80;
    public int[] Devices = new[] { 0 };
    public int MaxSeq = 307200;
    public int PrefillChunk = 2048;
    public int PrefillMin = 6;
    public string? ModelName;
    public bool DefaultEnableThinking = true;
    public bool MtpEnabled = true;
}

public static class OpenAiServer
{
    static readonly JsonSerializerOptions JsonOpts = new()
    {
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
        WriteIndented = false,
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
    };

    static readonly JsonSerializerOptions SseJsonOpts = new()
    {
        DefaultIgnoreCondition = JsonIgnoreCondition.Never,
        WriteIndented = false,
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
    };

    sealed class CachedSnap
    {
        public required object Data;
        public required int[] Tokens;
        public bool HasLogits;
    }

    sealed class ServerState
    {
        public readonly IInferenceEngine Engine;
        public readonly BpeTokenizer Tokenizer;
        public readonly EngineConfig Cfg;
        public readonly string ModelId;
        public readonly ServeOptions Opts;
        public readonly SemaphoreSlim Gate = new(1, 1);
        public readonly List<int> LiveTokens = new();
        public bool LiveMtpSynced = true;
        public CachedSnap? LastPromptSnap;
        public CachedSnap? TurnPrefixSnap;
        public CachedSnap? SysPromptSnap;
        public readonly float[] LogitsBuf;
        public long ReqCounter;
        public readonly int EosId;
        public readonly int EndOfTextId;
        public readonly int ThinkEndId;
        public readonly int ToolCallStartId;
        public readonly int ToolCallEndId;

        public ServerState(IInferenceEngine engine, BpeTokenizer tok, EngineConfig cfg, string modelId, ServeOptions opts)
        {
            Engine = engine;
            Tokenizer = tok;
            Cfg = cfg;
            ModelId = modelId;
            Opts = opts;
            LogitsBuf = new float[cfg.Vocab];
            EosId = cfg.Eos;
            EndOfTextId = tok.LookupToken("<|endoftext|>");
            ThinkEndId = tok.LookupToken("</think>");
            ToolCallStartId = tok.LookupToken("<tool_call>");
            ToolCallEndId = tok.LookupToken("</tool_call>");
        }
    }

    public static void Run(IInferenceEngine engine, BpeTokenizer tok, EngineConfig cfg, string ggufPath, ServeOptions opts)
    {
        string modelId = !string.IsNullOrWhiteSpace(opts.ModelName)
            ? opts.ModelName!
            : (Path.GetFileNameWithoutExtension(ggufPath) is { Length: > 0 } fn ? fn : "t4engine");

        var state = new ServerState(engine, tok, cfg, modelId, opts);

        var builder = WebApplication.CreateBuilder();
        builder.Logging.ClearProviders();
        builder.WebHost.ConfigureKestrel(k =>
        {
            k.Limits.MaxRequestBodySize = 64L * 1024 * 1024;
            k.Limits.KeepAliveTimeout = TimeSpan.FromMinutes(10);
            k.Limits.RequestHeadersTimeout = TimeSpan.FromMinutes(2);
            if (opts.Host == "0.0.0.0" || opts.Host == "*")
                k.ListenAnyIP(opts.Port);
            else
                k.Listen(System.Net.IPAddress.Parse(opts.Host), opts.Port);
        });

        var app = builder.Build();

        // CORS + OPTIONS preflight + exception logging
        app.Use(async (ctx, next) =>
        {
            ctx.Response.Headers["Access-Control-Allow-Origin"] = "*";
            ctx.Response.Headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization";
            ctx.Response.Headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS";
            if (HttpMethods.IsOptions(ctx.Request.Method))
            {
                ctx.Response.StatusCode = 204;
                return;
            }
            try
            {
                await next();
                if (ctx.Response.StatusCode >= 400)
                    Console.Error.WriteLine($"[serve] {ctx.Request.Method} {ctx.Request.Path} -> HTTP {ctx.Response.StatusCode}");
            }
            catch (OperationCanceledException) when (ctx.RequestAborted.IsCancellationRequested)
            {
                Console.Error.WriteLine($"[serve] client disconnected ({ctx.Request.Method} {ctx.Request.Path})");
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine("[serve] ERROR: " + ex);
                if (!ctx.Response.HasStarted)
                {
                    ctx.Response.StatusCode = 500;
                    await Results.Json(new
                    {
                        error = new { message = ex.Message, type = "server_error" }
                    }, JsonOpts, statusCode: 500).ExecuteAsync(ctx);
                }
            }
        });

        app.MapGet("/health", () => Results.Json(new
        {
            status = "ok",
            model = state.ModelId,
            max_seq = state.Engine.MaxSeq,
            pos = state.Engine.Pos,
        }, JsonOpts));

        IResult ModelsHandler() => Results.Json(new
        {
            @object = "list",
            data = new[]
            {
                new
                {
                    id = state.ModelId,
                    @object = "model",
                    created = DateTimeOffset.UtcNow.ToUnixTimeSeconds(),
                    owned_by = "t4engine",
                    max_model_len = state.Engine.MaxSeq,
                }
            }
        }, JsonOpts);

        app.MapGet("/v1/models", ModelsHandler);
        app.MapGet("/models", ModelsHandler);

        app.MapPost("/v1/chat/completions", (HttpContext ctx) => HandleChatCompletions(ctx, state));
        app.MapPost("/chat/completions", (HttpContext ctx) => HandleChatCompletions(ctx, state));
        app.MapPost("/v1/completions", (HttpContext ctx) => HandleCompletions(ctx, state));
        app.MapPost("/completions", (HttpContext ctx) => HandleCompletions(ctx, state));

        Console.Error.WriteLine($"[serve] model={state.ModelId} devices=[{string.Join(",", opts.Devices)}] tp={opts.Devices.Length} vocab={cfg.Vocab} max_seq={engine.MaxSeq} prefill_chunk={opts.PrefillChunk} thinking={(opts.DefaultEnableThinking ? "on" : "off")}");
        Console.Error.WriteLine($"[serve] listening on http://{opts.Host}:{opts.Port} (OpenAI API: /v1/models, /v1/chat/completions, /v1/completions)");

        app.Run();
    }

    static IResult BadRequest(string msg)
    {
        Console.Error.WriteLine("[serve] 400 BadRequest: " + msg);
        return Results.Json(new
        {
            error = new { message = msg, type = "invalid_request_error", param = (string?)null, code = (string?)null }
        }, JsonOpts, statusCode: 400);
    }

    static string ExtractTextContent(JsonNode? node)
    {
        if (node == null) return "";
        if (node is JsonValue v && v.TryGetValue<string>(out var s)) return s;
        if (node is JsonArray arr)
        {
            var sb = new StringBuilder();
            foreach (var item in arr)
            {
                if (item is JsonValue sv && sv.TryGetValue<string>(out var ss))
                    sb.Append(ss);
                else if (item is JsonObject obj && obj["text"] is JsonValue tv && tv.TryGetValue<string>(out var ts))
                    sb.Append(ts);
            }
            return sb.ToString();
        }
        return node.ToJsonString(JsonOpts);
    }

    static List<string> ParseStop(JsonNode? stopNode)
    {
        var stops = new List<string>();
        if (stopNode == null) return stops;
        if (stopNode is JsonValue sv && sv.TryGetValue<string>(out var s) && s.Length > 0)
            stops.Add(s);
        else if (stopNode is JsonArray arr)
        {
            foreach (var item in arr)
                if (item is JsonValue iv && iv.TryGetValue<string>(out var si) && si.Length > 0)
                    stops.Add(si);
        }
        return stops;
    }

    static int GetInt(JsonObject obj, string key, int def)
        => obj[key] is JsonValue v && v.TryGetValue<int>(out int x) ? x
         : obj[key] is JsonValue vd && vd.TryGetValue<double>(out double d) ? (int)d : def;

    static float GetFloat(JsonObject obj, string key, float def)
        => obj[key] is JsonValue v && v.TryGetValue<float>(out float x) ? x
         : obj[key] is JsonValue vd && vd.TryGetValue<double>(out double d) ? (float)d : def;

    static bool GetBool(JsonObject obj, string key, bool def)
        => obj[key] is JsonValue v && v.TryGetValue<bool>(out bool b) ? b : def;

    static async Task HandleChatCompletions(HttpContext ctx, ServerState state)
    {
        JsonObject? body;
        try
        {
            body = await JsonNode.ParseAsync(ctx.Request.Body, cancellationToken: ctx.RequestAborted) as JsonObject;
        }
        catch (Exception ex)
        {
            await BadRequest("Invalid JSON body: " + ex.Message).ExecuteAsync(ctx);
            return;
        }
        if (body == null)
        {
            await BadRequest("Request body must be a JSON object.").ExecuteAsync(ctx);
            return;
        }

        if (body["messages"] is not JsonArray msgArr || msgArr.Count == 0)
        {
            await BadRequest("'messages' must be a non-empty array.").ExecuteAsync(ctx);
            return;
        }

        var messages = new List<ChatMessage>(msgArr.Count);
        foreach (var item in msgArr)
        {
            if (item is not JsonObject mObj) continue;
            string role = mObj["role"]?.GetValue<string>() ?? "user";
            string content = ExtractTextContent(mObj["content"]);
            string? reasoning = null;
            if (mObj["reasoning_content"] is JsonNode rcn)
                reasoning = ExtractTextContent(rcn);
            else if (mObj["reasoning"] is JsonNode rn)
                reasoning = ExtractTextContent(rn);
            string? toolCallId = mObj["tool_call_id"] is JsonValue tcid && tcid.TryGetValue<string>(out var tcs) ? tcs : null;
            List<ChatToolCall>? msgToolCalls = null;
            if (mObj["tool_calls"] is JsonArray tcArr && tcArr.Count > 0)
            {
                msgToolCalls = new List<ChatToolCall>(tcArr.Count);
                foreach (var tcItem in tcArr)
                {
                    if (tcItem is not JsonObject tcObj) continue;
                    string? cid = tcObj["id"] is JsonValue idv && idv.TryGetValue<string>(out var ids) ? ids : null;
                    JsonObject? fnObj = tcObj["function"] as JsonObject;
                    string fnName = (fnObj?["name"] ?? tcObj["name"]) is JsonValue nv && nv.TryGetValue<string>(out var ns) ? ns : "";
                    if (string.IsNullOrEmpty(fnName)) continue;
                    JsonNode? argNode = fnObj?["arguments"] ?? tcObj["arguments"];
                    string argJson = argNode == null
                        ? "{}"
                        : (argNode is JsonValue av && av.TryGetValue<string>(out var asStr)
                            ? (string.IsNullOrWhiteSpace(asStr) ? "{}" : asStr)
                            : argNode.ToJsonString(JsonOpts));
                    msgToolCalls.Add(new ChatToolCall { Id = cid, Name = fnName, ArgumentsJson = argJson });
                }
            }
            if (role == "tool" && !state.Cfg.IsQwen4)
            {
                role = "user";
                content = "<tool_response>\n" + content + "\n</tool_response>";
            }
            messages.Add(new ChatMessage
            {
                Role = role,
                Content = content,
                ReasoningContent = reasoning,
                ToolCalls = msgToolCalls,
                ToolCallId = toolCallId,
            });
        }

        // Parse OpenAI tools[] definitions (unless tool_choice == "none")
        List<string>? toolsJson = null;
        Dictionary<string, Dictionary<string, string>>? toolParamTypes = null;
        bool toolsDisabled = body["tool_choice"] is JsonValue tcv && tcv.TryGetValue<string>(out var tcMode) && tcMode == "none";
        if (!toolsDisabled && body["tools"] is JsonArray toolsArr && toolsArr.Count > 0)
        {
            toolsJson = new List<string>(toolsArr.Count);
            toolParamTypes = new Dictionary<string, Dictionary<string, string>>(StringComparer.Ordinal);
            foreach (var tItem in toolsArr)
            {
                if (tItem is not JsonObject tObj) continue;
                JsonObject normTool;
                JsonObject? fnObj = tObj["function"] as JsonObject;
                if (tObj["type"] is JsonValue tv && tv.TryGetValue<string>(out var ts) && ts == "function" && fnObj != null)
                {
                    normTool = tObj;
                }
                else if (fnObj != null)
                {
                    normTool = new JsonObject { ["type"] = "function", ["function"] = fnObj.DeepClone() };
                }
                else
                {
                    fnObj = tObj;
                    normTool = new JsonObject { ["type"] = "function", ["function"] = tObj.DeepClone() };
                }
                toolsJson.Add(normTool.ToJsonString(JsonOpts));

                // Extract parameter JSON schema types for accurate XML -> JSON type coercion
                if (fnObj != null && fnObj["name"] is JsonValue fnv && fnv.TryGetValue<string>(out var fname) && !string.IsNullOrEmpty(fname))
                {
                    var pMap = new Dictionary<string, string>(StringComparer.Ordinal);
                    if (fnObj["parameters"] is JsonObject pSchema && pSchema["properties"] is JsonObject props)
                    {
                        foreach (var prop in props)
                        {
                            if (prop.Value is not JsonObject pDef) continue;
                            string? pType = null;
                            if (pDef["type"] is JsonValue ptv && ptv.TryGetValue<string>(out var pts))
                                pType = pts;
                            else if (pDef["type"] is JsonArray pta)
                            {
                                foreach (var elem in pta)
                                    if (elem is JsonValue ev && ev.TryGetValue<string>(out var es) && es != "null")
                                    { pType = es; break; }
                            }
                            if (pType != null) pMap[prop.Key] = pType;
                        }
                    }
                    toolParamTypes[fname] = pMap;
                }
            }
            if (toolsJson.Count == 0) { toolsJson = null; toolParamTypes = null; }
        }

        string? reasoningEffort = null;
        if (body["reasoning_effort"] is JsonValue rev && rev.TryGetValue<string>(out var resStr))
            reasoningEffort = resStr;
        else if (body["reasoning"] is JsonObject rObj && rObj["effort"] is JsonValue rev2 && rev2.TryGetValue<string>(out var resStr2))
            reasoningEffort = resStr2;
        if (reasoningEffort is not ("xhigh" or "high" or "low" or "off"))
            reasoningEffort = null;

        bool enableThinking = state.Opts.DefaultEnableThinking;
        if (body["enable_thinking"] is JsonValue etv && etv.TryGetValue<bool>(out bool etb))
            enableThinking = etb;
        else if (body["chat_template_kwargs"] is JsonObject kw && kw["enable_thinking"] is JsonValue ket && ket.TryGetValue<bool>(out bool ketb))
            enableThinking = ketb;
        if (reasoningEffort == "off") enableThinking = false;

        var style = ChatTemplate.StyleForArchitecture(state.Cfg.Architecture);
        string rendered;
        try
        {
            rendered = ChatTemplate.Render(messages, enableThinking, addGenerationPrompt: true, style, toolsJson, reasoningEffort);
        }
        catch (Exception ex)
        {
            await BadRequest(ex.Message).ExecuteAsync(ctx);
            return;
        }

        var promptIds = state.Tokenizer.Encode(rendered, parseSpecial: true, addSpecialTokens: false);
        int[]? sysPrefixIds = null;
        string? sysRendered = ChatTemplate.RenderSystemPrefix(messages, enableThinking, style, toolsJson, reasoningEffort);
        if (sysRendered != null)
        {
            var sysIds = state.Tokenizer.Encode(sysRendered, parseSpecial: true, addSpecialTokens: false);
            if (sysIds.Count >= 64 && sysIds.Count < promptIds.Count && PrefixMatches(promptIds, sysIds))
                sysPrefixIds = sysIds.ToArray();
        }

        int turnPrefixLen = 0;
        if (promptIds.Count >= 256)
        {
            string tpStr = ChatTemplate.Render(messages, enableThinking, addGenerationPrompt: false, style, toolsJson, reasoningEffort) + "<|im_start|>assistant\n";
            var tpIds = state.Tokenizer.Encode(tpStr, parseSpecial: true, addSpecialTokens: false);
            if (tpIds.Count >= 256 && tpIds.Count < promptIds.Count && PrefixMatches(promptIds, tpIds))
                turnPrefixLen = tpIds.Count;
        }

        await RunGeneration(ctx, state, body, promptIds.ToArray(), sysPrefixIds, turnPrefixLen,
            isChat: true, enableThinking: enableThinking,
            parseToolCalls: toolsJson != null && toolsJson.Count > 0,
            toolsCount: toolsJson?.Count ?? 0,
            toolParamTypes: toolParamTypes);
    }

    static async Task HandleCompletions(HttpContext ctx, ServerState state)
    {
        JsonObject? body;
        try
        {
            body = await JsonNode.ParseAsync(ctx.Request.Body, cancellationToken: ctx.RequestAborted) as JsonObject;
        }
        catch (Exception ex)
        {
            await BadRequest("Invalid JSON body: " + ex.Message).ExecuteAsync(ctx);
            return;
        }
        if (body == null)
        {
            await BadRequest("Request body must be a JSON object.").ExecuteAsync(ctx);
            return;
        }

        string prompt;
        if (body["prompt"] is JsonValue pv && pv.TryGetValue<string>(out var ps))
            prompt = ps;
        else if (body["prompt"] is JsonArray pa && pa.Count > 0 && pa[0] is JsonValue p0 && p0.TryGetValue<string>(out var ps0))
            prompt = ps0;
        else
        {
            await BadRequest("'prompt' must be a string.").ExecuteAsync(ctx);
            return;
        }

        var promptIds = state.Tokenizer.Encode(prompt, parseSpecial: true, addSpecialTokens: false);
        if (promptIds.Count == 0)
        {
            await BadRequest("'prompt' tokenized to 0 tokens.").ExecuteAsync(ctx);
            return;
        }

        await RunGeneration(ctx, state, body, promptIds.ToArray(), sysPrefixIds: null, turnPrefixLen: 0, isChat: false, enableThinking: false);
    }

    static bool PrefixMatches(IList<int> full, IList<int> prefix)
    {
        if (prefix.Count > full.Count) return false;
        for (int i = 0; i < prefix.Count; i++)
            if (full[i] != prefix[i]) return false;
        return true;
    }

    static int CommonPrefixLen(IList<int> a, int[] b)
    {
        int n = Math.Min(a.Count, b.Length);
        int i = 0;
        while (i < n && a[i] == b[i]) i++;
        return i;
    }

    static async Task RunGeneration(
        HttpContext ctx,
        ServerState state,
        JsonObject body,
        int[] promptIds,
        int[]? sysPrefixIds,
        int turnPrefixLen,
        bool isChat,
        bool enableThinking,
        bool parseToolCalls = false,
        int toolsCount = 0,
        Dictionary<string, Dictionary<string, string>>? toolParamTypes = null)
    {
        if (promptIds.Length >= state.Engine.MaxSeq)
        {
            await BadRequest($"Prompt ({promptIds.Length} tokens) >= max_seq ({state.Engine.MaxSeq}).").ExecuteAsync(ctx);
            return;
        }

        int reqMaxTokens = GetInt(body, "max_tokens", -1);
        if (reqMaxTokens <= 0) reqMaxTokens = GetInt(body, "max_completion_tokens", -1);
        int remaining = state.Engine.MaxSeq - promptIds.Length;
        int maxTokens = reqMaxTokens > 0 ? Math.Min(reqMaxTokens, remaining) : Math.Min(4096, remaining);

        float temperature = GetFloat(body, "temperature", 0.0f);
        float topP = Math.Clamp(GetFloat(body, "top_p", 1.0f), 1e-5f, 1.0f);
        int topK = GetInt(body, "top_k", 0);
        float minP = Math.Clamp(GetFloat(body, "min_p", 0.0f), 0.0f, 1.0f);
        float repeatPenalty = GetFloat(body, "repeat_penalty", GetFloat(body, "repetition_penalty", 1.0f));
        int seed = GetInt(body, "seed", -1);
        bool stream = GetBool(body, "stream", false);
        bool includeUsage = body["stream_options"] is JsonObject so && GetBool(so, "include_usage", false);
        bool echo = !isChat && GetBool(body, "echo", false);
        var stopStrings = ParseStop(body["stop"]);
        int maxStopLen = 0;
        foreach (var st in stopStrings) if (st.Length > maxStopLen) maxStopLen = st.Length;

        var rng = seed >= 0 ? new Random(seed) : Random.Shared;
        string reqId = (isChat ? "chatcmpl-" : "cmpl-") + Guid.NewGuid().ToString("N")[..24];
        long created = DateTimeOffset.UtcNow.ToUnixTimeSeconds();
        string reqModel = body["model"] is JsonValue mv && mv.TryGetValue<string>(out var ms) && !string.IsNullOrWhiteSpace(ms)
            ? ms : state.ModelId;
        long reqNum = Interlocked.Increment(ref state.ReqCounter);
        var ct = ctx.RequestAborted;

        await state.Gate.WaitAsync(ct);
        try
        {
            var eng = state.Engine;
            eng.BindContext();
            int pfStart = 0;
            string cacheHit = "miss";

            // 1. Live exact prefix match
            bool liveMtpOk = state.LiveMtpSynced || !(eng is IMtpEngine mCheck && mCheck.HasMtp && mCheck.MtpEnabled);
            if (liveMtpOk && state.LiveTokens.Count > 0 && state.LiveTokens.Count < promptIds.Length &&
                CommonPrefixLen(state.LiveTokens, promptIds) == state.LiveTokens.Count)
            {
                pfStart = state.LiveTokens.Count;
                cacheHit = $"live({pfStart})";
            }
            // 2. Last prompt snapshot match (exact or prefix)
            else if (state.LastPromptSnap != null &&
                     CommonPrefixLen(state.LastPromptSnap.Tokens, promptIds) == state.LastPromptSnap.Tokens.Length &&
                     (promptIds.Length > state.LastPromptSnap.Tokens.Length ||
                      (promptIds.Length == state.LastPromptSnap.Tokens.Length && state.LastPromptSnap.HasLogits)))
            {
                eng.RestoreSnapshotObj(state.LastPromptSnap.Data);
                state.LiveTokens.Clear();
                state.LiveTokens.AddRange(state.LastPromptSnap.Tokens);
                state.LiveMtpSynced = true;
                pfStart = state.LastPromptSnap.Tokens.Length;
                cacheHit = $"snap({pfStart})";
            }
            // 3. Multi-turn chat prefix snapshot match (right before <think> suffix)
            else if (state.TurnPrefixSnap != null &&
                     promptIds.Length > state.TurnPrefixSnap.Tokens.Length &&
                     CommonPrefixLen(state.TurnPrefixSnap.Tokens, promptIds) == state.TurnPrefixSnap.Tokens.Length)
            {
                eng.RestoreSnapshotObj(state.TurnPrefixSnap.Data);
                state.LiveTokens.Clear();
                state.LiveTokens.AddRange(state.TurnPrefixSnap.Tokens);
                state.LiveMtpSynced = true;
                pfStart = state.TurnPrefixSnap.Tokens.Length;
                cacheHit = $"turn({pfStart})";
            }
            // 4. System prompt snapshot match
            else if (state.SysPromptSnap != null &&
                     promptIds.Length > state.SysPromptSnap.Tokens.Length &&
                     CommonPrefixLen(state.SysPromptSnap.Tokens, promptIds) == state.SysPromptSnap.Tokens.Length)
            {
                eng.RestoreSnapshotObj(state.SysPromptSnap.Data);
                state.LiveTokens.Clear();
                state.LiveTokens.AddRange(state.SysPromptSnap.Tokens);
                state.LiveMtpSynced = true;
                pfStart = state.SysPromptSnap.Tokens.Length;
                cacheHit = $"sys({pfStart})";
            }
            else
            {
                eng.Reset();
                state.LiveTokens.Clear();
                state.LiveMtpSynced = true;
            }

            int totalDelta = promptIds.Length - pfStart;
            int deltaLen = totalDelta;
            string reqTag = $"[req #{reqNum}]";
            Console.Error.WriteLine($"{reqTag} {(isChat ? "/v1/chat/completions" : "/v1/completions")} prompt={promptIds.Length} tok (cache={cacheHit}, prefill={totalDelta}) tools={toolsCount} max_tokens={maxTokens} temp={temperature:F2} stream={stream}");

            var pfTracker = new PrefillProgressTracker(reqTag);
            var swPf = Stopwatch.StartNew();
            if (deltaLen > 0)
            {
                int baseOff = pfStart;
                // Optionally capture system-prompt checkpoint on cold prefill
                if (pfStart == 0 && sysPrefixIds != null && sysPrefixIds.Length >= state.Opts.PrefillMin)
                {
                    eng.Prefill(sysPrefixIds, state.Opts.PrefillChunk, (d, t) =>
                        pfTracker.Report(d, totalDelta));
                    state.SysPromptSnap = new CachedSnap
                    {
                        Data = eng.CaptureSnapshotObj(sysPrefixIds, includeLogits: false),
                        Tokens = (int[])sysPrefixIds.Clone(),
                        HasLogits = false,
                    };
                    pfStart = sysPrefixIds.Length;
                    deltaLen = promptIds.Length - pfStart;
                }

                if (turnPrefixLen > pfStart && turnPrefixLen - pfStart >= Math.Max(64, state.Opts.PrefillMin))
                {
                    int curBase = pfStart;
                    int[] tpSlice = promptIds[pfStart..turnPrefixLen];
                    eng.Prefill(tpSlice, state.Opts.PrefillChunk, (d, t) =>
                        pfTracker.Report(curBase - baseOff + d, totalDelta));
                    var tpToks = promptIds[..turnPrefixLen];
                    state.TurnPrefixSnap = new CachedSnap
                    {
                        Data = eng.CaptureSnapshotObj(tpToks, includeLogits: false),
                        Tokens = tpToks,
                        HasLogits = false,
                    };
                    pfStart = turnPrefixLen;
                    deltaLen = promptIds.Length - pfStart;
                }

                bool mtpPrefill = eng is IMtpEngine mEng && mEng.HasMtp && mEng.MtpEnabled;
                if ((deltaLen >= state.Opts.PrefillMin || mtpPrefill) && state.Opts.PrefillChunk > 0)
                {
                    int curBase = pfStart;
                    int[] slice = pfStart == 0 ? promptIds : promptIds[pfStart..];
                    eng.Prefill(slice, state.Opts.PrefillChunk, (d, t) =>
                        pfTracker.Report(curBase - baseOff + d, totalDelta));
                }
                else
                {
                    for (int i = pfStart; i < promptIds.Length; i++)
                    {
                        ct.ThrowIfCancellationRequested();
                        eng.ForwardToken(promptIds[i]);
                    }
                }
                eng.Sync();
                state.LiveTokens.Clear();
                state.LiveTokens.AddRange(promptIds);
                state.LiveMtpSynced = mtpPrefill;
                state.LastPromptSnap = new CachedSnap
                {
                    Data = eng.CaptureSnapshotObj(promptIds, includeLogits: true),
                    Tokens = (int[])promptIds.Clone(),
                    HasLogits = true,
                };
            }
            swPf.Stop();
            PrefillProgressTracker.LogDone(reqTag, totalDelta, promptIds.Length - totalDelta, swPf.Elapsed.TotalMilliseconds);

            if (stream)
            {
                ctx.Response.StatusCode = 200;
                ctx.Response.ContentType = "text/event-stream; charset=utf-8";
                ctx.Response.Headers["Cache-Control"] = "no-cache";
                ctx.Response.Headers["X-Accel-Buffering"] = "no";
                await ctx.Response.StartAsync(ct);

                if (isChat)
                {
                    await WriteSse(ctx, new
                    {
                        id = reqId,
                        @object = "chat.completion.chunk",
                        created,
                        model = reqModel,
                        choices = new[] { new { index = 0, delta = new { role = "assistant" }, finish_reason = (string?)null } }
                    }, ct);
                }
                else if (echo)
                {
                    string echoText = state.Tokenizer.Decode(promptIds);
                    await WriteSse(ctx, new
                    {
                        id = reqId,
                        @object = "text_completion",
                        created,
                        model = reqModel,
                        choices = new[] { new { index = 0, text = echoText, finish_reason = (string?)null } }
                    }, ct);
                }
            }

            var swGen = Stopwatch.StartNew();
            var genIds = new List<int>(Math.Min(maxTokens, 512));
            var utf8Decoder = Encoding.UTF8.GetDecoder();
            var byteBuf = new List<byte>(16);
            var charBuf = new char[64];
            var rawSb = new StringBuilder();
            var reasoningSb = new StringBuilder();
            var contentSb = new StringBuilder();
            bool inThinking = isChat && enableThinking;
            bool trimmedAfterThink = false;
            bool inToolCall = false;
            var toolCallBuf = new StringBuilder();
            var parsedToolCalls = new List<(string id, string name, string argsJson)>();
            int pendingHoldLen = maxStopLen > 1 ? maxStopLen - 1 : 0;
            var streamBuf = new StringBuilder();
            string finishReason = "length";

            void EmitDecodedSegment(string seg, bool isReasoning, List<(string text, bool reasoning)> emitted)
            {
                if (seg.Length == 0) return;
                if (isReasoning) reasoningSb.Append(seg);
                else contentSb.Append(seg);
                if (stream) emitted.Add((seg, isReasoning));
            }

            void FinalizeToolCallBlock(
                string bodyText,
                List<(string text, bool reasoning)> textBatch,
                List<(int index, string id, string name, string argsJson)> toolBatch)
            {
                if (ChatTemplate.TryParseToolCallBody(bodyText, toolParamTypes, out string fnName, out string argsJson))
                {
                    int tcIdx = parsedToolCalls.Count;
                    string callId = "call_" + Guid.NewGuid().ToString("N")[..24];
                    parsedToolCalls.Add((callId, fnName, argsJson));
                    if (stream) toolBatch.Add((tcIdx, callId, fnName, argsJson));
                }
                else
                {
                    EmitDecodedSegment("<tool_call>" + bodyText + "</tool_call>", false, textBatch);
                }
            }

            var sseBatch = new List<(string text, bool reasoning)>(4);
            var sseToolBatch = new List<(int index, string id, string name, string argsJson)>(2);
            var decTracker = new DecodeProgressTracker(reqTag, maxTokens);
            var mtp = eng as IMtpEngine;
            bool useMtp = mtp != null && mtp.HasMtp && mtp.MtpEnabled && state.Opts.MtpEnabled && temperature <= 0f && repeatPenalty == 1.0f;
            var pendingMtp = useMtp ? new Queue<int>(4) : null;

            for (int step = 0; step < maxTokens; step++)
            {
                ct.ThrowIfCancellationRequested();
                if (stream) eng.BindContext();

                int next = (pendingMtp != null && pendingMtp.Count > 0)
                    ? pendingMtp.Dequeue()
                    : SampleNext(state, temperature, topP, topK, minP, repeatPenalty, genIds, rng);
                genIds.Add(next);
                decTracker.Tick(genIds.Count);

                if (next == state.EosId || (state.EndOfTextId >= 0 && next == state.EndOfTextId))
                {
                    finishReason = "stop";
                    break;
                }

                // Decode this token cleanly via UTF8 stateful decoder
                byteBuf.Clear();
                state.Tokenizer.AppendTokenBytes(next, byteBuf);
                int charsWritten = 0;
                if (byteBuf.Count > 0)
                {
                    byte[] arr = byteBuf.ToArray();
                    charsWritten = utf8Decoder.GetChars(arr, 0, arr.Length, charBuf, 0, flush: false);
                }
                string piece = charsWritten > 0 ? new string(charBuf, 0, charsWritten) : "";

                sseBatch.Clear();
                sseToolBatch.Clear();
                bool hitStop = false;

                if (inThinking && next == state.ThinkEndId)
                {
                    // Flush any held stop buffer into reasoning before closing thinking
                    if (streamBuf.Length > 0)
                    {
                        EmitDecodedSegment(streamBuf.ToString(), true, sseBatch);
                        streamBuf.Clear();
                    }
                    inThinking = false;
                    trimmedAfterThink = false;
                }
                else if (isChat && parseToolCalls && !inThinking && state.ToolCallStartId >= 0 && next == state.ToolCallStartId)
                {
                    if (!inToolCall)
                    {
                        if (streamBuf.Length > 0)
                        {
                            EmitDecodedSegment(streamBuf.ToString(), false, sseBatch);
                            streamBuf.Clear();
                        }
                        inToolCall = true;
                        toolCallBuf.Clear();
                    }
                }
                else if (isChat && parseToolCalls && !inThinking && state.ToolCallEndId >= 0 && next == state.ToolCallEndId)
                {
                    if (inToolCall)
                    {
                        FinalizeToolCallBlock(toolCallBuf.ToString(), sseBatch, sseToolBatch);
                        toolCallBuf.Clear();
                        inToolCall = false;
                    }
                }
                else if (piece.Length > 0)
                {
                    rawSb.Append(piece);
                    if (inToolCall)
                    {
                        toolCallBuf.Append(piece);
                        string tcStr = toolCallBuf.ToString();
                        int endIdx = tcStr.IndexOf("</tool_call>", StringComparison.Ordinal);
                        if (endIdx >= 0)
                        {
                            FinalizeToolCallBlock(tcStr[..endIdx], sseBatch, sseToolBatch);
                            string after = tcStr[(endIdx + "</tool_call>".Length)..];
                            toolCallBuf.Clear();
                            inToolCall = false;
                            if (after.Length > 0) streamBuf.Append(after);
                        }
                    }
                    else
                    {
                        streamBuf.Append(piece);
                    }

                    if (!inToolCall && streamBuf.Length > 0)
                    {
                        // Handle inline "</think>" if it appeared across normal text tokens
                        if (inThinking)
                        {
                            string cur = streamBuf.ToString();
                            int ti = cur.IndexOf("</think>", StringComparison.Ordinal);
                            if (ti >= 0)
                            {
                                EmitDecodedSegment(cur[..ti], true, sseBatch);
                                streamBuf.Clear();
                                streamBuf.Append(cur[(ti + "</think>".Length)..]);
                                inThinking = false;
                                trimmedAfterThink = false;
                            }
                        }

                        if (!inThinking && !trimmedAfterThink && isChat && enableThinking)
                        {
                            while (streamBuf.Length > 0 && (streamBuf[0] == '\n' || streamBuf[0] == '\r'))
                                streamBuf.Remove(0, 1);
                            if (streamBuf.Length > 0) trimmedAfterThink = true;
                        }

                        // Check stop strings against accumulated text
                        if (stopStrings.Count > 0)
                        {
                            string cur = streamBuf.ToString();
                            int stopAt = -1;
                            foreach (var st in stopStrings)
                            {
                                int idx = cur.IndexOf(st, StringComparison.Ordinal);
                                if (idx >= 0 && (stopAt < 0 || idx < stopAt)) stopAt = idx;
                            }
                            if (stopAt >= 0)
                            {
                                if (stopAt > 0)
                                    EmitDecodedSegment(cur[..stopAt], inThinking, sseBatch);
                                streamBuf.Clear();
                                finishReason = "stop";
                                hitStop = true;
                            }
                        }

                        // Handle inline "<tool_call>...</tool_call>" if emitted as plain text tokens
                        if (!hitStop && !inThinking && isChat && parseToolCalls && streamBuf.Length > 0)
                        {
                            while (streamBuf.Length > 0)
                            {
                                string cur = streamBuf.ToString();
                                int tcIdx = cur.IndexOf("<tool_call>", StringComparison.Ordinal);
                                if (tcIdx < 0) break;
                                if (tcIdx > 0)
                                    EmitDecodedSegment(cur[..tcIdx], false, sseBatch);
                                string rest = cur[(tcIdx + "<tool_call>".Length)..];
                                streamBuf.Clear();
                                int endIdx = rest.IndexOf("</tool_call>", StringComparison.Ordinal);
                                if (endIdx >= 0)
                                {
                                    FinalizeToolCallBlock(rest[..endIdx], sseBatch, sseToolBatch);
                                    string after = rest[(endIdx + "</tool_call>".Length)..];
                                    if (after.Length > 0) streamBuf.Append(after);
                                }
                                else
                                {
                                    inToolCall = true;
                                    toolCallBuf.Clear();
                                    toolCallBuf.Append(rest);
                                    break;
                                }
                            }
                        }

                        // Emit everything except trailing holdback for stop strings / "</think>" / "<tool_call>"
                        if (!hitStop && !inToolCall)
                        {
                            int hold = pendingHoldLen;
                            if (inThinking && hold < 7) hold = 7; // len("</think>") - 1
                            else if (!inThinking && isChat && parseToolCalls && hold < 10) hold = 10; // len("<tool_call>") - 1
                            if (streamBuf.Length > hold)
                            {
                                int emitLen = streamBuf.Length - hold;
                                EmitDecodedSegment(streamBuf.ToString(0, emitLen), inThinking, sseBatch);
                                streamBuf.Remove(0, emitLen);
                            }
                        }
                    }
                }

                if (stream)
                {
                    foreach (var (txt, rsn) in sseBatch)
                        await EmitSseDelta(ctx, reqId, created, reqModel, isChat, txt, rsn, ct);
                    foreach (var tc in sseToolBatch)
                        await EmitSseToolCall(ctx, reqId, created, reqModel, tc.index, tc.id, tc.name, tc.argsJson, ct);
                    if (sseBatch.Count > 0 || sseToolBatch.Count > 0) eng.BindContext();
                }

                if (hitStop) break;

                if (step + 1 < maxTokens && eng.Pos < eng.MaxSeq)
                {
                    if (pendingMtp != null && pendingMtp.Count == 0)
                    {
                        int maxDraft = Math.Min(5, Math.Min(maxTokens - genIds.Count - 1, eng.MaxSeq - eng.Pos - 6));
                        if (maxDraft > 0)
                        {
                            var stepToks = mtp!.SpeculativeStepGreedy(next, maxDraft, state.EosId, state.EndOfTextId);
                            state.LiveTokens.Add(next);
                            for (int k = 0; k < stepToks.Length - 1; k++)
                                state.LiveTokens.Add(stepToks[k]);
                            foreach (int st in stepToks)
                                pendingMtp.Enqueue(st);
                        }
                        else
                        {
                            eng.ForwardToken(next);
                            state.LiveTokens.Add(next);
                            state.LiveMtpSynced = false;
                        }
                    }
                    else if (pendingMtp == null)
                    {
                        eng.ForwardToken(next);
                        state.LiveTokens.Add(next);
                        state.LiveMtpSynced = false;
                    }
                }
            }

            // Flush any unclosed tool call block (e.g. EOS right after </function>)
            if (inToolCall && toolCallBuf.Length > 0)
            {
                sseBatch.Clear();
                sseToolBatch.Clear();
                FinalizeToolCallBlock(toolCallBuf.ToString(), sseBatch, sseToolBatch);
                toolCallBuf.Clear();
                inToolCall = false;
                if (stream)
                {
                    foreach (var (txt, rsn) in sseBatch)
                        await EmitSseDelta(ctx, reqId, created, reqModel, isChat, txt, rsn, ct);
                    foreach (var tc in sseToolBatch)
                        await EmitSseToolCall(ctx, reqId, created, reqModel, tc.index, tc.id, tc.name, tc.argsJson, ct);
                }
            }

            // Flush any remaining buffered characters
            if (streamBuf.Length > 0)
            {
                string tail = streamBuf.ToString();
                streamBuf.Clear();
                if (inThinking) reasoningSb.Append(tail);
                else contentSb.Append(tail);
                if (stream)
                    await EmitSseDelta(ctx, reqId, created, reqModel, isChat, tail, inThinking, ct);
            }

            if (parsedToolCalls.Count > 0 && finishReason == "stop")
                finishReason = "tool_calls";

            swGen.Stop();
            double pfMs = swPf.Elapsed.TotalMilliseconds;
            double genMs = swGen.Elapsed.TotalMilliseconds;
            double pfTps = totalDelta > 0 && pfMs > 0 ? totalDelta / pfMs * 1000.0 : 0;
            double genTps = genIds.Count > 0 && genMs > 0 ? genIds.Count / genMs * 1000.0 : 0;
            DecodeProgressTracker.LogDone(reqTag, genIds.Count, promptIds.Length, pfMs, genMs);
            Console.Error.WriteLine($"{reqTag} finish={finishReason} reasoning={reasoningSb.Length}ch content={contentSb.Length}ch tool_calls={parsedToolCalls.Count}");

            int promptToks = promptIds.Length;
            int compToks = genIds.Count;
            int totalToks = promptToks + compToks;

            if (stream)
            {
                if (isChat)
                {
                    await WriteSse(ctx, new
                    {
                        id = reqId,
                        @object = "chat.completion.chunk",
                        created,
                        model = reqModel,
                        choices = new[] { new { index = 0, delta = new { }, finish_reason = finishReason } }
                    }, ct);
                }
                else
                {
                    await WriteSse(ctx, new
                    {
                        id = reqId,
                        @object = "text_completion",
                        created,
                        model = reqModel,
                        choices = new[] { new { index = 0, text = "", finish_reason = finishReason } }
                    }, ct);
                }

                if (includeUsage)
                {
                    await WriteSse(ctx, new
                    {
                        id = reqId,
                        @object = isChat ? "chat.completion.chunk" : "text_completion",
                        created,
                        model = reqModel,
                        choices = Array.Empty<object>(),
                        usage = new { prompt_tokens = promptToks, completion_tokens = compToks, total_tokens = totalToks }
                    }, ct);
                }

                await ctx.Response.WriteAsync("data: [DONE]\n\n", ct);
                await ctx.Response.Body.FlushAsync(ct);
            }
            else
            {
                if (isChat)
                {
                    string contentText = contentSb.ToString();
                    string? reasoningText = reasoningSb.Length > 0 ? reasoningSb.ToString() : null;
                    object? toolCallsArr = parsedToolCalls.Count > 0
                        ? parsedToolCalls.Select(tc => new
                        {
                            id = tc.id,
                            type = "function",
                            function = new { name = tc.name, arguments = tc.argsJson }
                        }).ToArray()
                        : null;
                    await Results.Json(new
                    {
                        id = reqId,
                        @object = "chat.completion",
                        created,
                        model = reqModel,
                        choices = new[]
                        {
                            new
                            {
                                index = 0,
                                message = new
                                {
                                    role = "assistant",
                                    content = contentText,
                                    reasoning_content = reasoningText,
                                    tool_calls = toolCallsArr,
                                },
                                finish_reason = finishReason,
                            }
                        },
                        usage = new { prompt_tokens = promptToks, completion_tokens = compToks, total_tokens = totalToks },
                        timings = new { prefill_ms = pfMs, prefill_tok_s = pfTps, decode_ms = genMs, decode_tok_s = genTps }
                    }, JsonOpts).ExecuteAsync(ctx);
                }
                else
                {
                    string outText = (echo ? state.Tokenizer.Decode(promptIds) : "") + contentSb.ToString();
                    await Results.Json(new
                    {
                        id = reqId,
                        @object = "text_completion",
                        created,
                        model = reqModel,
                        choices = new[]
                        {
                            new
                            {
                                index = 0,
                                text = outText,
                                finish_reason = finishReason,
                            }
                        },
                        usage = new { prompt_tokens = promptToks, completion_tokens = compToks, total_tokens = totalToks },
                        timings = new { prefill_ms = pfMs, prefill_tok_s = pfTps, decode_ms = genMs, decode_tok_s = genTps }
                    }, JsonOpts).ExecuteAsync(ctx);
                }
            }
        }
        finally
        {
            state.Gate.Release();
        }
    }

    static async Task EmitSseDelta(HttpContext ctx, string reqId, long created, string model, bool isChat, string text, bool isReasoning, CancellationToken ct)
    {
        if (text.Length == 0) return;
        if (isChat)
        {
            object delta = isReasoning ? new { reasoning_content = text } : new { content = text };
            await WriteSse(ctx, new
            {
                id = reqId,
                @object = "chat.completion.chunk",
                created,
                model,
                choices = new[] { new { index = 0, delta, finish_reason = (string?)null } }
            }, ct);
        }
        else
        {
            await WriteSse(ctx, new
            {
                id = reqId,
                @object = "text_completion",
                created,
                model,
                choices = new[] { new { index = 0, text, finish_reason = (string?)null } }
            }, ct);
        }
    }

    static async Task EmitSseToolCall(
        HttpContext ctx, string reqId, long created, string model,
        int index, string id, string name, string argumentsJson, CancellationToken ct)
    {
        await WriteSse(ctx, new
        {
            id = reqId,
            @object = "chat.completion.chunk",
            created,
            model,
            choices = new[]
            {
                new
                {
                    index = 0,
                    delta = new
                    {
                        tool_calls = new[]
                        {
                            new
                            {
                                index,
                                id,
                                type = "function",
                                function = new { name, arguments = argumentsJson }
                            }
                        }
                    },
                    finish_reason = (string?)null
                }
            }
        }, ct);
    }

    static async Task WriteSse(HttpContext ctx, object payload, CancellationToken ct)
    {
        string json = JsonSerializer.Serialize(payload, SseJsonOpts);
        await ctx.Response.WriteAsync("data: " + json + "\n\n", ct);
        await ctx.Response.Body.FlushAsync(ct);
    }

    static int SampleNext(
        ServerState state,
        float temperature,
        float topP,
        int topK,
        float minP,
        float repeatPenalty,
        List<int> recentTokens,
        Random rng)
    {
        if (temperature <= 0.0f || topK == 1)
            return state.Engine.GreedyNext();

        float[] logits = state.LogitsBuf;
        state.Engine.GetLogits(logits);
        int vocab = logits.Length;

        if (repeatPenalty != 1.0f && recentTokens.Count > 0)
        {
            int start = Math.Max(0, recentTokens.Count - 64);
            var seen = new HashSet<int>(64);
            for (int i = start; i < recentTokens.Count; i++)
            {
                int tid = recentTokens[i];
                if ((uint)tid < (uint)vocab && seen.Add(tid))
                    logits[tid] = logits[tid] > 0 ? logits[tid] / repeatPenalty : logits[tid] * repeatPenalty;
            }
        }

        float invT = 1.0f / temperature;
        float maxLogit = float.NegativeInfinity;
        for (int i = 0; i < vocab; i++)
        {
            float v = logits[i] * invT;
            logits[i] = v;
            if (v > maxLogit) maxLogit = v;
        }

        // Fast candidate selection: only tokens within 20 nats of maxLogit can have meaningful prob
        var cands = new List<(float prob, int id)>(256);
        float sumExp = 0.0f;
        float cutoff = maxLogit - 20.0f;
        for (int i = 0; i < vocab; i++)
        {
            float v = logits[i];
            if (v > cutoff)
            {
                float p = MathF.Exp(v - maxLogit);
                cands.Add((p, i));
                sumExp += p;
            }
        }

        if (cands.Count == 0) return state.Engine.GreedyNext();
        cands.Sort((a, b) => b.prob.CompareTo(a.prob));

        int limit = cands.Count;
        if (topK > 0 && topK < limit) limit = topK;

        if (minP > 0.0f)
        {
            float minThresh = cands[0].prob * minP;
            int k = 1;
            while (k < limit && cands[k].prob >= minThresh) k++;
            limit = k;
        }

        float cum = 0.0f;
        int keep = 0;
        for (int i = 0; i < limit; i++)
        {
            float pn = cands[i].prob / sumExp;
            cum += pn;
            keep = i + 1;
            if (topP < 1.0f && cum >= topP) break;
        }

        float keptSum = 0.0f;
        for (int i = 0; i < keep; i++) keptSum += cands[i].prob;
        double r = rng.NextDouble() * keptSum;
        double acc = 0.0;
        for (int i = 0; i < keep; i++)
        {
            acc += cands[i].prob;
            if (acc >= r) return cands[i].id;
        }
        return cands[keep - 1].id;
    }
}
