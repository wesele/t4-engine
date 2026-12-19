#nullable enable
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace T4Engine.Tokenization;

/// <summary>
/// Text-only subset of the GGUF chat template (tokenizer.chat_template) for this model.
/// Reproduces the jinja logic byte-exactly for system/user/assistant messages without
/// tools or vision content.
///
/// Marker conventions verified byte-exactly against the raw template (hex dump of
/// tokenizer.chat_template). Markers are built via concatenation below; names used here:
///   - IM_START / IM_END delimit every message turn.
///   - THINK_OPEN / THINK_CLOSE wrap the assistant thinking block (plain angle-bracket
///     form, NOT pipe-wrapped).
///   - TOOL_OPEN / TOOL_CLOSE delimit multi-step tool results passed as user messages;
///     the last user message matching startswith(TOOL_OPEN) + endswith(TOOL_CLOSE) is
///     skipped when computing last_query_index.
///   - Raw assistant content extraction (no reasoning_content field), guarded by
///     THINK_CLOSE-in-content:
///       reasoning = split-on-THINK_CLOSE [0], rstrip-newlines, split-on-THINK_OPEN [-1],
///                   lstrip-newlines   (close marker split FIRST)
///       content   = split-on-THINK_CLOSE [-1], lstrip-newlines
/// </summary>
public enum ChatTemplateStyle
{
    Qwen35,
    Qwen4,
}

public static class ChatTemplate
{
    private const string ImStart = "<" + "|im_start|>";
    private const string ImEnd = "<" + "|im_end|>";
    private const string Think = "<" + "think>";
    private const string ThinkEnd = "<" + "/think>";
    private const string ToolResultStart = "<" + "tool_response>";
    private const string ToolResultEnd = "<" + "/tool_response>";
    private const string ToolCallStart = "<" + "tool_call>";
    private const string ToolCallEnd = "<" + "/tool_call>";

    private static readonly JsonSerializerOptions CompactJsonOpts = new()
    {
        WriteIndented = false,
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
    };

    public static ChatTemplateStyle StyleForArchitecture(string? arch)
        => string.Equals(arch, "qwen4exp", StringComparison.Ordinal)
            ? ChatTemplateStyle.Qwen4
            : ChatTemplateStyle.Qwen35;

    public static string Render(
        IList<ChatMessage> messages,
        bool enableThinking,
        bool addGenerationPrompt,
        ChatTemplateStyle style = ChatTemplateStyle.Qwen35,
        IList<string>? toolsJson = null,
        string? reasoningEffort = null)
    {
        if (style == ChatTemplateStyle.Qwen4)
            return RenderQwen4(messages, enableThinking, addGenerationPrompt, toolsJson, reasoningEffort);
        return RenderQwen35(messages, enableThinking, addGenerationPrompt);
    }

    /// <summary>
    /// Renders the cacheable system prefix (Qwen4 effort + tools block + leading system/developer messages,
    /// or Qwen3.5 leading system message) for KV prefix caching.
    /// </summary>
    public static string? RenderSystemPrefix(
        IList<ChatMessage> messages,
        bool enableThinking,
        ChatTemplateStyle style,
        IList<string>? toolsJson = null,
        string? reasoningEffort = null)
    {
        if (messages == null || messages.Count == 0) return null;
        if (style == ChatTemplateStyle.Qwen4)
        {
            var sb = new StringBuilder();
            AppendQwen4SystemHeader(sb, enableThinking, toolsJson, reasoningEffort);
            bool anyLeadingSys = false;
            for (int i = 0; i < messages.Count; i++)
            {
                string role = messages[i].Role == "developer" ? "system" : messages[i].Role;
                if (role != "system") break;
                anyLeadingSys = true;
                sb.Append(ImStart).Append("system\n").Append(messages[i].Content).Append(ImEnd).Append('\n');
            }
            if (!anyLeadingSys && (toolsJson == null || toolsJson.Count == 0)) return null;
            return sb.ToString();
        }
        else
        {
            if (messages.Count > 1 && messages[0].Role == "system")
                return ImStart + "system\n" + messages[0].Content.Trim() + ImEnd + "\n";
            return null;
        }
    }

    private static void AppendQwen4SystemHeader(StringBuilder sb, bool enableThinking, IList<string>? toolsJson, string? reasoningEffort)
    {
        string effort = !string.IsNullOrWhiteSpace(reasoningEffort)
            ? reasoningEffort!
            : (enableThinking ? "high" : "off");
        sb.Append(ImStart).Append("system\nReasoning effort is set to ").Append(effort).Append('.');
        if (toolsJson != null && toolsJson.Count > 0)
        {
            sb.Append("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n")
              .Append("You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
            foreach (string tj in toolsJson)
                sb.Append(tj).Append('\n');
            sb.Append("</tools>\n\nIf you choose to call a function, use exactly this format:\n")
              .Append(ToolCallStart).Append("\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n").Append(ToolCallEnd);
        }
        sb.Append(ImEnd).Append('\n');
    }

    private static List<ChatMessage> ReorderQwen4ToolResults(IList<ChatMessage> messages)
    {
        var result = new List<ChatMessage>(messages.Count);
        var callIds = new List<string>();
        var pending = new List<(int pos, ChatMessage msg)>();
        bool unresolved = false;

        void FlushPending()
        {
            if (pending.Count == 0) return;
            if (!unresolved)
                pending.Sort((a, b) => a.pos.CompareTo(b.pos));
            foreach (var item in pending) result.Add(item.msg);
            pending.Clear();
            unresolved = false;
        }

        for (int i = 0; i < messages.Count; i++)
        {
            var m = messages[i];
            if (m.Role != "tool")
            {
                FlushPending();
                if (m.Role == "assistant")
                {
                    callIds.Clear();
                    if (m.ToolCalls != null)
                        foreach (var tc in m.ToolCalls)
                            if (!string.IsNullOrEmpty(tc.Id)) callIds.Add(tc.Id!);
                }
                result.Add(m);
            }
            else
            {
                int pos = -1;
                if (!string.IsNullOrEmpty(m.ToolCallId))
                {
                    for (int k = 0; k < callIds.Count; k++)
                        if (callIds[k] == m.ToolCallId) { pos = k; break; }
                }
                if (pos < 0) unresolved = true;
                pending.Add((pos, m));
            }
        }
        FlushPending();
        return result;
    }

    private static void AppendQwen4ToolCalls(StringBuilder sb, IList<ChatToolCall> toolCalls)
    {
        foreach (var tc in toolCalls)
        {
            sb.Append(ToolCallStart).Append("\n<function=").Append(tc.Name).Append(">\n");
            if (!string.IsNullOrWhiteSpace(tc.ArgumentsJson))
            {
                try
                {
                    var node = JsonNode.Parse(tc.ArgumentsJson);
                    if (node is JsonObject obj)
                    {
                        foreach (var kv in obj)
                        {
                            sb.Append("<parameter=").Append(kv.Key).Append(">\n");
                            if (kv.Value is JsonValue jv && jv.TryGetValue<string>(out var sv))
                                sb.Append(sv);
                            else if (kv.Value != null)
                                sb.Append(kv.Value.ToJsonString(CompactJsonOpts));
                            else
                                sb.Append("null");
                            sb.Append("\n</parameter>\n");
                        }
                    }
                }
                catch
                {
                    // Fallback: ignore unparseable arguments string
                }
            }
            sb.Append("</function>\n").Append(ToolCallEnd);
        }
    }

    private static string RenderQwen4(
        IList<ChatMessage> messages,
        bool enableThinking,
        bool addGenerationPrompt,
        IList<string>? toolsJson,
        string? reasoningEffort)
    {
        if (messages == null || messages.Count == 0)
            throw new ArgumentException("No messages provided.");

        var ordered = ReorderQwen4ToolResults(messages);
        var sb = new StringBuilder();
        AppendQwen4SystemHeader(sb, enableThinking, toolsJson, reasoningEffort);

        for (int i = 0; i < ordered.Count; i++)
        {
            var msg = ordered[i];
            string role = msg.Role == "developer" ? "system" : msg.Role;
            switch (role)
            {
                case "system":
                case "user":
                    sb.Append(ImStart).Append(role).Append('\n').Append(msg.Content).Append(ImEnd).Append('\n');
                    break;
                case "assistant":
                {
                    string content = msg.Content;
                    string reasoning = msg.ReasoningContent ?? "";
                    if (msg.ReasoningContent == null)
                        (reasoning, content) = ExtractReasoning(content);
                    sb.Append(ImStart).Append("assistant\n")
                      .Append(Think).Append(reasoning.Trim()).Append(ThinkEnd).Append(content.Trim());
                    if (msg.ToolCalls != null && msg.ToolCalls.Count > 0)
                        AppendQwen4ToolCalls(sb, msg.ToolCalls);
                    sb.Append(ImEnd).Append('\n');
                    break;
                }
                case "tool":
                    sb.Append(ImStart).Append("tool\n").Append(msg.Content).Append('\n').Append(ImEnd).Append('\n');
                    break;
                default:
                    throw new InvalidOperationException($"Unexpected message role '{msg.Role}'.");
            }
        }

        if (addGenerationPrompt)
        {
            string effort = !string.IsNullOrWhiteSpace(reasoningEffort)
                ? reasoningEffort!
                : (enableThinking ? "high" : "off");
            sb.Append(ImStart).Append("assistant\n").Append(Think);
            if (effort == "off") sb.Append(ThinkEnd);
        }
        return sb.ToString();
    }

    /// <summary>
    /// Parse the inner body of a Qwen4 &lt;tool_call&gt;...&lt;/tool_call&gt; block into (functionName, argumentsJson).
    /// Supports both Qwen4 XML (&lt;function=name&gt;&lt;parameter=k&gt;v&lt;/parameter&gt;&lt;/function&gt;) and JSON fallback.
    /// Uses optional toolParamTypes (funcName -&gt; paramName -&gt; jsonSchemaType) for accurate JSON typing.
    /// </summary>
    public static bool TryParseToolCallBody(
        string body,
        Dictionary<string, Dictionary<string, string>>? toolParamTypes,
        out string funcName,
        out string argsJson)
    {
        funcName = "";
        argsJson = "{}";
        if (string.IsNullOrWhiteSpace(body)) return false;
        string trimmed = body.Trim();

        // 1. Qwen4 XML format: <function=NAME> ... <parameter=K>\nV\n</parameter> ... </function>
        int fnIdx = trimmed.IndexOf("<function=", StringComparison.Ordinal);
        if (fnIdx >= 0)
        {
            int fnNameStart = fnIdx + "<function=".Length;
            int fnNameEnd = trimmed.IndexOf('>', fnNameStart);
            if (fnNameEnd < 0) return false;
            funcName = trimmed[fnNameStart..fnNameEnd].Trim();
            if (funcName.Length == 0) return false;

            int fnBodyStart = fnNameEnd + 1;
            int fnClose = trimmed.LastIndexOf("</function>", StringComparison.Ordinal);
            string fnBody = fnClose >= fnBodyStart ? trimmed[fnBodyStart..fnClose] : trimmed[fnBodyStart..];

            Dictionary<string, string>? paramTypes = null;
            toolParamTypes?.TryGetValue(funcName, out paramTypes);

            var argsObj = new JsonObject();
            int pos = 0;
            while (true)
            {
                int pStart = fnBody.IndexOf("<parameter=", pos, StringComparison.Ordinal);
                if (pStart < 0) break;
                int pNameStart = pStart + "<parameter=".Length;
                int pNameEnd = fnBody.IndexOf('>', pNameStart);
                if (pNameEnd < 0) break;
                string pName = fnBody[pNameStart..pNameEnd].Trim();
                int vStart = pNameEnd + 1;
                if (vStart < fnBody.Length && fnBody[vStart] == '\r') vStart++;
                if (vStart < fnBody.Length && fnBody[vStart] == '\n') vStart++;
                int pEnd = fnBody.IndexOf("</parameter>", vStart, StringComparison.Ordinal);
                if (pEnd < 0) pEnd = fnBody.Length;
                int vEnd = pEnd;
                if (vEnd > vStart && fnBody[vEnd - 1] == '\n') vEnd--;
                if (vEnd > vStart && fnBody[vEnd - 1] == '\r') vEnd--;
                string rawVal = fnBody[vStart..vEnd];

                string? schemaType = null;
                paramTypes?.TryGetValue(pName, out schemaType);
                argsObj[pName] = CoerceParameterValue(rawVal, schemaType);

                pos = pEnd < fnBody.Length ? pEnd + "</parameter>".Length : fnBody.Length;
            }

            argsJson = argsObj.ToJsonString(CompactJsonOpts);
            return true;
        }

        // 2. JSON fallback: {"name": "...", "arguments": {...}}
        if (trimmed.StartsWith('{'))
        {
            try
            {
                if (JsonNode.Parse(trimmed) is JsonObject obj &&
                    obj["name"] is JsonValue nv && nv.TryGetValue<string>(out var n) && !string.IsNullOrWhiteSpace(n))
                {
                    funcName = n;
                    var a = obj["arguments"];
                    if (a == null) argsJson = "{}";
                    else if (a is JsonValue av && av.TryGetValue<string>(out var asStr)) argsJson = string.IsNullOrWhiteSpace(asStr) ? "{}" : asStr;
                    else argsJson = a.ToJsonString(CompactJsonOpts);
                    return true;
                }
            }
            catch { }
        }
        return false;
    }

    private static JsonNode? CoerceParameterValue(string rawVal, string? schemaType)
    {
        if (schemaType == "string")
            return JsonValue.Create(rawVal);

        string t = rawVal.Trim();
        if (schemaType == "boolean")
        {
            if (string.Equals(t, "true", StringComparison.OrdinalIgnoreCase)) return JsonValue.Create(true);
            if (string.Equals(t, "false", StringComparison.OrdinalIgnoreCase)) return JsonValue.Create(false);
            return JsonValue.Create(rawVal);
        }
        if (schemaType == "null")
        {
            if (string.Equals(t, "null", StringComparison.OrdinalIgnoreCase) || string.Equals(t, "none", StringComparison.OrdinalIgnoreCase))
                return null;
            return JsonValue.Create(rawVal);
        }
        if (schemaType is "integer" or "number" or "array" or "object")
        {
            try
            {
                var parsed = JsonNode.Parse(t);
                if (parsed == null) return JsonValue.Create(rawVal);
                if (schemaType == "array" && parsed is JsonArray) return parsed;
                if (schemaType == "object" && parsed is JsonObject) return parsed;
                if (schemaType is "integer" or "number" && parsed is JsonValue nv && (nv.TryGetValue<long>(out _) || nv.TryGetValue<double>(out _))) return parsed;
            }
            catch { }
            return JsonValue.Create(rawVal);
        }

        // Unknown schema type: parse obvious JSON objects/arrays/booleans/null, else keep as string
        if (t == "true") return JsonValue.Create(true);
        if (t == "false") return JsonValue.Create(false);
        if (t == "null") return null;
        if ((t.StartsWith('{') && t.EndsWith('}')) || (t.StartsWith('[') && t.EndsWith(']')))
        {
            try { return JsonNode.Parse(t); } catch { }
        }
        return JsonValue.Create(rawVal);
    }

    private static string RenderQwen35(IList<ChatMessage> messages, bool enableThinking, bool addGenerationPrompt)
    {
        if (messages == null || messages.Count == 0)
            throw new ArgumentException("No messages provided.");

        var sb = new StringBuilder();

        // system message (only when first)
        if (messages[0].Role == "system")
        {
            string content = messages[0].Content.Trim();
            sb.Append(ImStart).Append("system\n").Append(content).Append(ImEnd).Append('\n');
        }

        // last_query_index: last user message that is not a multi-step tool result.
        int lastQueryIndex = -1;
        for (int i = messages.Count - 1; i >= 0; i--)
        {
            if (messages[i].Role == "user")
            {
                string c = messages[i].Content.Trim();
                if (!(c.StartsWith(ToolResultStart, StringComparison.Ordinal) && c.EndsWith(ToolResultEnd, StringComparison.Ordinal)))
                {
                    lastQueryIndex = i;
                    break;
                }
            }
        }
        if (lastQueryIndex < 0)
            throw new InvalidOperationException("No user query found in messages.");

        for (int i = 0; i < messages.Count; i++)
        {
            var msg = messages[i];
            string content = msg.Content.Trim();
            switch (msg.Role)
            {
                case "system":
                    if (i != 0) throw new InvalidOperationException("System message must be at the beginning.");
                    break;
                case "user":
                    sb.Append(ImStart).Append("user\n").Append(content).Append(ImEnd).Append('\n');
                    break;
                case "assistant":
                {
                    // jinja: reasoning_content field wins; else extract from raw content.
                    string reasoning = msg.ReasoningContent ?? "";
                    if (msg.ReasoningContent == null)
                        (reasoning, content) = ExtractReasoning(content);
                    reasoning = reasoning.Trim();
                    if (i > lastQueryIndex)
                    {
                        sb.Append(ImStart).Append("assistant\n").Append(Think).Append('\n')
                          .Append(reasoning).Append('\n').Append(ThinkEnd).Append("\n\n").Append(content);
                    }
                    else
                    {
                        sb.Append(ImStart).Append("assistant\n").Append(content);
                    }
                    sb.Append(ImEnd).Append('\n');
                    break;
                }
                default:
                    throw new InvalidOperationException($"Unexpected message role '{msg.Role}'.");
            }
        }

        if (addGenerationPrompt)
        {
            sb.Append(ImStart).Append("assistant\n");
            if (enableThinking)
                sb.Append(Think).Append('\n');
            else
                sb.Append(Think).Append("\n\n").Append(ThinkEnd).Append("\n\n");
        }

        return sb.ToString();
    }

    /// <summary>
    /// Exact mirror of the jinja extraction for raw assistant content (no reasoning_content):
    ///   guard:     THINK_CLOSE in content
    ///   reasoning: content.split(THINK_CLOSE)[0].rstrip('\n').split(THINK_OPEN)[-1].lstrip('\n')
    ///   content:   content.split(THINK_CLOSE)[-1].lstrip('\n')
    /// Note the close marker is split FIRST — opposite of intuition.
    /// </summary>
    private static (string reasoning, string remaining) ExtractReasoning(string content)
    {
        if (!content.Contains(ThinkEnd, StringComparison.Ordinal))
            return ("", content);

        string[] parts = content.Split(ThinkEnd);
        string reasoning = parts[0].TrimEnd('\n');
        string[] rparts = reasoning.Split(Think);
        reasoning = rparts[rparts.Length - 1].TrimStart('\n');
        string remaining = parts[parts.Length - 1].TrimStart('\n');
        return (reasoning, remaining);
    }
}