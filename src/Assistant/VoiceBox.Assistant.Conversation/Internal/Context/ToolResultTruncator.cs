using System.Text;
using VoiceBox.Core.Services.LlmService.Models;

namespace VoiceBox.Assistant.Conversation.Internal.Context;

/// <summary>
/// 对超大工具结果做 UTF-8 字符边界安全截断并保留头部预览。
/// 分别服务于当轮模型续推保护（较大上限）与跨轮历史持久化（较小上限），避免一刀切丢弃全部线索。
/// </summary>
internal static class ToolResultTruncator
{
    private const string InTurnNote =
        "This tool result exceeded the in-turn size limit and was truncated. " +
        "Inspect the preview or narrow the tool query if more detail is needed.";
    private const string PersistenceNote =
        "This tool result was truncated for context retention. " +
        "Call the tool again if the full payload is required.";

    public static ChatMessage CreateBoundedMessage(string callId, string modelResultJson, bool isError, int maxBytes, bool forPersistence)
    {
        string boundedJson = TruncateJsonIfNeeded(modelResultJson, maxBytes, forPersistence);
        return ChatMessage.ToolResult(callId, boundedJson, isError);
    }

    public static ChatMessage TruncateMessageIfNeeded(ChatMessage message, int maxBytes, bool forPersistence)
    {
        if (message.Role != ChatRole.Tool || message.Content.Count == 0)
            return message;

        ChatContent[]? updated = null;
        for (int i = 0; i < message.Content.Count; i++)
        {
            if (message.Content[i] is not ToolResultContent result)
                continue;

            string bounded = TruncateJsonIfNeeded(result.ResultJson, maxBytes, forPersistence);
            if (ReferenceEquals(bounded, result.ResultJson))
                continue;

            updated ??= message.Content.ToArray();
            updated[i] = new ToolResultContent(result.CallId, bounded, result.IsError);
        }

        return updated is null ? message : new ChatMessage(message.Role, updated);
    }

    public static string TruncateJsonIfNeeded(string json, int maxBytes, bool forPersistence)
    {
        ArgumentNullException.ThrowIfNull(json);
        if (maxBytes < 1)
            throw new ArgumentOutOfRangeException(nameof(maxBytes), "Max bytes must be >= 1.");

        // 快速路径：每个 UTF-16 char 最多编码为 3 个 UTF-8 字节，无须扫一遍计算精确字节数。
        if ((long)json.Length * 3 <= maxBytes)
            return json;

        int originalBytes = Encoding.UTF8.GetByteCount(json);
        if (originalBytes <= maxBytes)
            return json;

        string note = forPersistence ? PersistenceNote : InTurnNote;
        string metadataOnly = BuildEnvelope(originalBytes, preview: null, note);
        int envelopeOverhead = Encoding.UTF8.GetByteCount(metadataOnly) + 16; // 为 ,"preview":"" 与转义留余量
        int previewBudget = maxBytes - envelopeOverhead;
        if (previewBudget < 24)
            return metadataOnly;

        // 从剩余预算起步，若 JSON 字符串转义导致整包超限则逐次折半回退，确保最终整包 <= maxBytes。
        string preview = SliceUtf8SafePrefix(json, previewBudget);
        string candidate = BuildEnvelope(originalBytes, preview, note);
        while (preview.Length > 0 && Encoding.UTF8.GetByteCount(candidate) > maxBytes)
        {
            int nextLength = preview.Length / 2;
            if (nextLength > 0 && char.IsHighSurrogate(preview[nextLength - 1]))
                nextLength--;
            preview = nextLength > 0 ? preview[..nextLength] : string.Empty;
            candidate = preview.Length > 0 ? BuildEnvelope(originalBytes, preview, note) : metadataOnly;
        }

        return candidate;
    }

    /// <summary>按 UTF-8 字节上限截取文本前缀，保证不切断代理对或任意 Unicode 标量值。</summary>
    public static string SliceUtf8SafePrefix(string text, int maxUtf8Bytes)
    {
        if (string.IsNullOrEmpty(text) || maxUtf8Bytes <= 0)
            return string.Empty;

        int bytes = 0;
        int index = 0;
        while (index < text.Length)
        {
            int charStep = 1;
            int byteCost;
            char ch = text[index];
            if (ch <= 0x7F)
            {
                byteCost = 1;
            }
            else if (ch <= 0x7FF)
            {
                byteCost = 2;
            }
            else if (char.IsHighSurrogate(ch) && index + 1 < text.Length && char.IsLowSurrogate(text[index + 1]))
            {
                charStep = 2;
                byteCost = 4;
            }
            else
            {
                byteCost = 3;
            }

            if (bytes + byteCost > maxUtf8Bytes)
                break;

            bytes += byteCost;
            index += charStep;
        }

        return index == text.Length ? text : text[..index];
    }

    private static string BuildEnvelope(int originalBytes, string? preview, string note)
    {
        return ModelJson.Write(writer =>
        {
            writer.WriteStartObject();
            writer.WriteBoolean("__truncated", true);
            writer.WriteNumber("__originalBytes", originalBytes);
            if (!string.IsNullOrEmpty(preview))
                writer.WriteString("preview", preview);
            writer.WriteString("note", note);
            writer.WriteEndObject();
        });
    }
}
