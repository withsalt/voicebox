using VoiceBox.Core.Services.LlmService.Models;

namespace VoiceBox.Assistant.Conversation.Internal.Context;

/// <summary>
/// 零外部依赖的中英文混合 token 启发式估算器。
/// 系数略偏保守以降低本地小窗口模型爆窗风险；在未提供自定义估算器时由 <see cref="TokenBudgetTracker"/> 依据实测 usage 自适应校准。
/// </summary>
internal sealed class HeuristicTokenEstimator : ITokenEstimator
{
    private const int PerMessageOverheadTokens = 6;
    private const int ToolCallOverheadTokens = 12;
    private const int ToolResultOverheadTokens = 10;
    private const int ImageFallbackTokens = 256;
    private const int MinAudioTokens = 128;

    public static HeuristicTokenEstimator Shared { get; } = new();

    public int EstimateMessageTokens(ChatMessage message)
    {
        ArgumentNullException.ThrowIfNull(message);
        int total = PerMessageOverheadTokens;
        IReadOnlyList<ChatContent> parts = message.Content;
        for (int i = 0; i < parts.Count; i++)
            total += EstimateContentTokens(parts[i]);
        return total;
    }

    public int EstimateTextTokens(string text)
    {
        if (string.IsNullOrEmpty(text))
            return 0;

        // 累加放大 100 倍后的权重，避免逐字符浮点累加误差与堆分配。
        // ASCII ~0.30 token/char（兼容紧凑 JSON/标点），非 ASCII（CJK 等）~0.80 token/char。
        long scaled = 0;
        for (int i = 0; i < text.Length; i++)
        {
            char ch = text[i];
            if (char.IsHighSurrogate(ch) && i + 1 < text.Length && char.IsLowSurrogate(text[i + 1]))
            {
                // 代理对代表单个增补字符（如 emoji / 生僻汉字），按 2 token 保守计。
                scaled += 200;
                i++;
                continue;
            }

            scaled += ch <= 0x7F ? 30 : 80;
        }

        return checked((int)((scaled + 99) / 100));
    }

    private int EstimateContentTokens(ChatContent content) => content switch
    {
        TextContent text => EstimateTextTokens(text.Text),
        ToolCallContent call => ToolCallOverheadTokens + EstimateTextTokens(call.ToolName) + EstimateTextTokens(call.ArgumentsJson),
        ToolResultContent result => ToolResultOverheadTokens + EstimateTextTokens(result.CallId) + EstimateTextTokens(result.ResultJson),
        ImageContent => ImageFallbackTokens,
        AudioContent audio when audio.Bytes is not null => Math.Max(MinAudioTokens, audio.Bytes.Length / 1600),
        AudioContent => MinAudioTokens,
        _ => PerMessageOverheadTokens,
    };
}
