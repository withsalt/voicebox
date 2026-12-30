using VoiceBox.Core.Services.LlmService.Models;

namespace VoiceBox.Assistant.Conversation;

/// <summary>
/// 估算消息与纯文本所占用的 token 数量，用于上下文预算控制与压缩触发决策。
/// </summary>
public interface ITokenEstimator
{
    int EstimateMessageTokens(ChatMessage message);

    int EstimateTextTokens(string text);
}
