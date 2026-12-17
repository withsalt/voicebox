using VoiceBox.Core.Services.LLMService.Models;

namespace VoiceBox.Assistant.Conversation;

/// <summary>每个用户请求选择一次工具策略。返回 null 时沿用会话的 ToolChoice。</summary>
public interface IConversationToolChoicePolicy
{
    LlmToolChoice? Select(string userText, IReadOnlyList<LlmToolDefinition> tools);
}
