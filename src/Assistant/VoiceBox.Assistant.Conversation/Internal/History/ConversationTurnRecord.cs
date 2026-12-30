using VoiceBox.Core.Services.LLMService.Models;

namespace VoiceBox.Assistant.Conversation.Internal.History;

internal sealed record ConversationTurnRecord(
    long TurnId,
    Guid RequestId,
    ChatMessage UserMessage,
    ChatMessage? AssistantMessage,
    IReadOnlyList<ToolAuditRecord> ToolActivity,
    IReadOnlyList<ChatMessage> BackgroundAssistantMessages,
    DateTimeOffset CommittedAtUtc = default,
    int RawBaseTokens = 0,
    int RawToolTokens = 0)
{
    /// <summary>前台工具交互消息（位于 UserMessage 与 AssistantMessage 之间）。</summary>
    public IReadOnlyList<ChatMessage> ToolMessages { get; init; } = Array.Empty<ChatMessage>();

    /// <summary>后台工具交互消息（位于 AssistantMessage 之后、BackgroundAssistantMessages 之前）。</summary>
    public IReadOnlyList<ChatMessage> BackgroundToolMessages { get; init; } = Array.Empty<ChatMessage>();
}
