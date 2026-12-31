using VoiceBox.Assistant.Conversation.Abstractions;

namespace VoiceBox.Assistant.Api.Users;

/// <summary>面向事件与只读快照的轻量用户身份信息。</summary>
public sealed record AssistantUserIdentity(string UserId, string DisplayName, string? Role, bool IsAuthenticated)
{
    public static AssistantUserIdentity Default { get; } = new(ConversationUser.DefaultUserId, ConversationUser.DefaultDisplayName, null, false);
}
