using VoiceBox.Assistant.Conversation.Abstractions;

namespace VoiceBox.Assistant.Api.Users;

/// <summary>对外公开事件与门面属性携带的只读轻量用户身份标识（不含声纹向量等生物特征）。</summary>
public sealed record AssistantUserIdentity(string UserId, string DisplayName, string? Role, bool IsAuthenticated)
{
    public static AssistantUserIdentity Default { get; } = new(ConversationUser.DefaultUserId, ConversationUser.DefaultDisplayName, null, false);
}
