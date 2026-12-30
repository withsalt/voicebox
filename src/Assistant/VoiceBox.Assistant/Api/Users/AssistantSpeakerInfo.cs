using VoiceBox.Assistant.Conversation.Abstractions;

namespace VoiceBox.Assistant.Api.Users;

/// <summary>对外公开事件携带的只读轻量说话人身份信息（不含声纹向量等生物特征）。</summary>
public sealed record AssistantSpeakerInfo(string UserId, string DisplayName, string? Role, bool IsAuthenticated)
{
    public static AssistantSpeakerInfo Default { get; } = new(ConversationUser.DefaultUserId, ConversationUser.DefaultDisplayName, null, false);
}
