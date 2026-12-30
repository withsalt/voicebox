using VoiceBox.Assistant.Api.Users;

namespace VoiceBox.Assistant.Api.Events;

/// <summary>当前活跃用户槽发生切换时发布（严格先于新用户的 UserSpeaking / UserSpoke / ResponseTextDelta）。</summary>
public sealed class ActiveUserChangedEventArgs : EventArgs
{
    public AssistantUserIdentity? PreviousUser { get; init; }
    public AssistantUserIdentity? CurrentUser { get; init; }
    public required ActiveUserChangeReason Reason { get; init; }
}
