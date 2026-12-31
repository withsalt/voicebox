using VoiceBox.Assistant.Api.Users;

namespace VoiceBox.Assistant.Api.Events;

public sealed class ActiveUserChangedEventArgs : EventArgs
{
    public AssistantUserIdentity? PreviousUser { get; init; }
    public AssistantUserIdentity? CurrentUser { get; init; }
    public required ActiveUserChangeReason Reason { get; init; }
}
