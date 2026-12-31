using VoiceBox.Assistant.Api.Users;

namespace VoiceBox.Assistant.Api.Events;

public sealed class BargeInStateChangedEventArgs : EventArgs
{
    public required BargeInStage Stage { get; init; }
    public BargeInAcceptReason? Reason { get; init; }
    public AssistantUserIdentity? User { get; init; }
}
