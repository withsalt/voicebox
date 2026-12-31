using VoiceBox.Assistant.Api.Users;

namespace VoiceBox.Assistant.Api.Events;

public sealed class ResponsePlayedEventArgs : EventArgs
{
    public required string Text { get; init; }
    public required TimeSpan Elapsed { get; init; }
    public AssistantUserIdentity User { get; init; } = AssistantUserIdentity.Default;
}
