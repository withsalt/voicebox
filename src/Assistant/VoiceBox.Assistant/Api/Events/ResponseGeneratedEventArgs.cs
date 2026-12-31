using VoiceBox.Assistant.Api.Users;

namespace VoiceBox.Assistant.Api.Events;

public sealed class ResponseGeneratedEventArgs : EventArgs
{
    public required string Text { get; init; }
    public AssistantUserIdentity User { get; init; } = AssistantUserIdentity.Default;
}
