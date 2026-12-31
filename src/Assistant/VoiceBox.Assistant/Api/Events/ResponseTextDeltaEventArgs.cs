using VoiceBox.Assistant.Api.Users;

namespace VoiceBox.Assistant.Api.Events;

public sealed class ResponseTextDeltaEventArgs : EventArgs
{
    public required string Text { get; init; }
    public required bool IsThinking { get; init; }
    public AssistantUserIdentity User { get; init; } = AssistantUserIdentity.Default;
}
