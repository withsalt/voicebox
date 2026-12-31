using VoiceBox.Assistant.Api.Users;

namespace VoiceBox.Assistant.Api.Events;

public sealed class UserSpeakingEventArgs : EventArgs
{
    public required string Text { get; init; }
    public string? CommittedText { get; init; }
    public string? UncommittedText { get; init; }
    public string Language { get; init; } = string.Empty;
    public AssistantUserIdentity User { get; init; } = AssistantUserIdentity.Default;
}
