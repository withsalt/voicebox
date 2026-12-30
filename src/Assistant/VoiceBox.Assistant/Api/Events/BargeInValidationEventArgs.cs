using VoiceBox.Assistant.Api.Users;

namespace VoiceBox.Assistant.Api.Events;

public sealed class BargeInValidationEventArgs : EventArgs
{
    public required BargeInValidationKind Kind { get; init; }
    public string? Reason { get; init; }
    public AssistantSpeakerInfo? Speaker { get; init; }
}
