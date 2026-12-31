using VoiceBox.Assistant.Api.Users;

namespace VoiceBox.Assistant.Api.Events;

public sealed class SpeakerRejectedEventArgs : EventArgs
{
    public required SpeakerRejectionStage Stage { get; init; }
    public required SpeakerRejectionReason Reason { get; init; }
}
