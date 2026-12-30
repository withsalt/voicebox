using VoiceBox.Assistant.Api.Users;

namespace VoiceBox.Assistant.Api.Events;

public sealed class UserSpokeEventArgs : EventArgs
{
    public required string Text { get; init; }
    public required TimeSpan SpeechDuration { get; init; }
    public AssistantSpeakerInfo Speaker { get; init; } = AssistantSpeakerInfo.Default;
}
