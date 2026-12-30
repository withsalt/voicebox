using VoiceBox.Assistant.Api.Users;
using VoiceBox.Core.Services.WakeupService.Models;

namespace VoiceBox.Assistant.Api.Events;

public sealed class AssistantWakeupDetectedEventArgs : EventArgs
{
    public required WakeupEventArgs Wakeup { get; init; }
    public AssistantSpeakerInfo Speaker { get; init; } = AssistantSpeakerInfo.Default;
}
