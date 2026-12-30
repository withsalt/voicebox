namespace VoiceBox.Assistant.Runtime.Publications.Models;

internal enum PublicationEventKind
{
    StateChanged,
    WakeModeChanged,
    WakeupDetected,
    UserSpeaking,
    UserSpoke,
    BargeInValidation,
    Faulted,
    AssistantText,
    AssistantResponseGenerated,
    AssistantReplied,
    ActiveUserChanged,
    SpeakerRejected,
    Drain,
}
