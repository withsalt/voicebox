namespace VoiceBox.Assistant.Runtime.Publications.Models;

internal enum PublicationEventKind
{
    StateChanged,
    WakeModeChanged,
    WakeupDetected,
    UserSpeaking,
    UserSpoke,
    BargeInStateChanged,
    Faulted,
    ResponseTextDelta,
    ResponseGenerated,
    ResponsePlayed,
    ActiveUserChanged,
    SpeakerRejected,
    Drain,
}
