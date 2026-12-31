namespace VoiceBox.Assistant.Runtime.Events;

internal enum PublicationEventKind : byte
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
    TurnFence,
    Drain,
}
