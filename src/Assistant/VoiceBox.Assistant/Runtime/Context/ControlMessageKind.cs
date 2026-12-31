namespace VoiceBox.Assistant.Runtime.Context;

internal enum ControlMessageKind : byte
{
    SpeechStarted,
    SpeechAudioAvailable,
    SpeechEnded,
    CaptureDiscontinuity,
    CaptureInterrupted,
    WakeupObserved,
    WakeupFollowUpExpired,
    WakeModeChanged,
    BargeInConfirmed,
    NearEndSpeechEnded,
    PlaybackTransportStarted,
    SpeakerGateResolved,
    RecognitionStarted,
    RecognitionCompleted,
    RecognitionFailed,
    BackgroundResponseStarted,
    ResponseSpeakableStarted,
    ResponseGenerated,
    PlaybackCompleted,
    ResponseTerminated,
    TurnCompleted,
}
