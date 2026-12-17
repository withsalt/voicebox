namespace VoiceBox.Assistant.Runtime.Control.Models;

internal enum ControlMessageKind : byte
{
    SpeechStarted,
    SpeechAudioAvailable,
    SpeechEnded,
    CaptureDiscontinuity,
    WakeupObserved,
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
