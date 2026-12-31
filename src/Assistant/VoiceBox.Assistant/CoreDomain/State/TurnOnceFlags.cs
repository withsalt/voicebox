namespace VoiceBox.Assistant.CoreDomain.State;

[Flags]
internal enum TurnOnceFlags
{
    None = 0,
    RecognitionReady = 1 << 0,
    RecognitionCompleted = 1 << 1,
    ResponseGenerated = 1 << 2,
    PlaybackStarted = 1 << 3,
    ResponsePlayed = 1 << 4,
    TurnCompleted = 1 << 5,
}
