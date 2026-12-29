namespace VoiceBox.Assistant.Modules.Speaker.Streaming;

/// <summary>Atomic point-in-time snapshot of the streaming speaker lane timeline watermarks.</summary>
internal readonly record struct StreamingLaneBounds(
    bool HasStream,
    long StreamEpoch,
    long SegmentStart,
    long RetainedStart,
    long RawPcmEnd,
    long EncodedWatermark,
    int PrimaryResetGen,
    int LinearResetGen,
    bool HasLinearStream,
    bool IsStarted);
