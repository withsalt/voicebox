namespace VoiceBox.Core.Services.AudioService.Buffering;

/// <summary>
/// Metadata returned from a single <see cref="AudioTrack.Write"/> call.
/// </summary>
public readonly record struct AudioWriteResult(
    AudioSegment WrittenSegment,
    AudioSegment RetainedSegment,
    long TimelineGeneration,
    bool InputDiscontinuity,
    bool TimelineReset,
    bool TruncatedToCapacity);
