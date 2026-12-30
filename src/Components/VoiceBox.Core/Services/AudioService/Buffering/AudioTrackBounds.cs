namespace VoiceBox.Core.Services.AudioService.Buffering;

/// <summary>
/// Atomic snapshot of an <see cref="AudioTrack"/>'s current stream epoch, timeline generation, and retained sample window.
/// </summary>
public readonly record struct AudioTrackBounds(
    bool HasData,
    long StreamEpoch,
    long TimelineGeneration,
    long RetainedStartSample,
    long EndSampleExclusive,
    int CapacitySamples)
{
    public long RetainedLength => HasData && EndSampleExclusive > RetainedStartSample ? EndSampleExclusive - RetainedStartSample : 0;

    public AudioSegment RetainedSegment
        => HasData ? new AudioSegment(StreamEpoch, RetainedStartSample, EndSampleExclusive) : AudioSegment.Empty;
}
