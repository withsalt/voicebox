using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Core.Services.AudioService.Buffering;

/// <summary>
/// Half-open sample interval [StartSample, EndSampleExclusive) on one uninterrupted stream epoch.
/// Sample positions count interleaved samples, matching <see cref="CaptureRange"/>.
/// </summary>
public readonly record struct AudioSegment(long StreamEpoch, long StartSample, long EndSampleExclusive)
{
    public static AudioSegment Empty => default;

    public long Length => StartSample >= 0 && EndSampleExclusive > StartSample ? EndSampleExclusive - StartSample : 0;

    public bool IsEmpty => Length == 0;

    public bool IsValid => StreamEpoch > 0 && StartSample >= 0 && EndSampleExclusive >= StartSample;

    public bool IsNonEmpty => IsValid && EndSampleExclusive > StartSample;

    public static AudioSegment From(in CaptureRange range)
        => range.IsValid ? new AudioSegment(range.StreamEpoch, range.StartSample, range.EndSampleExclusive) : default;

    public static AudioSegment AnchorAt(long streamEpoch, long sample)
        => streamEpoch > 0 && sample >= 0 ? new AudioSegment(streamEpoch, sample, sample) : default;

    public bool IsContiguousWith(in AudioSegment next)
        => IsValid && next.IsValid && StreamEpoch == next.StreamEpoch && EndSampleExclusive == next.StartSample;

    public AudioSegment ClampStart(long minStartSample)
    {
        if (!IsValid)
            return default;
        if (minStartSample <= StartSample)
            return this;
        if (minStartSample >= EndSampleExclusive)
            return new AudioSegment(StreamEpoch, EndSampleExclusive, EndSampleExclusive);
        return this with { StartSample = minStartSample };
    }

    public AudioSegment ClampEnd(long maxEndSampleExclusive)
    {
        if (!IsValid)
            return default;
        if (maxEndSampleExclusive >= EndSampleExclusive)
            return this;
        if (maxEndSampleExclusive <= StartSample)
            return new AudioSegment(StreamEpoch, StartSample, StartSample);
        return this with { EndSampleExclusive = maxEndSampleExclusive };
    }

    /// <summary>
    /// Merges strictly contiguous or overlapping segments on the same stream epoch.
    /// Returns false on epoch mismatch, gap, or invalid segment instead of throwing.
    /// </summary>
    public bool TryMergeContiguousOrOverlapping(in AudioSegment next, out AudioSegment merged)
    {
        if (this == default)
        {
            merged = next.IsValid ? next : default;
            return next.IsValid;
        }
        if (next == default)
        {
            merged = IsValid ? this : default;
            return IsValid;
        }
        if (!IsValid || !next.IsValid || StreamEpoch != next.StreamEpoch || next.StartSample > EndSampleExclusive || StartSample > next.EndSampleExclusive)
        {
            merged = default;
            return false;
        }

        merged = new AudioSegment(StreamEpoch, Math.Min(StartSample, next.StartSample), Math.Max(EndSampleExclusive, next.EndSampleExclusive));
        return true;
    }
}
