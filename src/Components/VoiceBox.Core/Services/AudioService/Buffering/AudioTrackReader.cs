namespace VoiceBox.Core.Services.AudioService.Buffering;

/// <summary>
/// Single-consumer streaming cursor over an <see cref="AudioTrack"/>.
/// Not thread-safe across multiple concurrent callers on the same reader instance.
/// </summary>
public sealed class AudioTrackReader
{
    private bool _isPositioned;
    private long _streamEpoch;
    private long _timelineGeneration;
    private long _nextSample;

    public AudioTrackReader(AudioTrack track)
    {
        Track = track ?? throw new ArgumentNullException(nameof(track));
    }

    public AudioTrack Track { get; }

    public bool IsPositioned => _isPositioned;

    public long StreamEpoch => _streamEpoch;

    public long TimelineGeneration => _timelineGeneration;

    public long NextSample => _nextSample;

    /// <summary>
    /// Anchors the cursor at exact (<paramref name="streamEpoch"/>, <paramref name="startSample"/>)
    /// and binds it to the track's current <see cref="AudioTrackBounds.TimelineGeneration"/>.
    /// </summary>
    public AudioReadStatus Seek(long streamEpoch, long startSample, out long boundGeneration)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(streamEpoch);
        ArgumentOutOfRangeException.ThrowIfNegative(startSample);

        AudioTrackBounds bounds = Track.GetBounds();
        if (!bounds.HasData)
        {
            boundGeneration = 0;
            return AudioReadStatus.Empty;
        }
        if (bounds.StreamEpoch != streamEpoch)
        {
            boundGeneration = 0;
            return AudioReadStatus.EpochChanged;
        }
        if (startSample < bounds.RetainedStartSample)
        {
            boundGeneration = 0;
            return AudioReadStatus.Overrun;
        }
        if (startSample > bounds.EndSampleExclusive)
        {
            boundGeneration = 0;
            return AudioReadStatus.OutOfRange;
        }

        _isPositioned = true;
        _streamEpoch = streamEpoch;
        _timelineGeneration = bounds.TimelineGeneration;
        _nextSample = startSample;
        boundGeneration = bounds.TimelineGeneration;
        return AudioReadStatus.Ok;
    }

    /// <summary>
    /// Anchors the cursor at the track's current tail (<see cref="AudioTrackBounds.EndSampleExclusive"/>).
    /// Leaves <see cref="IsPositioned"/> false if the track is currently empty.
    /// </summary>
    public AudioTrackBounds SeekToLatest()
    {
        AudioTrackBounds bounds = Track.GetBounds();
        if (bounds.HasData)
        {
            _isPositioned = true;
            _streamEpoch = bounds.StreamEpoch;
            _timelineGeneration = bounds.TimelineGeneration;
            _nextSample = bounds.EndSampleExclusive;
        }
        else
        {
            _isPositioned = false;
            _streamEpoch = 0;
            _timelineGeneration = 0;
            _nextSample = 0;
        }

        return bounds;
    }

    public void Reset()
    {
        _isPositioned = false;
        _streamEpoch = 0;
        _timelineGeneration = 0;
        _nextSample = 0;
    }

    /// <summary>
    /// Reads up to <paramref name="destination"/>.Length newly available contiguous samples starting at <see cref="NextSample"/>.
    /// Returns <see cref="AudioReadStatus.Empty"/> when caught up. Never advances <see cref="NextSample"/> on non-Ok status.
    /// </summary>
    public AudioReadStatus TryReadNext(Span<float> destination, out AudioSegment segment, out int samplesRead)
        => TryReadUpTo(long.MaxValue, destination, out segment, out samplesRead);

    /// <summary>
    /// Reads up to Min(<paramref name="destination"/>.Length, <paramref name="maxEndSampleExclusive"/> - <see cref="NextSample"/>)
    /// newly available contiguous samples.
    /// Returns <see cref="AudioReadStatus.Empty"/> when <see cref="NextSample"/> &gt;= <paramref name="maxEndSampleExclusive"/>.
    /// </summary>
    public AudioReadStatus TryReadUpTo(long maxEndSampleExclusive, Span<float> destination, out AudioSegment segment, out int samplesRead)
    {
        if (destination.IsEmpty)
            throw new ArgumentException("Destination buffer cannot be empty.", nameof(destination));

        if (!_isPositioned)
        {
            segment = AudioSegment.Empty;
            samplesRead = 0;
            return AudioReadStatus.OutOfRange;
        }

        if (_nextSample >= maxEndSampleExclusive)
        {
            segment = AudioSegment.Empty;
            samplesRead = 0;
            return AudioReadStatus.Empty;
        }

        AudioTrackBounds bounds = Track.GetBounds();
        if (!bounds.HasData)
        {
            segment = AudioSegment.Empty;
            samplesRead = 0;
            return AudioReadStatus.Empty;
        }
        if (bounds.StreamEpoch != _streamEpoch)
        {
            segment = AudioSegment.Empty;
            samplesRead = 0;
            return AudioReadStatus.EpochChanged;
        }
        if (bounds.TimelineGeneration != _timelineGeneration)
        {
            segment = AudioSegment.Empty;
            samplesRead = 0;
            return AudioReadStatus.Discontinuity;
        }
        if (_nextSample < bounds.RetainedStartSample)
        {
            segment = AudioSegment.Empty;
            samplesRead = 0;
            return AudioReadStatus.Overrun;
        }
        if (_nextSample > bounds.EndSampleExclusive)
        {
            segment = AudioSegment.Empty;
            samplesRead = 0;
            return AudioReadStatus.OutOfRange;
        }
        if (_nextSample == bounds.EndSampleExclusive)
        {
            segment = AudioSegment.Empty;
            samplesRead = 0;
            return AudioReadStatus.Empty;
        }

        long targetEnd = Math.Min(bounds.EndSampleExclusive, maxEndSampleExclusive);
        int toRead = (int)Math.Min(destination.Length, targetEnd - _nextSample);
        var requested = new AudioSegment(_streamEpoch, _nextSample, checked(_nextSample + toRead));

        if (!Track.TryReadRange(in requested, _timelineGeneration, destination.Slice(0, toRead), out samplesRead, out AudioReadStatus status))
        {
            segment = AudioSegment.Empty;
            samplesRead = 0;
            return status;
        }

        _nextSample = requested.EndSampleExclusive;
        segment = requested;
        return AudioReadStatus.Ok;
    }

    /// <summary>
    /// Reads an exact <paramref name="segment"/> (verifying <paramref name="expectedGeneration"/> if non-zero).
    /// On <see cref="AudioReadStatus.Ok"/>, positions the reader at <paramref name="segment"/>.EndSampleExclusive.
    /// On any non-Ok status, <paramref name="samplesRead"/> is 0 and cursor state is unchanged.
    /// </summary>
    public AudioReadStatus TryReadExact(in AudioSegment segment, long expectedGeneration, Span<float> destination, out int samplesRead)
    {
        if (!Track.TryReadRange(in segment, expectedGeneration, destination, out samplesRead, out long observedGeneration, out AudioReadStatus status))
            return status;

        _isPositioned = true;
        _streamEpoch = segment.StreamEpoch;
        _timelineGeneration = observedGeneration;
        _nextSample = segment.EndSampleExclusive;
        return AudioReadStatus.Ok;
    }
}
