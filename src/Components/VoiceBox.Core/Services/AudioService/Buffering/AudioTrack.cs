using System.Numerics;

namespace VoiceBox.Core.Services.AudioService.Buffering;

/// <summary>
/// Fixed-capacity single-writer, multi-reader (SWMR) audio ring track protected by a wait-free seqlock.
/// One producer writes each captured frame once; any number of readers inspect or copy ranges by <see cref="AudioSegment"/> without locking.
/// </summary>
public sealed class AudioTrack
{
    private const int ReadChunkSamples = 4096;
    private const int EnergyChunkSamples = 512;

    private readonly float[] _ring;
    private readonly int _capacity;

    // Even = stable snapshot; odd = writer active.
    private long _writeSeq;
    private bool _hasData;
    private long _streamEpoch;
    private long _timelineGeneration;
    private long _retainedStart;
    private long _endSample;

    public AudioTrack(int capacitySamples)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(capacitySamples);
        _capacity = capacitySamples;
        _ring = new float[capacitySamples];
    }

    public int CapacitySamples => _capacity;

    /// <summary>
    /// Wait-free single-writer append. Must only be called by one producer thread and never concurrently with <see cref="Reset"/>.
    /// </summary>
    public AudioWriteResult Write(ReadOnlySpan<float> audio, in AudioSegment segment, bool hasDiscontinuity = false)
    {
        if (audio.IsEmpty)
        {
            if (segment != default && (!segment.IsValid || segment.Length != 0))
                throw new ArgumentException($"Segment ({segment}) must be empty when audio is empty.", nameof(segment));

            if (hasDiscontinuity && _hasData)
            {
                Reset();
                return new AudioWriteResult(segment, AudioSegment.Empty, _timelineGeneration, true, true, false);
            }

            return new AudioWriteResult(segment, AudioSegment.Empty, _timelineGeneration, hasDiscontinuity, false, false);
        }

        if (!segment.IsNonEmpty)
            throw new ArgumentException($"Segment ({segment}) must be valid and non-empty.", nameof(segment));
        if (segment.Length != audio.Length)
            throw new ArgumentException($"Segment length ({segment.Length}) must match audio length ({audio.Length}).", nameof(segment));

        // Pre-compute all state and perform checked arithmetic before setting _writeSeq odd
        // so validation/overflow failures never leave readers spinning on an odd sequence number.
        bool timelineReset = !_hasData || hasDiscontinuity || segment.StreamEpoch != _streamEpoch || segment.StartSample != _endSample;
        long newGeneration = timelineReset ? checked(_timelineGeneration + 1) : _timelineGeneration;
        bool truncatedToCapacity = audio.Length > _capacity;
        ReadOnlySpan<float> source = truncatedToCapacity ? audio.Slice(audio.Length - _capacity, _capacity) : audio;
        long writeStart = truncatedToCapacity ? checked(segment.EndSampleExclusive - _capacity) : segment.StartSample;
        long newEnd = segment.EndSampleExclusive;
        long minRetained = checked(newEnd - _capacity);
        long newRetainedStart = timelineReset ? writeStart : Math.Max(_retainedStart, minRetained);

        int startIndex = RingIndex(writeStart);
        int firstPart = Math.Min(source.Length, _capacity - startIndex);
        int secondPart = source.Length - firstPart;

        long seq = _writeSeq;
        Volatile.Write(ref _writeSeq, seq + 1);
        Interlocked.MemoryBarrier();
        try
        {
            source.Slice(0, firstPart).CopyTo(_ring.AsSpan(startIndex, firstPart));
            if (secondPart > 0)
                source.Slice(firstPart, secondPart).CopyTo(_ring.AsSpan(0, secondPart));

            _hasData = true;
            _streamEpoch = segment.StreamEpoch;
            _timelineGeneration = newGeneration;
            _retainedStart = newRetainedStart;
            _endSample = newEnd;
        }
        finally
        {
            Interlocked.MemoryBarrier();
            Volatile.Write(ref _writeSeq, seq + 2);
        }

        var retainedWritten = new AudioSegment(segment.StreamEpoch, writeStart, newEnd);
        return new AudioWriteResult(segment, retainedWritten, newGeneration, hasDiscontinuity, timelineReset, truncatedToCapacity);
    }

    public AudioTrackBounds GetBounds()
    {
        SpinWait spin = default;
        while (true)
        {
            long seq1 = Volatile.Read(ref _writeSeq);
            if ((seq1 & 1) != 0)
            {
                spin.SpinOnce();
                continue;
            }

            Interlocked.MemoryBarrier();
            bool hasData = _hasData;
            long epoch = _streamEpoch;
            long generation = _timelineGeneration;
            long retainedStart = _retainedStart;
            long endSample = _endSample;
            Interlocked.MemoryBarrier();

            long seq2 = Volatile.Read(ref _writeSeq);
            if (seq1 == seq2)
                return new AudioTrackBounds(hasData, epoch, generation, retainedStart, endSample, _capacity);

            spin.SpinOnce();
        }
    }

    /// <summary>
    /// Clears logical track contents and advances <see cref="AudioTrackBounds.TimelineGeneration"/>.
    /// Must only be called when no writer is active (e.g., after stopping audio callbacks).
    /// </summary>
    public void Reset()
    {
        long seq = _writeSeq;
        long nextGeneration = checked(_timelineGeneration + 1);
        Volatile.Write(ref _writeSeq, seq + 1);
        Interlocked.MemoryBarrier();
        try
        {
            _hasData = false;
            _streamEpoch = 0;
            _timelineGeneration = nextGeneration;
            _retainedStart = 0;
            _endSample = 0;
        }
        finally
        {
            Interlocked.MemoryBarrier();
            Volatile.Write(ref _writeSeq, seq + 2);
        }
    }

    /// <summary>
    /// Copies the exact <paramref name="segment"/> into <paramref name="destination"/> under optimistic seqlock verification.
    /// On any non-<see cref="AudioReadStatus.Ok"/> outcome, <paramref name="samplesRead"/> is set to 0.
    /// </summary>
    public bool TryReadRange(in AudioSegment segment, long expectedGeneration, Span<float> destination, out int samplesRead, out AudioReadStatus status)
        => TryReadRange(in segment, expectedGeneration, destination, out samplesRead, out _, out status);

    internal bool TryReadRange(
        in AudioSegment segment,
        long expectedGeneration,
        Span<float> destination,
        out int samplesRead,
        out long observedGeneration,
        out AudioReadStatus status)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(expectedGeneration);

        if (!segment.IsNonEmpty)
        {
            samplesRead = 0;
            observedGeneration = 0;
            status = AudioReadStatus.OutOfRange;
            return false;
        }

        if (segment.Length > destination.Length)
            throw new ArgumentException($"Destination length ({destination.Length}) is smaller than segment length ({segment.Length}).", nameof(destination));

        int totalSamples = (int)segment.Length;
        int maxChunk = Math.Min(ReadChunkSamples, _capacity);
        long lockedGeneration = expectedGeneration;
        long cursor = segment.StartSample;
        int copied = 0;

        while (copied < totalSamples)
        {
            int chunkLen = Math.Min(maxChunk, totalSamples - copied);
            AudioReadStatus chunkStatus = TryReadSingleChunk(segment.StreamEpoch, cursor, chunkLen, ref lockedGeneration, destination.Slice(copied, chunkLen));
            if (chunkStatus != AudioReadStatus.Ok)
            {
                samplesRead = 0;
                observedGeneration = lockedGeneration;
                status = chunkStatus;
                return false;
            }

            cursor += chunkLen;
            copied += chunkLen;
        }

        samplesRead = totalSamples;
        observedGeneration = lockedGeneration;
        status = AudioReadStatus.Ok;
        return true;
    }

    /// <summary>
    /// Computes the sum of squared sample values over <paramref name="segment"/> with zero heap allocations
    /// using widened <see cref="Vector{T}"/> double accumulation. Non-finite samples are treated as 0.
    /// </summary>
    public bool TryComputeEnergy(in AudioSegment segment, long expectedGeneration, out double sumSquares, out AudioReadStatus status)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(expectedGeneration);

        if (!segment.IsNonEmpty)
        {
            sumSquares = 0.0;
            status = AudioReadStatus.OutOfRange;
            return false;
        }

        Span<float> scratch = stackalloc float[EnergyChunkSamples];
        int maxChunk = Math.Min(EnergyChunkSamples, _capacity);
        long lockedGeneration = expectedGeneration;
        long cursor = segment.StartSample;
        long remaining = segment.Length;
        double total = 0.0;

        while (remaining > 0)
        {
            int chunkLen = (int)Math.Min(maxChunk, remaining);
            Span<float> chunk = scratch.Slice(0, chunkLen);
            AudioReadStatus chunkStatus = TryReadSingleChunk(segment.StreamEpoch, cursor, chunkLen, ref lockedGeneration, chunk);
            if (chunkStatus != AudioReadStatus.Ok)
            {
                sumSquares = 0.0;
                status = chunkStatus;
                return false;
            }

            total += AccumulateSumSquares(chunk);
            cursor += chunkLen;
            remaining -= chunkLen;
        }

        sumSquares = total;
        status = AudioReadStatus.Ok;
        return true;
    }

    private AudioReadStatus TryReadSingleChunk(long streamEpoch, long startSample, int length, ref long lockedGeneration, Span<float> destination)
    {
        long endSample = checked(startSample + length);
        SpinWait spin = default;

        while (true)
        {
            long seq1 = Volatile.Read(ref _writeSeq);
            if ((seq1 & 1) != 0)
            {
                spin.SpinOnce();
                continue;
            }

            Interlocked.MemoryBarrier();
            bool hasData = _hasData;
            long currentEpoch = _streamEpoch;
            long currentGeneration = _timelineGeneration;
            long retainedStart = _retainedStart;
            long currentEnd = _endSample;

            AudioReadStatus? failure = ValidateWindow(
                hasData,
                currentEpoch,
                currentGeneration,
                retainedStart,
                currentEnd,
                streamEpoch,
                startSample,
                endSample,
                lockedGeneration);

            if (failure is null)
                CopyFromRing(startSample, destination);

            Interlocked.MemoryBarrier();
            long seq2 = Volatile.Read(ref _writeSeq);
            if (seq1 == seq2)
            {
                if (failure.HasValue)
                    return failure.Value;

                if (lockedGeneration == 0)
                    lockedGeneration = currentGeneration;
                return AudioReadStatus.Ok;
            }

            spin.SpinOnce();
        }
    }

    private static AudioReadStatus? ValidateWindow(
        bool hasData,
        long currentEpoch,
        long currentGeneration,
        long retainedStart,
        long currentEnd,
        long requestedEpoch,
        long startSample,
        long endSample,
        long lockedGeneration)
    {
        if (!hasData)
            return AudioReadStatus.Empty;
        if (currentEpoch != requestedEpoch)
            return AudioReadStatus.EpochChanged;
        if (lockedGeneration != 0 && currentGeneration != lockedGeneration)
            return AudioReadStatus.Discontinuity;
        if (startSample < retainedStart)
            return AudioReadStatus.Overrun;
        if (endSample > currentEnd)
            return AudioReadStatus.OutOfRange;
        return null;
    }

    private void CopyFromRing(long startSample, Span<float> destination)
    {
        int startIndex = RingIndex(startSample);
        int firstPart = Math.Min(destination.Length, _capacity - startIndex);
        _ring.AsSpan(startIndex, firstPart).CopyTo(destination.Slice(0, firstPart));

        int secondPart = destination.Length - firstPart;
        if (secondPart > 0)
            _ring.AsSpan(0, secondPart).CopyTo(destination.Slice(firstPart, secondPart));
    }

    private int RingIndex(long sample) => (int)(sample % _capacity);

    private static double AccumulateSumSquares(ReadOnlySpan<float> samples)
    {
        double sum = 0.0;
        int i = 0;

        if (Vector.IsHardwareAccelerated && samples.Length >= Vector<float>.Count)
        {
            int floatCount = Vector<float>.Count;
            Vector<double> accLow = Vector<double>.Zero;
            Vector<double> accHigh = Vector<double>.Zero;
            int limit = samples.Length - floatCount;
            for (; i <= limit; i += floatCount)
            {
                var vec = new Vector<float>(samples.Slice(i, floatCount));
                Vector.Widen(vec, out Vector<double> low, out Vector<double> high);
                accLow += low * low;
                accHigh += high * high;
            }

            sum = Vector.Sum(accLow) + Vector.Sum(accHigh);
        }

        for (; i < samples.Length; i++)
        {
            double value = samples[i];
            sum += value * value;
        }

        if (double.IsFinite(sum))
            return sum;

        // Rare fallback: only entered if at least one sample is NaN or Infinity (finite float^2 cannot overflow double).
        double sanitized = 0.0;
        for (int j = 0; j < samples.Length; j++)
        {
            float sample = samples[j];
            if (float.IsFinite(sample))
            {
                double value = sample;
                sanitized += value * value;
            }
        }

        return sanitized;
    }
}
