using System.Buffers;
using VoiceBox.Core.Services.SpeakerService;

namespace VoiceBox.Assistant.Modules.Speaker.Buffering;

/// <summary>
/// Worker-owned incremental 10ms FBank frame cache and slow clean-speech channel-mean tracker.
/// Eliminates redundant FFT/Mel extraction across overlapping windows and growing compacted segments,
/// supports click-free feature-space frame compaction, and supplies a running channel mean for
/// Shrinkage CMN on short utterances (200-500ms) with zero audio-thread overhead.
/// </summary>
internal sealed class SpeakerFeatureCache
{
    private const int MinChannelMeanCalibrationFrames = 20;
    private const int FullChannelMeanCalibrationFrames = 100;
    private const int MaxChannelMeanEffectiveWindow = 1500; // ~15s of active clean speech

    private readonly ISpeakerFeatureService _featureService;
    private readonly int _dim;
    private readonly int _frameLength;
    private readonly int _frameShift;
    private readonly int _ringFrameCapacity;
    private readonly float[] _ringFeatures;
    private readonly long[] _ringFrameStarts;
    private readonly float[]? _enrolledPriorMean;
    private readonly float _enrolledPriorWeightFrames;
    private readonly double[] _liveChannelMean;
    private long _streamEpoch;
    private int _timelineResetGeneration = int.MinValue;
    private int _liveChannelMeanFrames;
    private long _lastChannelMeanSample = long.MinValue;

    public SpeakerFeatureCache(
        ISpeakerFeatureService featureService,
        int timelineCapacitySamples,
        ReadOnlySpan<float> enrolledPriorMean = default,
        float enrolledPriorWeightFrames = 0f)
    {
        _featureService = featureService ?? throw new ArgumentNullException(nameof(featureService));
        _dim = featureService.FeatureDim;
        _frameLength = featureService.FrameLengthSamples;
        _frameShift = featureService.FrameShiftSamples;
        if (_dim <= 0 || _frameLength <= 0 || _frameShift <= 0)
            throw new ArgumentException("Speaker feature service reported invalid frame geometry.", nameof(featureService));

        _ringFrameCapacity = Math.Max(64, (timelineCapacitySamples + _frameShift - 1) / _frameShift + 16);
        _ringFeatures = new float[_ringFrameCapacity * _dim];
        _ringFrameStarts = new long[_ringFrameCapacity];
        _liveChannelMean = new double[_dim];
        if (enrolledPriorMean.Length == _dim && float.IsFinite(enrolledPriorWeightFrames) && enrolledPriorWeightFrames > 0f && AllFinite(enrolledPriorMean))
        {
            _enrolledPriorMean = enrolledPriorMean.ToArray();
            _enrolledPriorWeightFrames = enrolledPriorWeightFrames;
        }
        ResetRing();
    }

    public int FeatureDim => _dim;

    public int FrameLengthSamples => _frameLength;

    public int FrameShiftSamples => _frameShift;

    public int CalibratedChannelFrames => _liveChannelMeanFrames;

    public bool HasEnrolledPrior => _enrolledPriorMean is not null;

    public void Reset()
    {
        _streamEpoch = 0;
        _timelineResetGeneration = int.MinValue;
        _liveChannelMeanFrames = 0;
        _lastChannelMeanSample = long.MinValue;
        Array.Clear(_liveChannelMean);
        ResetRing();
    }

    public bool TryGetChannelMean(Span<float> destination, float baseShrinkageReferenceFrames, out float effectiveShrinkageFrames)
    {
        effectiveShrinkageFrames = 0f;
        if (destination.Length < _dim || !float.IsFinite(baseShrinkageReferenceFrames) || baseShrinkageReferenceFrames <= 0f)
            return false;

        if (_enrolledPriorMean is not null)
        {
            double priorWeight = _enrolledPriorWeightFrames;
            double liveWeight = _liveChannelMeanFrames;
            double totalWeight = priorWeight + liveWeight;
            if (totalWeight <= 0)
                return false;

            for (int d = 0; d < _dim; d++)
                destination[d] = (float)((priorWeight * _enrolledPriorMean[d] + liveWeight * _liveChannelMean[d]) / totalWeight);

            float maturity = Math.Clamp((float)(totalWeight / FullChannelMeanCalibrationFrames), 0f, 1f);
            effectiveShrinkageFrames = baseShrinkageReferenceFrames * maturity;
            return effectiveShrinkageFrames > 0f;
        }

        if (_liveChannelMeanFrames < MinChannelMeanCalibrationFrames)
            return false;

        for (int d = 0; d < _dim; d++)
            destination[d] = (float)_liveChannelMean[d];

        float liveMaturity = Math.Clamp(_liveChannelMeanFrames / (float)FullChannelMeanCalibrationFrames, 0f, 1f);
        effectiveShrinkageFrames = baseShrinkageReferenceFrames * liveMaturity;
        return effectiveShrinkageFrames > 0f;
    }

    /// <summary>
    /// Populates row-major raw FBank frames for contiguous PCM span [<paramref name="startSample"/>, <paramref name="endSampleExclusive"/>),
    /// reusing cached frames wherever available and computing only missing runs incrementally.
    /// </summary>
    public bool TryExtractContiguousFeatures(
        SpeakerAudioTimelineBuffer timeline,
        long streamEpoch,
        long startSample,
        long endSampleExclusive,
        bool updateChannelMean,
        float minFrameRms,
        float renderActiveRms,
        Span<float> destination,
        out int frameCount,
        out Models.SpeakerTimelineFailure failure,
        ReadOnlySpan<float> preloadedPcm = default,
        long preloadedStartSample = 0,
        int preloadedResetGeneration = int.MinValue)
    {
        frameCount = 0;
        failure = Models.SpeakerTimelineFailure.None;
        long totalSamples = endSampleExclusive - startSample;
        if (totalSamples < _frameLength)
            return false;

        int frames = checked((int)((totalSamples - _frameLength) / _frameShift + 1));
        if (destination.Length < checked(frames * _dim))
            return false;

        int currentResetGen = timeline.ResetGeneration;
        EnsureStream(streamEpoch, currentResetGen);
        if (!preloadedPcm.IsEmpty && (preloadedResetGeneration == int.MinValue || preloadedResetGeneration != currentResetGen))
            preloadedPcm = default;

        int idx = 0;
        while (idx < frames)
        {
            long frameStart = startSample + (long)idx * _frameShift;
            if (TryReadCachedFrame(frameStart, destination.Slice(idx * _dim, _dim)))
            {
                idx++;
                continue;
            }

            int runStart = idx;
            idx++;
            while (idx < frames && !HasCachedFrame(startSample + (long)idx * _frameShift))
                idx++;

            int runFrames = idx - runStart;
            long pcmStart = startSample + (long)runStart * _frameShift;
            int pcmLen = checked((runFrames - 1) * _frameShift + _frameLength);
            if (!ComputeAndStoreRun(
                timeline,
                streamEpoch,
                pcmStart,
                pcmLen,
                runFrames,
                updateChannelMean,
                minFrameRms,
                renderActiveRms,
                destination.Slice(runStart * _dim, runFrames * _dim),
                out failure,
                preloadedPcm,
                preloadedStartSample,
                preloadedResetGeneration))
            {
                return false;
            }
        }

        frameCount = frames;
        return true;
    }

    /// <summary>
    /// Extracts raw FBank frames only for kept 10ms frames in <paramref name="frameFlags"/> without concatenating
    /// non-contiguous waveform segments, eliminating splice discontinuities in compacted speech.
    /// </summary>
    public bool TryExtractCompactedFeatures(
        SpeakerAudioTimelineBuffer timeline,
        long streamEpoch,
        long rangeStartSample,
        long rangeEndSampleExclusive,
        ReadOnlySpan<byte> frameFlags,
        int framesToSkip,
        int maxOutputFrames,
        bool updateChannelMean,
        float minFrameRms,
        float renderActiveRms,
        Span<float> destination,
        out int writtenFrames,
        out Models.SpeakerTimelineFailure failure)
    {
        writtenFrames = 0;
        failure = Models.SpeakerTimelineFailure.None;
        if (maxOutputFrames <= 0 || destination.Length < checked(maxOutputFrames * _dim))
            return false;

        EnsureStream(streamEpoch, timeline.ResetGeneration);

        int skipped = 0;
        int f = 0;
        int totalFlags = frameFlags.Length;
        while (f < totalFlags && writtenFrames < maxOutputFrames)
        {
            if ((frameFlags[f] & SpeakerSpeechCompactor.FrameFlagKeep) == 0)
            {
                f++;
                continue;
            }

            if (skipped < framesToSkip)
            {
                skipped++;
                f++;
                continue;
            }

            // Group contiguous kept frames that fit in the timeline's frame window [fStart, fStart + _frameLength).
            int groupStart = f;
            int groupCount = 0;
            while (f < totalFlags &&
                   (frameFlags[f] & SpeakerSpeechCompactor.FrameFlagKeep) != 0 &&
                   writtenFrames + groupCount < maxOutputFrames)
            {
                long candidateStart = rangeStartSample + (long)f * _frameShift;
                if (candidateStart + _frameLength > rangeEndSampleExclusive)
                    break;
                groupCount++;
                f++;
            }

            if (groupCount == 0)
            {
                f++;
                continue;
            }

            long groupStartSample = rangeStartSample + (long)groupStart * _frameShift;
            long groupEndSample = groupStartSample + (long)(groupCount - 1) * _frameShift + _frameLength;
            if (!TryExtractContiguousFeatures(
                timeline,
                streamEpoch,
                groupStartSample,
                groupEndSample,
                updateChannelMean,
                minFrameRms,
                renderActiveRms,
                destination.Slice(writtenFrames * _dim, groupCount * _dim),
                out int extracted,
                out failure))
            {
                return false;
            }

            writtenFrames += extracted;
        }

        return writtenFrames > 0;
    }

    private bool ComputeAndStoreRun(
        SpeakerAudioTimelineBuffer timeline,
        long streamEpoch,
        long pcmStart,
        int pcmLen,
        int expectedFrames,
        bool updateChannelMean,
        float minFrameRms,
        float renderActiveRms,
        Span<float> destination,
        out Models.SpeakerTimelineFailure failure,
        ReadOnlySpan<float> preloadedPcm = default,
        long preloadedStartSample = 0,
        int preloadedResetGeneration = int.MinValue)
    {
        failure = Models.SpeakerTimelineFailure.None;
        bool hasPreloaded = !preloadedPcm.IsEmpty
            && preloadedResetGeneration != int.MinValue
            && pcmStart >= preloadedStartSample
            && pcmStart + pcmLen <= preloadedStartSample + preloadedPcm.Length;
        float[]? pcmBuffer = null;
        byte[]? rentedCleanFlags = null;
        try
        {
            int snapGen;
            ReadOnlySpan<float> pcm;
            if (hasPreloaded && timeline.ResetGeneration == preloadedResetGeneration)
            {
                snapGen = preloadedResetGeneration;
                pcm = preloadedPcm.Slice(checked((int)(pcmStart - preloadedStartSample)), pcmLen);
            }
            else
            {
                pcmBuffer = ArrayPool<float>.Shared.Rent(pcmLen);
                Span<float> snapshotSpan = pcmBuffer.AsSpan(0, pcmLen);
                if (!timeline.TrySnapshot(streamEpoch, pcmStart, pcmStart + pcmLen, snapshotSpan, out failure, out snapGen))
                    return false;
                pcm = snapshotSpan;
            }

            _featureService.ComputeRawFrameFeatures(pcm, destination, out int computed);
            if (computed < expectedFrames)
                return false;

            if (timeline.ResetGeneration != snapGen)
            {
                failure = Models.SpeakerTimelineFailure.TimelineGap;
                return false;
            }

            EnsureStream(streamEpoch, snapGen);

            int firstChannelMeanIdx = expectedFrames;
            if (updateChannelMean)
            {
                for (int i = 0; i < expectedFrames; i++)
                {
                    if (pcmStart + (long)i * _frameShift > _lastChannelMeanSample)
                    {
                        firstChannelMeanIdx = i;
                        break;
                    }
                }
            }

            int cleanCount = expectedFrames - firstChannelMeanIdx;
            Span<byte> cleanFlags = cleanCount <= 0
                ? Span<byte>.Empty
                : cleanCount <= 256
                    ? stackalloc byte[cleanCount]
                    : (rentedCleanFlags = ArrayPool<byte>.Shared.Rent(cleanCount)).AsSpan(0, cleanCount);
            if (cleanCount > 0)
            {
                timeline.ClassifyCleanActiveSpeechFrames(
                    streamEpoch,
                    pcmStart + (long)firstChannelMeanIdx * _frameShift,
                    _frameShift,
                    cleanCount,
                    minFrameRms,
                    renderActiveRms,
                    cleanFlags,
                    pcm,
                    pcmStart);
            }

            if (timeline.ResetGeneration != snapGen)
            {
                failure = Models.SpeakerTimelineFailure.TimelineGap;
                return false;
            }

            for (int i = 0; i < expectedFrames; i++)
            {
                long frameStart = pcmStart + (long)i * _frameShift;
                ReadOnlySpan<float> feat = destination.Slice(i * _dim, _dim);
                StoreFrame(frameStart, feat);

                if (i >= firstChannelMeanIdx && cleanFlags[i - firstChannelMeanIdx] != 0)
                    ObserveCleanSpeechFrame(frameStart, feat);
            }

            return true;
        }
        finally
        {
            if (rentedCleanFlags is not null)
                ArrayPool<byte>.Shared.Return(rentedCleanFlags);
            if (pcmBuffer is not null)
                ArrayPool<float>.Shared.Return(pcmBuffer);
        }
    }

    private void ObserveCleanSpeechFrame(long frameStart, ReadOnlySpan<float> feature)
    {
        for (int d = 0; d < _dim; d++)
        {
            if (!float.IsFinite(feature[d]))
                return;
        }

        int nextCount = _liveChannelMeanFrames < MaxChannelMeanEffectiveWindow ? _liveChannelMeanFrames + 1 : MaxChannelMeanEffectiveWindow;
        double weight = 1.0 / nextCount;
        for (int d = 0; d < _dim; d++)
            _liveChannelMean[d] += weight * (feature[d] - _liveChannelMean[d]);

        if (_liveChannelMeanFrames < MaxChannelMeanEffectiveWindow)
            _liveChannelMeanFrames++;
        _lastChannelMeanSample = frameStart;
    }

    private void EnsureStream(long streamEpoch, int resetGeneration)
    {
        if (_streamEpoch == streamEpoch && _timelineResetGeneration == resetGeneration)
            return;

        _streamEpoch = streamEpoch;
        _timelineResetGeneration = resetGeneration;
        _liveChannelMeanFrames = 0;
        _lastChannelMeanSample = long.MinValue;
        Array.Clear(_liveChannelMean);
        ResetRing();
    }

    private static bool AllFinite(ReadOnlySpan<float> values)
    {
        for (int i = 0; i < values.Length; i++)
        {
            if (!float.IsFinite(values[i]))
                return false;
        }
        return true;
    }

    private void ResetRing() => Array.Fill(_ringFrameStarts, long.MinValue);

    private int SlotFor(long frameStart)
    {
        long index = frameStart / _frameShift;
        int slot = (int)(index % _ringFrameCapacity);
        return slot < 0 ? slot + _ringFrameCapacity : slot;
    }

    private bool HasCachedFrame(long frameStart) => _ringFrameStarts[SlotFor(frameStart)] == frameStart;

    private bool TryReadCachedFrame(long frameStart, Span<float> destination)
    {
        int slot = SlotFor(frameStart);
        if (_ringFrameStarts[slot] != frameStart)
            return false;

        _ringFeatures.AsSpan(slot * _dim, _dim).CopyTo(destination);
        return true;
    }

    private void StoreFrame(long frameStart, ReadOnlySpan<float> feature)
    {
        int slot = SlotFor(frameStart);
        _ringFrameStarts[slot] = frameStart;
        feature.CopyTo(_ringFeatures.AsSpan(slot * _dim, _dim));
    }
}
