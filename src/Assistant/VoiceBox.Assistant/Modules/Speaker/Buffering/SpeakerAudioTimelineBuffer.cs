using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.Speaker.Diagnostics;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Modules.Speaker.Buffering;

/// <summary>
/// Pre-allocated identity-audio ring keyed by interleaved source sample, paired with an
/// allocation-free 10ms frame metadata ring (render energy + optional DTD near-end/echo quality).
/// Supports zero-allocation speech/near-end compaction so short utterances and double-talk glimpses
/// are extracted without silence or echo-frame contamination.
/// </summary>
internal sealed class SpeakerAudioTimelineBuffer
{
    private const byte FlagHasDtd = 1;
    private const byte FlagIsNearEnd = 2;
    private const byte FlagIsEchoLike = 4;

    private readonly float[] _ring;
    private readonly FrameMeta[] _frameMeta;
    private readonly SpeakerNearEndFrameQuality[] _pendingNearEndQualities;
    private readonly int _sampleRate;
    private readonly int _frameSamples;
    private readonly SpeakerVerificationDiagnostics? _diagnostics;
    private readonly object _lock = new();
    private long _streamEpoch;
    private long _retainedStart;
    private long _segmentStart;
    private long _end;
    private int _gapGeneration;
    private bool _hasStream;
    private long _pendingQualityEpoch;
    private int _pendingQualityHead;
    private int _pendingQualityCount;

    public SpeakerAudioTimelineBuffer(int capacitySamples, int sampleRate, SpeakerVerificationDiagnostics? diagnostics = null)
    {
        if (capacitySamples <= 0)
            throw new ArgumentOutOfRangeException(nameof(capacitySamples));
        if (sampleRate <= 0)
            throw new ArgumentOutOfRangeException(nameof(sampleRate));
        _ring = new float[capacitySamples];
        _sampleRate = sampleRate;
        _frameSamples = Math.Max(1, sampleRate / 100);
        int frameCapacity = Math.Max(4, (capacitySamples + _frameSamples - 1) / _frameSamples + 4);
        _frameMeta = new FrameMeta[frameCapacity];
        _pendingNearEndQualities = new SpeakerNearEndFrameQuality[frameCapacity];
        ResetFrameMetaLocked();
        _diagnostics = diagnostics;
    }

    public int Capacity => _ring.Length;

    /// <summary>Incremented on every discontinuity; lets a consumer notice a gap without re-reading bounds.</summary>
    public int GapGeneration => Volatile.Read(ref _gapGeneration);

    /// <summary>
    /// Copies one identity frame and stamps per-10ms render metadata. Returns false when the frame
    /// does not match the ring format or carries no valid source range; such frames record a gap.
    /// </summary>
    public bool Append(in SpeakerCaptureFrame frame)
    {
        if (!frame.IsValid || frame.SampleRate != _sampleRate || frame.Channels != 1)
        {
            lock (_lock)
                MarkGapLocked();
            _diagnostics?.RecordInvalidFrame();
            return false;
        }

        ReadOnlySpan<float> audio = frame.Audio.Span;
        CaptureRange range = frame.SourceRange;
        float renderRms = float.IsFinite(frame.RenderRms) && frame.RenderRms > 0f ? frame.RenderRms : 0f;
        lock (_lock)
        {
            bool newStream = !_hasStream || range.StreamEpoch != _streamEpoch;
            if (newStream)
            {
                _hasStream = true;
                _streamEpoch = range.StreamEpoch;
                _retainedStart = range.StartSample;
                _segmentStart = range.StartSample;
                _end = range.StartSample;
                _gapGeneration++;
                ResetFrameMetaLocked();
                if (_pendingQualityEpoch != _streamEpoch)
                {
                    ResetPendingNearEndQualityLocked();
                }
            }
            else if (frame.HasDiscontinuity || range.StartSample != _end)
            {
                long missing = Math.Max(0, range.StartSample - _end);
                if (range.StartSample < _end)
                {
                    _retainedStart = range.StartSample;
                    _end = range.StartSample;
                    ResetFrameMetaLocked();
                    ResetPendingNearEndQualityLocked();
                }
                _segmentStart = range.StartSample;
                _gapGeneration++;
                _diagnostics?.RecordTimelineGap(missing);
            }

            long writtenStart;
            int length = audio.Length;
            if (length >= _ring.Length)
            {
                audio = audio.Slice(length - _ring.Length);
                writtenStart = range.EndSampleExclusive - _ring.Length;
                _retainedStart = writtenStart;
                CopyIn(audio, writtenStart);
            }
            else
            {
                writtenStart = range.StartSample;
                CopyIn(audio, writtenStart);
            }

            _end = range.EndSampleExclusive;
            long retentionFloor = _end - _ring.Length;
            if (_retainedStart < retentionFloor)
                _retainedStart = retentionFloor;
            StampRenderMetaLocked(writtenStart, _end, renderRms);
            ApplyPendingNearEndQualityLocked();
            _diagnostics?.RecordAppendedFrame();
            return true;
        }
    }

    /// <summary>Records per-hop DTD quality, retaining observations that precede their buffered AEC audio without allocating.</summary>
    public void RecordNearEndQuality(in SpeakerNearEndFrameQuality quality)
    {
        if (quality.EndSampleExclusive <= quality.StartSample || quality.StreamEpoch <= 0)
            return;

        lock (_lock)
        {
            if (_hasStream && quality.StreamEpoch == _streamEpoch)
            {
                StampNearEndQualityLocked(in quality);
                if (quality.EndSampleExclusive <= _end)
                {
                    return;
                }
            }

            EnqueueNearEndQualityLocked(in quality);
        }
    }

    private void StampNearEndQualityLocked(in SpeakerNearEndFrameQuality quality)
    {
        long start = Math.Max(quality.StartSample, _retainedStart);
        long end = Math.Min(quality.EndSampleExclusive, _end);
        if (end <= start)
        {
            return;
        }

        float probability = float.IsFinite(quality.NearEndProbability) ? Math.Clamp(quality.NearEndProbability, 0f, 1f) : -1f;
        float correlation = float.IsFinite(quality.PostAecRenderCorrelation) ? Math.Clamp(quality.PostAecRenderCorrelation, -1f, 1f) : float.NaN;
        byte flags = FlagHasDtd;
        if (quality.IsNearEndSpeech)
            flags |= FlagIsNearEnd;
        if (quality.IsEchoLike)
            flags |= FlagIsEchoLike;

        long firstFrame = start / _frameSamples;
        long lastFrame = (end - 1) / _frameSamples;
        for (long frameIndex = firstFrame; frameIndex <= lastFrame; frameIndex++)
        {
            int slot = FrameSlot(frameIndex);
            ref FrameMeta meta = ref _frameMeta[slot];
            float existingRenderRms = meta.FrameIndex == frameIndex ? meta.RenderRms : 0f;
            meta = new FrameMeta(frameIndex, existingRenderRms, probability, correlation, flags);
        }
    }

    private void EnqueueNearEndQualityLocked(in SpeakerNearEndFrameQuality quality)
    {
        if (_pendingQualityEpoch != quality.StreamEpoch)
        {
            ResetPendingNearEndQualityLocked();
            _pendingQualityEpoch = quality.StreamEpoch;
        }

        if (_pendingQualityCount == _pendingNearEndQualities.Length)
        {
            _pendingQualityHead = (_pendingQualityHead + 1) % _pendingNearEndQualities.Length;
            _pendingQualityCount--;
        }

        int slot = (_pendingQualityHead + _pendingQualityCount) % _pendingNearEndQualities.Length;
        _pendingNearEndQualities[slot] = quality with
        {
            StartSample = _hasStream && quality.StreamEpoch == _streamEpoch ? Math.Max(quality.StartSample, _end) : quality.StartSample,
        };
        _pendingQualityCount++;
    }

    private void ApplyPendingNearEndQualityLocked()
    {
        if (_pendingQualityEpoch != _streamEpoch)
        {
            return;
        }

        // DTD uses the pre-AEC source timeline; apply each pending interval only as its identity PCM arrives.
        int count = _pendingQualityCount;
        for (int i = 0; i < count; i++)
        {
            SpeakerNearEndFrameQuality quality = _pendingNearEndQualities[_pendingQualityHead];
            _pendingQualityHead = (_pendingQualityHead + 1) % _pendingNearEndQualities.Length;
            _pendingQualityCount--;
            StampNearEndQualityLocked(in quality);
            if (quality.EndSampleExclusive > _end)
            {
                EnqueueNearEndQualityLocked(in quality);
            }
        }
    }

    private void ResetPendingNearEndQualityLocked()
    {
        _pendingQualityEpoch = 0;
        _pendingQualityHead = 0;
        _pendingQualityCount = 0;
    }

    public bool TryGetBounds(out long streamEpoch, out long segmentStart, out long retainedStart, out long end)
    {
        lock (_lock)
        {
            streamEpoch = _streamEpoch;
            segmentStart = _segmentStart;
            retainedStart = _retainedStart;
            end = _end;
            return _hasStream;
        }
    }

    /// <summary>
    /// Copies <c>[start, end)</c> of <paramref name="streamEpoch"/> into <paramref name="destination"/>.
    /// Succeeds only when the interval lies entirely inside the current contiguous segment.
    /// </summary>
    public bool TrySnapshot(long streamEpoch, long start, long end, Span<float> destination, out SpeakerTimelineFailure failure)
    {
        if (end <= start || destination.Length < end - start)
        {
            failure = SpeakerTimelineFailure.RangeInvalid;
            return false;
        }

        lock (_lock)
        {
            failure = ClassifyLocked(streamEpoch, start, end);
            if (failure != SpeakerTimelineFailure.None)
                return false;

            CopyOut(destination.Slice(0, checked((int)(end - start))), start);
            return true;
        }
    }

    /// <summary>Summarizes near-end/render metadata for a raw window without copying PCM.</summary>
    public SpeakerCompactedAudioStats MeasureWindowStats(long streamEpoch, long start, long end, float renderActiveRms, in SpeakerWindowQuality quality)
    {
        lock (_lock)
        {
            if (ClassifyLocked(streamEpoch, start, end) != SpeakerTimelineFailure.None)
                return new SpeakerCompactedAudioStats(quality.SpeechSamples, quality.SpeechSamples, 0, float.NaN, 0f, 0f, quality);

            double nearEndProbSum = 0;
            int nearEndProbCount = 0;
            int renderActiveFrames = 0;
            int echoFrames = 0;
            int totalFrames = 0;
            long pos = start;
            while (pos < end)
            {
                int length = (int)Math.Min(_frameSamples, end - pos);
                totalFrames++;
                if (TryGetFrameMetaLocked(pos + length / 2, out FrameMeta meta))
                {
                    if (meta.RenderRms >= renderActiveRms)
                        renderActiveFrames++;
                    if ((meta.Flags & FlagHasDtd) != 0)
                    {
                        if (meta.NearEndProbability >= 0f)
                        {
                            nearEndProbSum += meta.NearEndProbability;
                            nearEndProbCount++;
                        }
                        if ((meta.Flags & FlagIsEchoLike) != 0)
                            echoFrames++;
                    }
                }
                pos += length;
            }

            float meanNearEnd = nearEndProbCount > 0 ? (float)(nearEndProbSum / nearEndProbCount) : float.NaN;
            float renderRatio = totalFrames > 0 ? renderActiveFrames / (float)totalFrames : 0f;
            float echoRatio = totalFrames > 0 ? echoFrames / (float)totalFrames : 0f;
            return new SpeakerCompactedAudioStats(quality.SpeechSamples, quality.SpeechSamples, echoFrames * _frameSamples, meanNearEnd, renderRatio, echoRatio, quality);
        }
    }

    /// <summary>Classifies an interval without copying.</summary>
    public SpeakerTimelineFailure Classify(long streamEpoch, long start, long end)
    {
        if (end <= start)
            return SpeakerTimelineFailure.RangeInvalid;
        lock (_lock)
            return ClassifyLocked(streamEpoch, start, end);
    }

    /// <summary>
    /// Counts samples in <c>[start, end)</c> belonging to 10ms frames whose RMS reaches
    /// <paramref name="minFrameRms"/>. Used for the speech-time gate; never allocates.
    /// </summary>
    public bool TryCountSpeechSamples(long streamEpoch, long start, long end, float minFrameRms, out int speechSamples, out SpeakerTimelineFailure failure)
    {
        speechSamples = 0;
        if (end <= start)
        {
            failure = SpeakerTimelineFailure.RangeInvalid;
            return false;
        }

        lock (_lock)
        {
            failure = ClassifyLocked(streamEpoch, start, end);
            if (failure != SpeakerTimelineFailure.None)
                return false;

            double minEnergy = (double)minFrameRms * minFrameRms;
            long frameStart = start;
            while (frameStart < end)
            {
                int frameLength = (int)Math.Min(_frameSamples, end - frameStart);
                speechSamples += CountFrameSpeechSamples(frameStart, frameLength, minEnergy);
                frameStart += frameLength;
            }
            return true;
        }
    }

    /// <summary>
    /// Measures compacted speech, raw speech, echo-masked speech, and silence counts inside
    /// <c>[start, end)</c> without copying PCM or allocating. Matches <see cref="TryCompactSpeech"/>.
    /// </summary>
    public bool TryMeasureCompactedSpeech(
        long streamEpoch,
        long start,
        long end,
        float minFrameRms,
        bool useNearEndMask,
        float minNearEndProbability,
        float renderActiveRms,
        out SpeakerCompactedSpeechMetrics metrics,
        out SpeakerTimelineFailure failure)
    {
        metrics = default;
        if (end <= start)
        {
            failure = SpeakerTimelineFailure.RangeInvalid;
            return false;
        }

        lock (_lock)
        {
            failure = ClassifyLocked(streamEpoch, start, end);
            if (failure != SpeakerTimelineFailure.None)
                return false;

            double minEnergy = (double)minFrameRms * minFrameRms;
            int totalFrames = checked((int)((end - start + _frameSamples - 1) / _frameSamples));
            int compactedSamples = 0;
            int rawSpeechSamples = 0;
            int echoMaskedSamples = 0;
            int silenceSamples = 0;
            bool hasDtdMask = false;

            bool prevEnergyActive = false;
            bool currEnergyActive = false;
            bool currEchoMasked = false;
            int currLength = 0;

            for (int f = 0; f <= totalFrames; f++)
            {
                bool nextEnergyActive = false;
                bool nextEchoMasked = false;
                int nextLength = 0;
                if (f < totalFrames)
                {
                    long nextStart = start + (long)f * _frameSamples;
                    nextLength = (int)Math.Min(_frameSamples, end - nextStart);
                    nextEnergyActive = IsFrameEnergyActiveLocked(nextStart, nextLength, minEnergy);
                    if (useNearEndMask && TryGetFrameMetaLocked(nextStart + nextLength / 2, out FrameMeta meta) && (meta.Flags & FlagHasDtd) != 0)
                    {
                        hasDtdMask = true;
                        nextEchoMasked = IsFrameEchoMasked(in meta, minNearEndProbability, renderActiveRms);
                    }
                }

                if (f > 0)
                {
                    bool bridge = !currEnergyActive && prevEnergyActive && nextEnergyActive;
                    if (currEnergyActive)
                    {
                        rawSpeechSamples += currLength;
                        if (currEchoMasked)
                            echoMaskedSamples += currLength;
                        else
                            compactedSamples += currLength;
                    }
                    else if (bridge && !currEchoMasked)
                    {
                        compactedSamples += currLength;
                    }
                    else
                    {
                        silenceSamples += currLength;
                    }
                }

                prevEnergyActive = currEnergyActive;
                currEnergyActive = nextEnergyActive;
                currEchoMasked = nextEchoMasked;
                currLength = nextLength;
            }

            metrics = new SpeakerCompactedSpeechMetrics(compactedSamples, rawSpeechSamples, echoMaskedSamples, silenceSamples, hasDtdMask);
            return true;
        }
    }

    /// <summary>
    /// Compacts active speech (and, when <paramref name="useNearEndMask"/> is true, non-echo near-end
    /// glimpses) from <c>[start, end)</c> into <paramref name="destination"/> in chronological order,
    /// retaining at most the newest <paramref name="maxOutputSamples"/> kept samples. Zero allocation.
    /// </summary>
    public bool TryCompactSpeech(
        long streamEpoch,
        long start,
        long end,
        float minFrameRms,
        bool useNearEndMask,
        float minNearEndProbability,
        float renderActiveRms,
        int maxOutputSamples,
        Span<float> destination,
        out SpeakerCompactedAudioStats stats,
        out SpeakerTimelineFailure failure)
    {
        stats = default;
        if (end <= start || maxOutputSamples <= 0 || destination.Length < maxOutputSamples)
        {
            failure = SpeakerTimelineFailure.RangeInvalid;
            return false;
        }

        lock (_lock)
        {
            failure = ClassifyLocked(streamEpoch, start, end);
            if (failure != SpeakerTimelineFailure.None)
                return false;

            double minEnergy = (double)minFrameRms * minFrameRms;
            int totalFrames = checked((int)((end - start + _frameSamples - 1) / _frameSamples));

            // Pass 1: measure total kept samples and echo-masked samples so we know how many early
            // kept samples to skip when the candidate exceeds maxOutputSamples.
            int totalKeptSamples = 0;
            int totalActiveSpeechSamples = 0;
            int echoMaskedSamples = 0;
            int rawSpeechFrames = 0;
            int echoMaskedFrames = 0;

            bool prevActive = false;
            bool currActive = false;
            bool currMasked = false;
            int currLen = 0;

            for (int f = 0; f <= totalFrames; f++)
            {
                bool nextActive = false;
                bool nextMasked = false;
                int nextLen = 0;
                if (f < totalFrames)
                {
                    long nextStart = start + (long)f * _frameSamples;
                    nextLen = (int)Math.Min(_frameSamples, end - nextStart);
                    nextActive = IsFrameEnergyActiveLocked(nextStart, nextLen, minEnergy);
                    if (useNearEndMask && TryGetFrameMetaLocked(nextStart + nextLen / 2, out FrameMeta meta) && (meta.Flags & FlagHasDtd) != 0)
                        nextMasked = IsFrameEchoMasked(in meta, minNearEndProbability, renderActiveRms);
                }

                if (f > 0)
                {
                    bool bridge = !currActive && prevActive && nextActive;
                    if (currActive)
                    {
                        rawSpeechFrames++;
                        if (currMasked)
                        {
                            echoMaskedFrames++;
                            echoMaskedSamples += currLen;
                        }
                        else
                        {
                            totalActiveSpeechSamples += currLen;
                            totalKeptSamples += currLen;
                        }
                    }
                    else if (bridge && !currMasked)
                    {
                        totalKeptSamples += currLen;
                    }
                }

                prevActive = currActive;
                currActive = nextActive;
                currMasked = nextMasked;
                currLen = nextLen;
            }

            if (totalKeptSamples == 0)
            {
                float emptyEchoRatio = rawSpeechFrames > 0 ? echoMaskedFrames / (float)rawSpeechFrames : 0f;
                stats = new SpeakerCompactedAudioStats(0, 0, echoMaskedSamples, float.NaN, 0f, emptyEchoRatio, SpeakerWindowQuality.Invalid);
                return true;
            }

            // Pass 2: copy the newest min(totalKeptSamples, maxOutputSamples) kept samples contiguously.
            int samplesToSkip = Math.Max(0, totalKeptSamples - maxOutputSamples);
            int written = 0;
            double energySum = 0;
            double dcSum = 0;
            double peak = 0;
            int clipped = 0;
            bool allFinite = true;
            double nearEndProbSum = 0;
            int nearEndProbCount = 0;
            int keptFrameCount = 0;
            int renderActiveKeptFrames = 0;

            prevActive = false;
            currActive = false;
            currMasked = false;
            currLen = 0;
            long currStart = start;
            FrameMeta currMeta = default;
            bool currHasMeta = false;

            for (int f = 0; f <= totalFrames; f++)
            {
                bool nextActive = false;
                bool nextMasked = false;
                int nextLen = 0;
                long nextStart = start + (long)f * _frameSamples;
                FrameMeta nextMeta = default;
                bool nextHasMeta = false;
                if (f < totalFrames)
                {
                    nextLen = (int)Math.Min(_frameSamples, end - nextStart);
                    nextActive = IsFrameEnergyActiveLocked(nextStart, nextLen, minEnergy);
                    nextHasMeta = TryGetFrameMetaLocked(nextStart + nextLen / 2, out nextMeta);
                    if (useNearEndMask && nextHasMeta && (nextMeta.Flags & FlagHasDtd) != 0)
                        nextMasked = IsFrameEchoMasked(in nextMeta, minNearEndProbability, renderActiveRms);
                }

                if (f > 0)
                {
                    bool bridge = !currActive && prevActive && nextActive;
                    bool keep = (currActive && !currMasked) || (bridge && !currMasked);
                    if (keep)
                    {
                        if (samplesToSkip >= currLen)
                        {
                            samplesToSkip -= currLen;
                        }
                        else
                        {
                            int frameOffset = samplesToSkip;
                            int copyLen = Math.Min(currLen - frameOffset, maxOutputSamples - written);
                            samplesToSkip = 0;
                            if (copyLen > 0)
                            {
                                Span<float> slice = destination.Slice(written, copyLen);
                                CopyOut(slice, currStart + frameOffset);
                                written += copyLen;
                                keptFrameCount++;
                                if (currHasMeta)
                                {
                                    if (currMeta.RenderRms >= renderActiveRms)
                                        renderActiveKeptFrames++;
                                    if ((currMeta.Flags & FlagHasDtd) != 0 && currMeta.NearEndProbability >= 0f)
                                    {
                                        nearEndProbSum += currMeta.NearEndProbability;
                                        nearEndProbCount++;
                                    }
                                }

                                for (int i = 0; i < slice.Length; i++)
                                {
                                    float sample = slice[i];
                                    if (!float.IsFinite(sample))
                                    {
                                        allFinite = false;
                                        continue;
                                    }
                                    double abs = Math.Abs(sample);
                                    if (abs > peak)
                                        peak = abs;
                                    if (abs >= SpeakerWindowQualityEvaluator.ClippingLevel)
                                        clipped++;
                                    energySum += (double)sample * sample;
                                    dcSum += sample;
                                }
                            }
                        }
                    }
                }

                prevActive = currActive;
                currActive = nextActive;
                currMasked = nextMasked;
                currLen = nextLen;
                currStart = nextStart;
                currMeta = nextMeta;
                currHasMeta = nextHasMeta;
            }

            SpeakerWindowQuality quality = written > 0 && allFinite
                ? new SpeakerWindowQuality(
                    AllFinite: true,
                    Rms: Math.Sqrt(energySum / written),
                    Peak: peak,
                    ClippingRatio: clipped / (double)written,
                    DcOffset: Math.Abs(dcSum / written),
                    SpeechRatio: 1.0,
                    SpeechSamples: written,
                    SampleCount: written)
                : SpeakerWindowQuality.Invalid;
            float meanNearEnd = nearEndProbCount > 0 ? (float)(nearEndProbSum / nearEndProbCount) : float.NaN;
            float renderRatio = keptFrameCount > 0 ? renderActiveKeptFrames / (float)keptFrameCount : 0f;
            float echoRatio = rawSpeechFrames > 0 ? echoMaskedFrames / (float)rawSpeechFrames : 0f;
            stats = new SpeakerCompactedAudioStats(written, totalActiveSpeechSamples, echoMaskedSamples, meanNearEnd, renderRatio, echoRatio, quality);
            return true;
        }
    }

    public void Clear()
    {
        lock (_lock)
        {
            _hasStream = false;
            _streamEpoch = 0;
            _retainedStart = 0;
            _segmentStart = 0;
            _end = 0;
            _gapGeneration++;
            ResetFrameMetaLocked();
            ResetPendingNearEndQualityLocked();
        }
    }

    private SpeakerTimelineFailure ClassifyLocked(long streamEpoch, long start, long end)
    {
        if (!_hasStream)
            return SpeakerTimelineFailure.NoStream;
        if (streamEpoch != _streamEpoch)
            return SpeakerTimelineFailure.StreamEpochMismatch;
        if (start < _retainedStart)
            return SpeakerTimelineFailure.AudioExpired;
        if (start < _segmentStart)
            return SpeakerTimelineFailure.TimelineGap;
        if (end > _end)
            return SpeakerTimelineFailure.NotYetAvailable;
        return SpeakerTimelineFailure.None;
    }

    private void MarkGapLocked()
    {
        if (_hasStream)
        {
            _segmentStart = _end;
            _gapGeneration++;
        }
    }

    private void ResetFrameMetaLocked()
    {
        for (int i = 0; i < _frameMeta.Length; i++)
            _frameMeta[i] = new FrameMeta(long.MinValue, 0f, -1f, float.NaN, 0);
    }

    private void StampRenderMetaLocked(long startSample, long endSampleExclusive, float renderRms)
    {
        if (endSampleExclusive <= startSample)
            return;
        long firstFrame = startSample / _frameSamples;
        long lastFrame = (endSampleExclusive - 1) / _frameSamples;
        for (long frameIndex = firstFrame; frameIndex <= lastFrame; frameIndex++)
        {
            int slot = FrameSlot(frameIndex);
            ref FrameMeta meta = ref _frameMeta[slot];
            if (meta.FrameIndex == frameIndex)
                meta = meta with { RenderRms = Math.Max(meta.RenderRms, renderRms) };
            else
                meta = new FrameMeta(frameIndex, renderRms, -1f, float.NaN, 0);
        }
    }

    private bool TryGetFrameMetaLocked(long sample, out FrameMeta meta)
    {
        long frameIndex = sample / _frameSamples;
        meta = _frameMeta[FrameSlot(frameIndex)];
        return meta.FrameIndex == frameIndex;
    }

    private int FrameSlot(long frameIndex) => (int)(((frameIndex % _frameMeta.Length) + _frameMeta.Length) % _frameMeta.Length);

    private static bool IsFrameEchoMasked(in FrameMeta meta, float minNearEndProbability, float renderActiveRms)
    {
        if ((meta.Flags & FlagIsEchoLike) != 0)
            return true;
        return (meta.Flags & FlagIsNearEnd) == 0 && meta.RenderRms >= renderActiveRms && meta.NearEndProbability >= 0f && meta.NearEndProbability < minNearEndProbability;
    }

    private void CopyIn(ReadOnlySpan<float> audio, long startSample)
    {
        int capacity = _ring.Length;
        int offset = (int)(((startSample % capacity) + capacity) % capacity);
        int first = Math.Min(audio.Length, capacity - offset);
        audio.Slice(0, first).CopyTo(_ring.AsSpan(offset, first));
        if (first < audio.Length)
            audio.Slice(first).CopyTo(_ring.AsSpan(0, audio.Length - first));
    }

    private void CopyOut(Span<float> destination, long startSample)
    {
        int capacity = _ring.Length;
        int offset = (int)(((startSample % capacity) + capacity) % capacity);
        int first = Math.Min(destination.Length, capacity - offset);
        _ring.AsSpan(offset, first).CopyTo(destination.Slice(0, first));
        if (first < destination.Length)
            _ring.AsSpan(0, destination.Length - first).CopyTo(destination.Slice(first));
    }

    private bool IsFrameEnergyActiveLocked(long start, int length, double minEnergy) => CountFrameSpeechSamples(start, length, minEnergy) > 0;

    private int CountFrameSpeechSamples(long start, int length, double minEnergy)
    {
        int capacity = _ring.Length;
        int offset = (int)(((start % capacity) + capacity) % capacity);
        int firstLength = Math.Min(length, capacity - offset);
        (double energy, int count) = MeasureEnergy(_ring.AsSpan(offset, firstLength), 0);
        (double totalEnergy, int remainingCount) = MeasureEnergy(_ring.AsSpan(0, length - firstLength), energy);
        int totalCount = count + remainingCount;
        return totalCount > 0 && totalEnergy / totalCount >= minEnergy ? totalCount : 0;
    }

    private static (double Energy, int Count) MeasureEnergy(ReadOnlySpan<float> samples, double energy)
    {
        int count = 0;
        foreach (float value in samples)
        {
            if (float.IsFinite(value))
            {
                energy += (double)value * value;
                count++;
            }
        }
        return (energy, count);
    }

    private readonly record struct FrameMeta(long FrameIndex, float RenderRms, float NearEndProbability, float PostAecRenderCorrelation, byte Flags);
}
