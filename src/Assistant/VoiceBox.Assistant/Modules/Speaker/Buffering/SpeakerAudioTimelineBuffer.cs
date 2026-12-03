using System.Buffers;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.Speaker.Diagnostics;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Modules.Speaker.Buffering;

/// <summary>
/// Pre-allocated identity-audio ring keyed by interleaved source sample, paired with a
/// <see cref="NearEndQualityRing"/> for 10ms render/DTD metadata. Supports zero-allocation
/// speech/near-end compaction so short utterances and double-talk glimpses are extracted without
/// silence or echo-frame contamination.
/// </summary>
internal sealed class SpeakerAudioTimelineBuffer
{
    private const int StackFrameFlagLimit = 1024;
    private const byte FrameFlagActive = 1;
    private const byte FrameFlagEchoMasked = 2;
    private const byte FrameFlagKeep = 4;

    private readonly float[] _ring;
    private readonly NearEndQualityRing _qualityRing;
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

    public SpeakerAudioTimelineBuffer(int capacitySamples, int sampleRate, SpeakerVerificationDiagnostics? diagnostics = null)
    {
        if (capacitySamples <= 0)
            throw new ArgumentOutOfRangeException(nameof(capacitySamples));
        if (sampleRate <= 0)
            throw new ArgumentOutOfRangeException(nameof(sampleRate));

        _ring = new float[capacitySamples];
        _sampleRate = sampleRate;
        _frameSamples = Math.Max(1, sampleRate / 100);
        _qualityRing = new NearEndQualityRing(capacitySamples, _frameSamples);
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
                _qualityRing.ResetFrames();
                _qualityRing.ResetPendingIfEpochMismatch(_streamEpoch);
            }
            else if (frame.HasDiscontinuity || range.StartSample != _end)
            {
                long missing = Math.Max(0, range.StartSample - _end);
                if (range.StartSample < _end)
                {
                    _retainedStart = range.StartSample;
                    _end = range.StartSample;
                    _qualityRing.ResetFrames();
                    _qualityRing.ResetPending();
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
            _qualityRing.StampRender(writtenStart, _end, renderRms);
            _qualityRing.ApplyPending(_streamEpoch, _retainedStart, _end);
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
            _qualityRing.RecordNearEndQuality(in quality, _hasStream, _streamEpoch, _retainedStart, _end);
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
                return new SpeakerCompactedAudioStats(quality.SpeechSamples, quality.SpeechSamples, 0, float.NaN, 0f, quality);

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
                if (_qualityRing.TryGetFrameMeta(pos + length / 2, out NearEndQualityRing.FrameMeta meta))
                {
                    if (meta.RenderRms >= renderActiveRms)
                        renderActiveFrames++;
                    if (NearEndQualityRing.HasDtd(in meta))
                    {
                        if (meta.NearEndProbability >= 0f)
                        {
                            nearEndProbSum += meta.NearEndProbability;
                            nearEndProbCount++;
                        }
                        if (NearEndQualityRing.IsEchoLike(in meta))
                            echoFrames++;
                    }
                }
                pos += length;
            }

            float meanNearEnd = nearEndProbCount > 0 ? (float)(nearEndProbSum / nearEndProbCount) : float.NaN;
            float renderRatio = totalFrames > 0 ? renderActiveFrames / (float)totalFrames : 0f;
            return new SpeakerCompactedAudioStats(quality.SpeechSamples, quality.SpeechSamples, echoFrames * _frameSamples, meanNearEnd, renderRatio, quality);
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
    /// <c>[start, end)</c> without copying PCM or allocating. Shares exact frame classification with
    /// <see cref="TryCompactSpeech"/>.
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

            int totalFrames = checked((int)((end - start + _frameSamples - 1) / _frameSamples));
            byte[]? rented = null;
            Span<byte> flags = totalFrames <= StackFrameFlagLimit
                ? stackalloc byte[totalFrames]
                : (rented = ArrayPool<byte>.Shared.Rent(totalFrames)).AsSpan(0, totalFrames);
            try
            {
                metrics = ClassifyCompactionFramesLocked(start, end, minFrameRms, useNearEndMask, minNearEndProbability, renderActiveRms, flags, out _);
                return true;
            }
            finally
            {
                if (rented is not null)
                    ArrayPool<byte>.Shared.Return(rented);
            }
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

            int totalFrames = checked((int)((end - start + _frameSamples - 1) / _frameSamples));
            byte[]? rented = null;
            Span<byte> flags = totalFrames <= StackFrameFlagLimit
                ? stackalloc byte[totalFrames]
                : (rented = ArrayPool<byte>.Shared.Rent(totalFrames)).AsSpan(0, totalFrames);
            try
            {
                SpeakerCompactedSpeechMetrics metrics = ClassifyCompactionFramesLocked(
                    start,
                    end,
                    minFrameRms,
                    useNearEndMask,
                    minNearEndProbability,
                    renderActiveRms,
                    flags,
                    out int totalActiveSpeechSamples);

                if (metrics.CompactedSpeechSamples == 0)
                {
                    stats = new SpeakerCompactedAudioStats(0, 0, metrics.EchoMaskedSamples, float.NaN, 0f, SpeakerWindowQuality.Invalid);
                    return true;
                }

                int samplesToSkip = Math.Max(0, metrics.CompactedSpeechSamples - maxOutputSamples);
                int written = 0;
                double nearEndProbSum = 0;
                int nearEndProbCount = 0;
                int keptFrameCount = 0;
                int renderActiveKeptFrames = 0;

                for (int f = 0; f < totalFrames; f++)
                {
                    if ((flags[f] & FrameFlagKeep) == 0)
                        continue;

                    long frameStart = start + (long)f * _frameSamples;
                    int frameLen = (int)Math.Min(_frameSamples, end - frameStart);
                    if (samplesToSkip >= frameLen)
                    {
                        samplesToSkip -= frameLen;
                        continue;
                    }

                    int frameOffset = samplesToSkip;
                    int copyLen = Math.Min(frameLen - frameOffset, maxOutputSamples - written);
                    samplesToSkip = 0;
                    if (copyLen <= 0)
                        break;

                    CopyOut(destination.Slice(written, copyLen), frameStart + frameOffset);
                    written += copyLen;
                    keptFrameCount++;
                    if (_qualityRing.TryGetFrameMeta(frameStart + frameLen / 2, out NearEndQualityRing.FrameMeta meta))
                    {
                        if (meta.RenderRms >= renderActiveRms)
                            renderActiveKeptFrames++;
                        if (NearEndQualityRing.HasDtd(in meta) && meta.NearEndProbability >= 0f)
                        {
                            nearEndProbSum += meta.NearEndProbability;
                            nearEndProbCount++;
                        }
                    }
                }

                SpeakerWindowQuality quality = ComputeCompactedQuality(destination.Slice(0, written));
                float meanNearEnd = nearEndProbCount > 0 ? (float)(nearEndProbSum / nearEndProbCount) : float.NaN;
                float renderRatio = keptFrameCount > 0 ? renderActiveKeptFrames / (float)keptFrameCount : 0f;
                stats = new SpeakerCompactedAudioStats(written, totalActiveSpeechSamples, metrics.EchoMaskedSamples, meanNearEnd, renderRatio, quality);
                return true;
            }
            finally
            {
                if (rented is not null)
                    ArrayPool<byte>.Shared.Return(rented);
            }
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
            _qualityRing.ResetFrames();
            _qualityRing.ResetPending();
        }
    }

    private SpeakerCompactedSpeechMetrics ClassifyCompactionFramesLocked(
        long start,
        long end,
        float minFrameRms,
        bool useNearEndMask,
        float minNearEndProbability,
        float renderActiveRms,
        Span<byte> flags,
        out int totalUnmaskedActiveSamples)
    {
        double minEnergy = (double)minFrameRms * minFrameRms;
        int totalFrames = flags.Length;
        bool hasDtdMask = false;

        for (int f = 0; f < totalFrames; f++)
        {
            long frameStart = start + (long)f * _frameSamples;
            int frameLen = (int)Math.Min(_frameSamples, end - frameStart);
            byte flag = 0;
            if (CountFrameSpeechSamples(frameStart, frameLen, minEnergy) > 0)
                flag |= FrameFlagActive;
            if (useNearEndMask && _qualityRing.TryGetFrameMeta(frameStart + frameLen / 2, out NearEndQualityRing.FrameMeta meta) && NearEndQualityRing.HasDtd(in meta))
            {
                hasDtdMask = true;
                if (NearEndQualityRing.IsEchoMasked(in meta, minNearEndProbability, renderActiveRms))
                    flag |= FrameFlagEchoMasked;
            }
            flags[f] = flag;
        }

        int compactedSamples = 0;
        int rawSpeechSamples = 0;
        int echoMaskedSamples = 0;
        int silenceSamples = 0;
        totalUnmaskedActiveSamples = 0;

        const byte keptActiveMask = FrameFlagActive | FrameFlagEchoMasked;
        for (int f = 0; f < totalFrames; f++)
        {
            long frameStart = start + (long)f * _frameSamples;
            int frameLen = (int)Math.Min(_frameSamples, end - frameStart);
            bool active = (flags[f] & FrameFlagActive) != 0;
            bool echoMasked = (flags[f] & FrameFlagEchoMasked) != 0;
            bool bridge = !active
                && f > 0
                && f + 1 < totalFrames
                && (flags[f - 1] & keptActiveMask) == FrameFlagActive
                && (flags[f + 1] & keptActiveMask) == FrameFlagActive;

            if (active)
            {
                rawSpeechSamples += frameLen;
                if (echoMasked)
                {
                    echoMaskedSamples += frameLen;
                }
                else
                {
                    totalUnmaskedActiveSamples += frameLen;
                    compactedSamples += frameLen;
                    flags[f] |= FrameFlagKeep;
                }
            }
            else if (bridge && !echoMasked)
            {
                compactedSamples += frameLen;
                flags[f] |= FrameFlagKeep;
            }
            else
            {
                silenceSamples += frameLen;
            }
        }

        return new SpeakerCompactedSpeechMetrics(compactedSamples, rawSpeechSamples, echoMaskedSamples, silenceSamples, hasDtdMask);
    }

    private static SpeakerWindowQuality ComputeCompactedQuality(ReadOnlySpan<float> compacted)
    {
        if (compacted.IsEmpty)
            return SpeakerWindowQuality.Invalid;

        SpeakerWindowQuality raw = SpeakerWindowQualityEvaluator.EvaluateBasic(compacted);
        return raw.AllFinite
            ? raw with
            {
                SpeechRatio = 1.0,
                SpeechSamples = compacted.Length,
            }
            : SpeakerWindowQuality.Invalid;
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
}
