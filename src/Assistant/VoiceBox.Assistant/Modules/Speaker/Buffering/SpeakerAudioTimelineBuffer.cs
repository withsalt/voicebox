using System.Buffers;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.Speaker.Diagnostics;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Modules.Speaker.Buffering;

/// <summary>
/// Pre-allocated identity-audio ring keyed by interleaved source sample, paired with a
/// <see cref="NearEndQualityRing"/> for 10ms render/DTD metadata. Delegates speech/near-end frame
/// classification and post-lock quality evaluation to <see cref="SpeakerSpeechCompactor"/>.
/// </summary>
internal sealed class SpeakerAudioTimelineBuffer
{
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

    public int GapGeneration => Volatile.Read(ref _gapGeneration);

    public bool Append(in SpeakerCaptureFrame frame) => Append(in frame, out _, out _, out _);

    public bool Append(in SpeakerCaptureFrame frame, out long streamEpoch, out long retainedStart)
        => Append(in frame, out streamEpoch, out retainedStart, out _);

    public bool Append(in SpeakerCaptureFrame frame, out long streamEpoch, out long retainedStart, out bool timelineReset)
    {
        timelineReset = false;
        if (!frame.IsValid || frame.SampleRate != _sampleRate || frame.Channels != 1)
        {
            lock (_lock)
                MarkGapLocked();
            _diagnostics?.RecordInvalidFrame();
            streamEpoch = 0;
            retainedStart = 0;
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
                    timelineReset = true;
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
            streamEpoch = _streamEpoch;
            retainedStart = _retainedStart;
            return true;
        }
    }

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
                speechSamples += SpeakerSpeechCompactor.CountRingFrameSpeechSamples(_ring, frameStart, frameLength, minEnergy);
                frameStart += frameLength;
            }
            return true;
        }
    }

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
            Span<byte> flags = totalFrames <= SpeakerSpeechCompactor.StackFrameFlagLimit
                ? stackalloc byte[totalFrames]
                : (rented = ArrayPool<byte>.Shared.Rent(totalFrames)).AsSpan(0, totalFrames);
            try
            {
                metrics = SpeakerSpeechCompactor.ClassifyFrames(_ring, _qualityRing, _frameSamples, start, end, minFrameRms, useNearEndMask, minNearEndProbability, renderActiveRms, flags, out _);
                return true;
            }
            finally
            {
                if (rented is not null)
                    ArrayPool<byte>.Shared.Return(rented);
            }
        }
    }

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

        int written = 0;
        int totalActiveSpeechSamples = 0;
        int echoMaskedSamples = 0;
        double nearEndProbSum = 0;
        int nearEndProbCount = 0;
        int keptFrameCount = 0;
        int renderActiveKeptFrames = 0;

        lock (_lock)
        {
            failure = ClassifyLocked(streamEpoch, start, end);
            if (failure != SpeakerTimelineFailure.None)
                return false;

            int totalFrames = checked((int)((end - start + _frameSamples - 1) / _frameSamples));
            byte[]? rented = null;
            Span<byte> flags = totalFrames <= SpeakerSpeechCompactor.StackFrameFlagLimit
                ? stackalloc byte[totalFrames]
                : (rented = ArrayPool<byte>.Shared.Rent(totalFrames)).AsSpan(0, totalFrames);
            try
            {
                SpeakerCompactedSpeechMetrics metrics = SpeakerSpeechCompactor.ClassifyFrames(_ring, _qualityRing, _frameSamples, start, end, minFrameRms, useNearEndMask, minNearEndProbability, renderActiveRms, flags, out totalActiveSpeechSamples);
                echoMaskedSamples = metrics.EchoMaskedSamples;
                if (metrics.CompactedSpeechSamples == 0)
                {
                    stats = new SpeakerCompactedAudioStats(0, 0, echoMaskedSamples, float.NaN, 0f, SpeakerWindowQuality.Invalid);
                    return true;
                }

                int samplesToSkip = Math.Max(0, metrics.CompactedSpeechSamples - maxOutputSamples);
                for (int f = 0; f < totalFrames; f++)
                {
                    if ((flags[f] & SpeakerSpeechCompactor.FrameFlagKeep) == 0)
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
            }
            finally
            {
                if (rented is not null)
                    ArrayPool<byte>.Shared.Return(rented);
            }
        }

        SpeakerWindowQuality quality = SpeakerSpeechCompactor.ComputeCompactedQuality(destination.Slice(0, written));
        float meanNearEnd = nearEndProbCount > 0 ? (float)(nearEndProbSum / nearEndProbCount) : float.NaN;
        float renderRatio = keptFrameCount > 0 ? renderActiveKeptFrames / (float)keptFrameCount : 0f;
        stats = new SpeakerCompactedAudioStats(written, totalActiveSpeechSamples, echoMaskedSamples, meanNearEnd, renderRatio, quality);
        return true;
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
        int offset = (int)(startSample % capacity);
        if (offset < 0)
            offset += capacity;
        int first = Math.Min(audio.Length, capacity - offset);
        audio.Slice(0, first).CopyTo(_ring.AsSpan(offset, first));
        if (first < audio.Length)
            audio.Slice(first).CopyTo(_ring.AsSpan(0, audio.Length - first));
    }

    private void CopyOut(Span<float> destination, long startSample)
    {
        int capacity = _ring.Length;
        int offset = (int)(startSample % capacity);
        if (offset < 0)
            offset += capacity;
        int first = Math.Min(destination.Length, capacity - offset);
        _ring.AsSpan(offset, first).CopyTo(destination.Slice(0, first));
        if (first < destination.Length)
            _ring.AsSpan(0, destination.Length - first).CopyTo(destination.Slice(first));
    }
}
