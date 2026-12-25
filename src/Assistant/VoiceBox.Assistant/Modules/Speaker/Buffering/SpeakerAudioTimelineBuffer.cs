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
    private float[]? _linearAecRing;
    private readonly NearEndQualityRing _qualityRing;
    private readonly int _sampleRate;
    private readonly int _frameSamples;
    private readonly SpeakerVerificationDiagnostics? _diagnostics;
    private readonly object _lock = new();
    private long _streamEpoch;
    private long _retainedStart;
    private long _segmentStart;
    private long _end;
    private long _linearAecEpoch;
    private long _linearAecRetainedStart;
    private long _linearAecEnd;
    private bool _hasLinearAecStream;
    private int _gapGeneration;
    private int _resetGeneration;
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

    public int ResetGeneration => Volatile.Read(ref _resetGeneration);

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
                _hasLinearAecStream = false;
                _linearAecEpoch = 0;
                _linearAecRetainedStart = 0;
                _linearAecEnd = 0;
                _gapGeneration++;
                _resetGeneration++;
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
                    _resetGeneration++;
                    timelineReset = true;
                }

                _segmentStart = range.StartSample;
                _hasLinearAecStream = false;
                _linearAecEpoch = 0;
                _linearAecRetainedStart = 0;
                _linearAecEnd = 0;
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

    public void RecordLinearAecAudio(long streamEpoch, long startSample, long endSampleExclusive, ReadOnlySpan<float> audio, bool isConverged)
    {
        if (streamEpoch <= 0 || endSampleExclusive <= startSample || audio.IsEmpty)
            return;
        int copyLen = (int)Math.Min(audio.Length, endSampleExclusive - startSample);
        if (copyLen <= 0)
            return;

        long writtenEnd = startSample + copyLen;
        lock (_lock)
        {
            if (_hasStream && streamEpoch < _streamEpoch)
                return;

            _linearAecRing ??= new float[_ring.Length];
            if (!_hasLinearAecStream || _linearAecEpoch != streamEpoch || startSample < _linearAecRetainedStart || startSample > _linearAecEnd + _frameSamples * 4L)
            {
                _hasLinearAecStream = true;
                _linearAecEpoch = streamEpoch;
                _linearAecRetainedStart = startSample;
                _linearAecEnd = startSample;
            }

            ReadOnlySpan<float> slice = audio.Slice(0, copyLen);
            long writtenStart = startSample;
            if (slice.Length >= _linearAecRing.Length)
            {
                slice = slice.Slice(slice.Length - _linearAecRing.Length);
                writtenStart = writtenEnd - _linearAecRing.Length;
                _linearAecRetainedStart = writtenStart;
            }

            CopyInBuffer(_linearAecRing, slice, writtenStart);
            if (writtenEnd > _linearAecEnd)
                _linearAecEnd = writtenEnd;
            long retentionFloor = _linearAecEnd - _linearAecRing.Length;
            if (_linearAecRetainedStart < retentionFloor)
                _linearAecRetainedStart = retentionFloor;
            _qualityRing.StampLinearAec(writtenStart, writtenEnd, isConverged);
        }
    }

    public bool TrySnapshotLinearAec(
        long streamEpoch,
        long start,
        long end,
        Span<float> destination,
        float minCoverageRatio,
        out bool usedLinearAec,
        out SpeakerTimelineFailure failure)
    {
        usedLinearAec = false;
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

            if (_linearAecRing is null || !_hasLinearAecStream || _linearAecEpoch != streamEpoch || start < _linearAecRetainedStart || end > _linearAecEnd)
                return false;

            int totalFrames = 0;
            int linearFrames = 0;
            long pos = start;
            while (pos < end)
            {
                int len = (int)Math.Min(_frameSamples, end - pos);
                totalFrames++;
                if (_qualityRing.TryGetFrameMeta(pos + len / 2, out NearEndQualityRing.FrameMeta meta) && NearEndQualityRing.HasLinearAec(in meta))
                    linearFrames++;
                pos += len;
            }

            if (totalFrames == 0 || linearFrames / (float)totalFrames < minCoverageRatio)
                return false;

            int written = 0;
            pos = start;
            while (pos < end)
            {
                int len = (int)Math.Min(_frameSamples, end - pos);
                bool hasLinear = _qualityRing.TryGetFrameMeta(pos + len / 2, out NearEndQualityRing.FrameMeta meta) && NearEndQualityRing.HasLinearAec(in meta);
                CopyOutBuffer(hasLinear ? _linearAecRing : _ring, destination.Slice(written, len), pos);
                written += len;
                pos += len;
            }

            usedLinearAec = true;
            return true;
        }
    }

    public bool TryCompactSpeechLinearAec(
        long streamEpoch,
        long start,
        long end,
        float minFrameRms,
        bool useNearEndMask,
        float minNearEndProbability,
        float renderActiveRms,
        int maxOutputSamples,
        float minCoverageRatio,
        Span<float> destination,
        out bool usedLinearAec,
        out SpeakerCompactedAudioStats stats,
        out SpeakerTimelineFailure failure)
    {
        usedLinearAec = false;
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

            if (_linearAecRing is null || !_hasLinearAecStream || _linearAecEpoch != streamEpoch || start < _linearAecRetainedStart || end > _linearAecEnd)
                return false;

            int totalFrames = checked((int)((end - start + _frameSamples - 1) / _frameSamples));
            byte[]? rented = null;
            Span<byte> flags = totalFrames <= SpeakerSpeechCompactor.StackFrameFlagLimit
                ? stackalloc byte[totalFrames]
                : (rented = ArrayPool<byte>.Shared.Rent(totalFrames)).AsSpan(0, totalFrames);
            try
            {
                SpeakerCompactedSpeechMetrics metrics = SpeakerSpeechCompactor.ClassifyFrames(
                    _linearAecRing,
                    _qualityRing,
                    _frameSamples,
                    start,
                    end,
                    minFrameRms,
                    useNearEndMask,
                    minNearEndProbability,
                    renderActiveRms,
                    flags,
                    out totalActiveSpeechSamples);
                echoMaskedSamples = metrics.EchoMaskedSamples;
                if (metrics.CompactedSpeechSamples == 0)
                    return false;

                int keptTotal = 0;
                int keptLinear = 0;
                for (int f = 0; f < totalFrames; f++)
                {
                    if ((flags[f] & SpeakerSpeechCompactor.FrameFlagKeep) == 0)
                        continue;
                    long frameStart = start + (long)f * _frameSamples;
                    int frameLen = (int)Math.Min(_frameSamples, end - frameStart);
                    keptTotal++;
                    if (_qualityRing.TryGetFrameMeta(frameStart + frameLen / 2, out NearEndQualityRing.FrameMeta meta) && NearEndQualityRing.HasLinearAec(in meta))
                        keptLinear++;
                }

                if (keptTotal == 0 || keptLinear / (float)keptTotal < minCoverageRatio)
                    return false;

                int samplesToSkip = Math.Max(0, metrics.CompactedSpeechSamples - maxOutputSamples);
                int lastKeptFrame = -1;
                int taperSamples = Math.Max(1, _sampleRate * 3 / 1000);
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

                    int seamOffset = written;
                    bool nonContiguousSeam = lastKeptFrame >= 0 && f > lastKeptFrame + 1;
                    bool hasMeta = _qualityRing.TryGetFrameMeta(frameStart + frameLen / 2, out NearEndQualityRing.FrameMeta meta);
                    float[] sourceRing = hasMeta && NearEndQualityRing.HasLinearAec(in meta) ? _linearAecRing : _ring;
                    CopyOutBuffer(sourceRing, destination.Slice(written, copyLen), frameStart + frameOffset);
                    written += copyLen;
                    if (nonContiguousSeam)
                        SpeakerSpeechCompactor.ApplySpliceTaper(destination.Slice(0, written), seamOffset, taperSamples);
                    lastKeptFrame = f;
                    keptFrameCount++;
                    if (hasMeta)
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
        usedLinearAec = true;
        return true;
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
        => TrySnapshot(streamEpoch, start, end, destination, out failure, out _);

    public bool TrySnapshot(long streamEpoch, long start, long end, Span<float> destination, out SpeakerTimelineFailure failure, out int resetGeneration)
    {
        resetGeneration = 0;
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
            resetGeneration = _resetGeneration;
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

    public bool HasLinearAecStream(long streamEpoch)
    {
        if (streamEpoch <= 0)
            return false;

        lock (_lock)
            return _hasLinearAecStream && _linearAecEpoch == streamEpoch && _linearAecEnd > _linearAecRetainedStart;
    }

    public bool IsCleanActiveSpeechFrame(long streamEpoch, long frameStart, int frameLength, float minFrameRms, float renderActiveRms)
    {
        if (frameLength <= 0)
            return false;

        lock (_lock)
        {
            if (ClassifyLocked(streamEpoch, frameStart, frameStart + frameLength) != SpeakerTimelineFailure.None)
                return false;

            if (_qualityRing.TryGetFrameMeta(frameStart + frameLength / 2, out NearEndQualityRing.FrameMeta meta))
            {
                if (meta.RenderRms >= renderActiveRms || NearEndQualityRing.IsEchoLike(in meta))
                    return false;
            }

            double minEnergy = (double)minFrameRms * minFrameRms;
            return SpeakerSpeechCompactor.CountRingFrameSpeechSamples(_ring, frameStart, frameLength, minEnergy) > 0;
        }
    }

    /// <summary>
    /// Classifies clean active speech across a contiguous run of frames under a single lock acquisition,
    /// avoiding per-frame lock thrashing during feature-cache channel-mean updates.
    /// </summary>
    public void ClassifyCleanActiveSpeechFrames(
        long streamEpoch,
        long firstFrameStart,
        int frameShift,
        int frameCount,
        float minFrameRms,
        float renderActiveRms,
        Span<byte> cleanFlags,
        ReadOnlySpan<float> preloadedPcm = default,
        long preloadedStartSample = 0)
    {
        cleanFlags.Clear();
        if (frameShift <= 0 || frameCount <= 0 || cleanFlags.Length < frameCount)
            return;

        long runEnd = checked(firstFrameStart + (long)frameCount * frameShift);
        double minEnergy = (double)minFrameRms * minFrameRms;
        bool usePreloaded = !preloadedPcm.IsEmpty
            && firstFrameStart >= preloadedStartSample
            && runEnd <= preloadedStartSample + preloadedPcm.Length;

        lock (_lock)
        {
            if (ClassifyLocked(streamEpoch, firstFrameStart, runEnd) != SpeakerTimelineFailure.None)
                return;

            for (int i = 0; i < frameCount; i++)
            {
                long frameStart = firstFrameStart + (long)i * frameShift;
                if (_qualityRing.TryGetFrameMeta(frameStart + frameShift / 2, out NearEndQualityRing.FrameMeta meta))
                {
                    if (meta.RenderRms >= renderActiveRms || NearEndQualityRing.IsEchoLike(in meta))
                        continue;
                }

                if (usePreloaded)
                {
                    int offset = checked((int)(frameStart - preloadedStartSample));
                    if (IsActiveEnergySpan(preloadedPcm.Slice(offset, frameShift), minEnergy))
                        cleanFlags[i] = 1;
                }
                else if (SpeakerSpeechCompactor.CountRingFrameSpeechSamples(_ring, frameStart, frameShift, minEnergy) > 0)
                {
                    cleanFlags[i] = 1;
                }
            }
        }
    }

    private static bool IsActiveEnergySpan(ReadOnlySpan<float> frame, double minEnergy)
    {
        double sumSq = 0;
        for (int i = 0; i < frame.Length; i++)
        {
            float s = frame[i];
            if (!float.IsFinite(s))
                return false;
            sumSq += (double)s * s;
        }
        return sumSq >= minEnergy * frame.Length;
    }

    public bool TryClassifyCompactedFrames(
        long streamEpoch,
        long start,
        long end,
        float minFrameRms,
        bool useNearEndMask,
        float minNearEndProbability,
        float renderActiveRms,
        int maxOutputSamples,
        Span<byte> flagsDestination,
        out int totalFrames,
        out int framesToSkip,
        out SpeakerCompactedAudioStats stats,
        out SpeakerTimelineFailure failure)
    {
        totalFrames = 0;
        framesToSkip = 0;
        stats = default;
        if (end <= start || maxOutputSamples <= 0)
        {
            failure = SpeakerTimelineFailure.RangeInvalid;
            return false;
        }

        double energy = 0;
        double sum = 0;
        double peak = 0;
        int clipped = 0;
        int keptSamples = 0;
        bool allFinite = true;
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

            totalFrames = checked((int)((end - start + _frameSamples - 1) / _frameSamples));
            if (flagsDestination.Length < totalFrames)
            {
                failure = SpeakerTimelineFailure.RangeInvalid;
                return false;
            }

            Span<byte> flags = flagsDestination.Slice(0, totalFrames);
            SpeakerCompactedSpeechMetrics metrics = SpeakerSpeechCompactor.ClassifyFrames(
                _ring,
                _qualityRing,
                _frameSamples,
                start,
                end,
                minFrameRms,
                useNearEndMask,
                minNearEndProbability,
                renderActiveRms,
                flags,
                out totalActiveSpeechSamples);
            echoMaskedSamples = metrics.EchoMaskedSamples;
            if (metrics.CompactedSpeechSamples == 0)
            {
                stats = new SpeakerCompactedAudioStats(0, 0, echoMaskedSamples, float.NaN, 0f, SpeakerWindowQuality.Invalid);
                return true;
            }

            int samplesToSkip = Math.Max(0, metrics.CompactedSpeechSamples - maxOutputSamples);
            int capacity = _ring.Length;
            for (int f = 0; f < totalFrames; f++)
            {
                if ((flags[f] & SpeakerSpeechCompactor.FrameFlagKeep) == 0)
                    continue;

                long frameStart = start + (long)f * _frameSamples;
                int frameLen = (int)Math.Min(_frameSamples, end - frameStart);
                if (samplesToSkip >= frameLen)
                {
                    samplesToSkip -= frameLen;
                    framesToSkip++;
                    continue;
                }

                int remaining = maxOutputSamples - keptSamples;
                int copyLen = Math.Min(frameLen, remaining);
                samplesToSkip = 0;
                if (copyLen <= 0)
                    break;

                AccumulateRingQuality(frameStart, copyLen, capacity, ref energy, ref sum, ref peak, ref clipped, ref allFinite);
                keptSamples += copyLen;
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

        SpeakerWindowQuality quality = allFinite && keptSamples > 0 && double.IsFinite(energy)
            ? new SpeakerWindowQuality(
                AllFinite: true,
                Rms: Math.Sqrt(energy / keptSamples),
                Peak: peak,
                ClippingRatio: clipped / (double)keptSamples,
                DcOffset: Math.Abs(sum / keptSamples),
                SpeechRatio: 1.0,
                SpeechSamples: keptSamples,
                SampleCount: keptSamples)
            : SpeakerWindowQuality.Invalid;
        float meanNearEnd = nearEndProbCount > 0 ? (float)(nearEndProbSum / nearEndProbCount) : float.NaN;
        float renderRatio = keptFrameCount > 0 ? renderActiveKeptFrames / (float)keptFrameCount : 0f;
        stats = new SpeakerCompactedAudioStats(keptSamples, totalActiveSpeechSamples, echoMaskedSamples, meanNearEnd, renderRatio, quality);
        return true;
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
                int lastKeptFrame = -1;
                int taperSamples = Math.Max(1, _sampleRate * 3 / 1000); // 3ms crossfade taper at non-contiguous splice seams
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

                    int seamOffset = written;
                    bool nonContiguousSeam = lastKeptFrame >= 0 && f > lastKeptFrame + 1;
                    CopyOut(destination.Slice(written, copyLen), frameStart + frameOffset);
                    written += copyLen;
                    if (nonContiguousSeam)
                        SpeakerSpeechCompactor.ApplySpliceTaper(destination.Slice(0, written), seamOffset, taperSamples);
                    lastKeptFrame = f;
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
            _hasLinearAecStream = false;
            _linearAecEpoch = 0;
            _linearAecRetainedStart = 0;
            _linearAecEnd = 0;
            _gapGeneration++;
            _resetGeneration++;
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
            _hasLinearAecStream = false;
            _linearAecEpoch = 0;
            _linearAecRetainedStart = 0;
            _linearAecEnd = 0;
            _gapGeneration++;
        }
    }

    private void CopyIn(ReadOnlySpan<float> audio, long startSample) => CopyInBuffer(_ring, audio, startSample);

    private static void CopyInBuffer(float[] ring, ReadOnlySpan<float> audio, long startSample)
    {
        int capacity = ring.Length;
        int offset = (int)(startSample % capacity);
        if (offset < 0)
            offset += capacity;
        int first = Math.Min(audio.Length, capacity - offset);
        audio.Slice(0, first).CopyTo(ring.AsSpan(offset, first));
        if (first < audio.Length)
            audio.Slice(first).CopyTo(ring.AsSpan(0, audio.Length - first));
    }

    private void AccumulateRingQuality(
        long startSample,
        int length,
        int capacity,
        ref double energy,
        ref double sum,
        ref double peak,
        ref int clipped,
        ref bool allFinite)
    {
        if (!allFinite || length <= 0)
            return;

        int offset = (int)(startSample % capacity);
        if (offset < 0)
            offset += capacity;
        int first = Math.Min(length, capacity - offset);
        AccumulateSpanQuality(_ring.AsSpan(offset, first), ref energy, ref sum, ref peak, ref clipped, ref allFinite);
        if (allFinite && first < length)
            AccumulateSpanQuality(_ring.AsSpan(0, length - first), ref energy, ref sum, ref peak, ref clipped, ref allFinite);
    }

    private static void AccumulateSpanQuality(
        ReadOnlySpan<float> samples,
        ref double energy,
        ref double sum,
        ref double peak,
        ref int clipped,
        ref bool allFinite)
    {
        for (int i = 0; i < samples.Length; i++)
        {
            float value = samples[i];
            if (!float.IsFinite(value))
            {
                allFinite = false;
                return;
            }
            double abs = Math.Abs(value);
            if (abs > peak)
                peak = abs;
            if (abs >= Policies.SpeakerWindowQualityEvaluator.ClippingLevel)
                clipped++;
            energy += (double)value * value;
            sum += value;
        }
    }

    private void CopyOut(Span<float> destination, long startSample) => CopyOutBuffer(_ring, destination, startSample);

    private static void CopyOutBuffer(float[] ring, Span<float> destination, long startSample)
    {
        int capacity = ring.Length;
        int offset = (int)(startSample % capacity);
        if (offset < 0)
            offset += capacity;
        int first = Math.Min(destination.Length, capacity - offset);
        ring.AsSpan(offset, first).CopyTo(destination.Slice(0, first));
        if (first < destination.Length)
            ring.AsSpan(0, destination.Length - first).CopyTo(destination.Slice(first));
    }
}
