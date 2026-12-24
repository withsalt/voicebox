using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.VadService.Models;

namespace VoiceBox.Assistant.SpeakerEnrollment;

/// <summary>
/// Collects one enrollment segment from the identity tap by buffering contiguous PCM keyed by
/// <see cref="CaptureRange"/> and aligning frame-level VAD <c>OnProbability</c> observations
/// onto exact sample offsets. Pre-speech silence is excluded from speech runs, brief intra-word
/// dips keep continuous PCM without splicing, longer pauses split into independent runs, and
/// double-talk segments time convergence from actual render activity without turning early user
/// speech into pure-echo baseline.
/// </summary>
internal sealed class SpeakerEnrollmentSegmentCollector
{
    private readonly record struct RenderSpan(long StartSample, long EndSampleExclusive, bool RenderActive);

    private readonly object _lock = new();
    private readonly int _sampleRate;
    private readonly int _maxBridgeSilenceSamples;
    private readonly List<float> _pcmBuffer = [];
    private readonly List<RenderSpan> _renderSpans = [];
    private readonly List<float[]> _completedRuns = [];
    private readonly List<float> _nonSpeechFrameRms = [];

    private TaskCompletionSource<SpeakerEnrollmentSegmentCapture>? _completion;
    private long _attemptSequence;
    private long _activeAttemptId;
    private CaptureRange? _previousRange;
    private long? _originSample;
    private long _lastProbabilityFrameIndex;
    private long? _openRunStartSample;
    private long _openRunLastSpeechEndSample;
    private int _collectedSpeechSamples;
    private int _speechSamplesWithRender;
    private int _requiredSpeechSamples;
    private int _lastReportedPercent = -1;
    private bool _requireRenderActive;
    private int _renderStartTimeoutSamples;
    private int _convergenceSamples;
    private long? _firstRenderActiveSample;
    private int _samplesBeforeRenderActive;
    private bool _doubleTalkCollectionOpen;

    public SpeakerEnrollmentSegmentCollector(int sampleRate, TimeSpan maxBridgeSilence)
    {
        if (sampleRate <= 0)
            throw new ArgumentOutOfRangeException(nameof(sampleRate));
        if (maxBridgeSilence < TimeSpan.Zero)
            throw new ArgumentOutOfRangeException(nameof(maxBridgeSilence));
        _sampleRate = sampleRate;
        _maxBridgeSilenceSamples = (int)Math.Round(maxBridgeSilence.TotalSeconds * sampleRate);
    }

    public event Action<int, int>? Progress;

    public bool IsActive
    {
        get { lock (_lock) return _completion is not null; }
    }

    public long ActiveAttemptId
    {
        get { lock (_lock) return _activeAttemptId; }
    }

    public Task<SpeakerEnrollmentSegmentCapture> Begin(int requiredSpeechSamples, out long attemptId)
        => Begin(requiredSpeechSamples, requireRenderActive: false, renderStartTimeoutSamples: 0, convergenceSamples: 0, out attemptId);

    public Task<SpeakerEnrollmentSegmentCapture> Begin(
        int requiredSpeechSamples,
        bool requireRenderActive,
        int renderStartTimeoutSamples,
        int convergenceSamples,
        out long attemptId)
    {
        if (requiredSpeechSamples <= 0)
            throw new ArgumentOutOfRangeException(nameof(requiredSpeechSamples));
        var completion = new TaskCompletionSource<SpeakerEnrollmentSegmentCapture>(TaskCreationOptions.RunContinuationsAsynchronously);
        lock (_lock)
        {
            ResetLocked();
            _activeAttemptId = ++_attemptSequence;
            attemptId = _activeAttemptId;
            _requiredSpeechSamples = requiredSpeechSamples;
            _requireRenderActive = requireRenderActive;
            _renderStartTimeoutSamples = Math.Max(0, renderStartTimeoutSamples);
            _convergenceSamples = Math.Max(0, convergenceSamples);
            _doubleTalkCollectionOpen = !requireRenderActive;
            _completion = completion;
        }
        Progress?.Invoke(0, requiredSpeechSamples);
        return completion.Task;
    }

    /// <summary>Ends the attempt and returns any partial speech collected so far.</summary>
    public SpeakerEnrollmentSegmentCapture? End()
    {
        TaskCompletionSource<SpeakerEnrollmentSegmentCapture>? completion;
        SpeakerEnrollmentSegmentCapture? partial;
        lock (_lock)
        {
            completion = _completion;
            partial = completion is null ? null : SnapshotLocked();
            ResetLocked();
        }
        if (completion is not null && partial is not null)
            completion.TrySetResult(partial);
        return partial;
    }

    public void Fail(Exception exception)
    {
        TaskCompletionSource<SpeakerEnrollmentSegmentCapture>? completion;
        lock (_lock)
        {
            completion = _completion;
            ResetLocked();
        }
        completion?.TrySetException(exception);
    }

    /// <summary>
    /// Buffers one identity-tap PCM frame and validates timeline contiguity and double-talk render
    /// onset. Returns false when the attempt is inactive or fails due to a discontinuity or missing
    /// double-talk render.
    /// </summary>
    public bool TryAcceptIdentityFrame(long attemptId, in SpeakerCaptureFrame frame, bool renderActive, out bool timelineGap)
    {
        TaskCompletionSource<SpeakerEnrollmentSegmentCapture>? failedCompletion = null;
        Exception? failure = null;
        timelineGap = false;
        lock (_lock)
        {
            if (_completion is null || _activeAttemptId != attemptId || !frame.IsValid)
                return false;

            CaptureRange range = frame.SourceRange;
            if (frame.HasDiscontinuity || (_previousRange.HasValue && !_previousRange.Value.IsContiguousWith(in range)))
            {
                failedCompletion = _completion;
                ResetLocked();
                timelineGap = true;
                failure = new SpeakerEnrollmentSegmentException(
                    SpeakerEnrollmentReasonCode.TimelineGap,
                    "Speaker enrollment capture timeline was interrupted; the current segment is retried.");
            }
            else
            {
                _originSample ??= range.StartSample;
                _previousRange = range;
                ReadOnlySpan<float> audio = frame.Audio.Span;
                for (int i = 0; i < audio.Length; i++)
                    _pcmBuffer.Add(audio[i]);
                AppendRenderSpanLocked(range.StartSample, range.EndSampleExclusive, renderActive);

                if (_requireRenderActive && !_firstRenderActiveSample.HasValue)
                {
                    if (renderActive)
                    {
                        _firstRenderActiveSample = range.StartSample;
                        if (_convergenceSamples <= 0)
                            _doubleTalkCollectionOpen = true;
                    }
                    else
                    {
                        _samplesBeforeRenderActive += audio.Length;
                        if (_renderStartTimeoutSamples > 0 && _samplesBeforeRenderActive >= _renderStartTimeoutSamples)
                        {
                            failedCompletion = _completion;
                            ResetLocked();
                            failure = new SpeakerEnrollmentSegmentException(
                                SpeakerEnrollmentReasonCode.NoRenderDuringDoubleTalk,
                                "Double-talk calibration playback did not become active in time.");
                        }
                    }
                }
                else if (_requireRenderActive && !_doubleTalkCollectionOpen && _firstRenderActiveSample.HasValue
                    && range.EndSampleExclusive - _firstRenderActiveSample.Value >= _convergenceSamples)
                {
                    _doubleTalkCollectionOpen = true;
                }

                if (failedCompletion is null)
                    return true;
            }
        }

        if (failedCompletion is not null && failure is not null)
            failedCompletion.TrySetException(failure);
        return false;
    }

    /// <summary>
    /// Aligns one frame-level VAD probability observation onto the buffered identity-tap PCM.
    /// Non-speech frames outside an open run update the background noise floor without polluting
    /// speech runs; speech frames extend or open contiguous runs without cross-pause splicing.
    /// </summary>
    public void OnProbability(long attemptId, VadProbabilityEventArgs args)
    {
        ArgumentNullException.ThrowIfNull(args);

        TaskCompletionSource<SpeakerEnrollmentSegmentCapture>? completion = null;
        SpeakerEnrollmentSegmentCapture? completed = null;
        int collected = 0;
        int required = 0;
        bool report = false;

        lock (_lock)
        {
            if (_completion is null || _activeAttemptId != attemptId || !_originSample.HasValue || !_previousRange.HasValue)
                return;
            if (args.FrameIndex <= _lastProbabilityFrameIndex)
                return;

            long origin = _originSample.Value;
            long bufferEnd = origin + _pcmBuffer.Count;
            long frameStart;
            long frameEnd;
            if (args.SourceRange.IsValid)
            {
                if (args.SourceRange.StreamEpoch != _previousRange.Value.StreamEpoch)
                    return;
                frameStart = args.SourceRange.StartSample;
                frameEnd = args.SourceRange.EndSampleExclusive;
            }
            else
            {
                int shiftSamples = Math.Max(1, (int)Math.Round(args.FrameDuration.TotalSeconds * _sampleRate));
                frameStart = origin + (args.FrameIndex - 1) * shiftSamples;
                frameEnd = frameStart + shiftSamples;
            }

            if (frameStart < origin || frameEnd <= frameStart || frameEnd > bufferEnd)
                return;

            _lastProbabilityFrameIndex = args.FrameIndex;
            int frameLength = checked((int)(frameEnd - frameStart));
            int renderOverlap = CountRenderActiveSamplesLocked(frameStart, frameEnd);

            if (_requireRenderActive)
            {
                if (!_firstRenderActiveSample.HasValue)
                    return;

                // Never record early user speech during AEC convergence into the pure-echo baseline:
                // if near-end speech arrives while render is already active, open speech collection immediately.
                if (!_doubleTalkCollectionOpen)
                {
                    if (args.IsSpeech && renderOverlap > 0)
                    {
                        _doubleTalkCollectionOpen = true;
                    }
                    else if (frameEnd - _firstRenderActiveSample.Value >= _convergenceSamples)
                    {
                        _doubleTalkCollectionOpen = true;
                    }
                    else
                    {
                        if (!args.IsSpeech && TryComputeFrameRmsLocked(frameStart, frameEnd, out float echoRms))
                            _nonSpeechFrameRms.Add(echoRms);
                        return;
                    }
                }
            }

            if (args.IsSpeech)
            {
                if (_openRunStartSample.HasValue && frameStart - _openRunLastSpeechEndSample > _maxBridgeSilenceSamples)
                    FinalizeOpenRunLocked();

                _openRunStartSample ??= frameStart;
                if (frameEnd > _openRunLastSpeechEndSample)
                    _openRunLastSpeechEndSample = frameEnd;

                _collectedSpeechSamples += frameLength;
                _speechSamplesWithRender += renderOverlap;

                collected = _collectedSpeechSamples;
                required = _requiredSpeechSamples;
                int percent = (int)Math.Min(100L, (long)collected * 100 / required);
                report = percent != _lastReportedPercent;
                _lastReportedPercent = percent;

                if (collected >= required)
                {
                    completion = _completion;
                    completed = SnapshotLocked();
                    ResetLocked();
                }
            }
            else
            {
                if (_openRunStartSample.HasValue && frameEnd - _openRunLastSpeechEndSample > _maxBridgeSilenceSamples)
                    FinalizeOpenRunLocked();

                if (!_openRunStartSample.HasValue && TryComputeFrameRmsLocked(frameStart, frameEnd, out float frameRms))
                    _nonSpeechFrameRms.Add(frameRms);
            }
        }

        if (report)
            Progress?.Invoke(collected, required);
        if (completion is not null && completed is not null)
            completion.TrySetResult(completed);
    }

    private void AppendRenderSpanLocked(long startSample, long endSampleExclusive, bool renderActive)
    {
        if (_renderSpans.Count > 0)
        {
            RenderSpan last = _renderSpans[^1];
            if (last.RenderActive == renderActive && last.EndSampleExclusive == startSample)
            {
                _renderSpans[^1] = last with { EndSampleExclusive = endSampleExclusive };
                return;
            }
        }
        _renderSpans.Add(new RenderSpan(startSample, endSampleExclusive, renderActive));
    }

    private int CountRenderActiveSamplesLocked(long startSample, long endSampleExclusive)
    {
        int active = 0;
        for (int i = 0; i < _renderSpans.Count; i++)
        {
            RenderSpan span = _renderSpans[i];
            if (!span.RenderActive || span.EndSampleExclusive <= startSample)
                continue;
            if (span.StartSample >= endSampleExclusive)
                break;
            long overlapStart = Math.Max(startSample, span.StartSample);
            long overlapEnd = Math.Min(endSampleExclusive, span.EndSampleExclusive);
            if (overlapEnd > overlapStart)
                active += checked((int)(overlapEnd - overlapStart));
        }
        return active;
    }

    private bool TryComputeFrameRmsLocked(long startSample, long endSampleExclusive, out float rms)
    {
        rms = 0f;
        if (!_originSample.HasValue)
            return false;
        int start = checked((int)(startSample - _originSample.Value));
        int length = checked((int)(endSampleExclusive - startSample));
        if (start < 0 || length <= 0 || start + length > _pcmBuffer.Count)
            return false;
        double energy = 0;
        for (int i = start; i < start + length; i++)
        {
            float sample = _pcmBuffer[i];
            if (!float.IsFinite(sample))
                return false;
            energy += (double)sample * sample;
        }
        if (!double.IsFinite(energy))
            return false;
        rms = (float)Math.Sqrt(energy / length);
        return true;
    }

    private void FinalizeOpenRunLocked()
    {
        if (!_openRunStartSample.HasValue || !_originSample.HasValue)
            return;

        long startSample = _openRunStartSample.Value;
        long endSample = _openRunLastSpeechEndSample;
        _openRunStartSample = null;
        _openRunLastSpeechEndSample = 0;
        if (endSample <= startSample)
            return;

        int offset = checked((int)(startSample - _originSample.Value));
        int length = checked((int)(endSample - startSample));
        if (offset < 0 || length <= 0 || offset + length > _pcmBuffer.Count)
            return;

        var run = new float[length];
        _pcmBuffer.CopyTo(offset, run, 0, length);
        _completedRuns.Add(run);
    }

    private SpeakerEnrollmentSegmentCapture SnapshotLocked()
    {
        FinalizeOpenRunLocked();
        double noiseFloorRms = SpeakerEnrollmentQualityEvaluator.Median(_nonSpeechFrameRms);
        return new SpeakerEnrollmentSegmentCapture(
            _completedRuns.ToArray(),
            _collectedSpeechSamples,
            _pcmBuffer.Count,
            _speechSamplesWithRender,
            noiseFloorRms,
            _nonSpeechFrameRms.Count);
    }

    private void ResetLocked()
    {
        _completion = null;
        _activeAttemptId = 0;
        _pcmBuffer.Clear();
        _renderSpans.Clear();
        _completedRuns.Clear();
        _nonSpeechFrameRms.Clear();
        _previousRange = null;
        _originSample = null;
        _lastProbabilityFrameIndex = 0;
        _openRunStartSample = null;
        _openRunLastSpeechEndSample = 0;
        _collectedSpeechSamples = 0;
        _speechSamplesWithRender = 0;
        _requiredSpeechSamples = 0;
        _lastReportedPercent = -1;
        _requireRenderActive = false;
        _renderStartTimeoutSamples = 0;
        _convergenceSamples = 0;
        _firstRenderActiveSample = null;
        _samplesBeforeRenderActive = 0;
        _doubleTalkCollectionOpen = false;
    }
}
