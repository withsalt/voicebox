using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Modules.AudioFrontend.Adapters;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Core.Services.AudioService;
using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.VadService;
using VoiceBox.Core.Services.VadService.Models;

namespace VoiceBox.Assistant.SpeakerEnrollment;

/// <summary>
/// Owns hardware subscriptions, duplex audio start/stop, calibration stimulus playback and
/// segment recording for one speaker enrollment run.
/// </summary>
internal sealed class SpeakerEnrollmentCaptureSession : IAsyncDisposable
{
    private readonly IAudioDuplexService _audio;
    private readonly IVoiceActivityDetectionService _vad;
    private readonly int _speakerSampleRate;
    private readonly SpeakerEnrollmentOptions _options;
    private readonly ISpeakerEnrollmentStimulusPlayer? _stimulus;
    private readonly SpeakerCaptureFrameFactory _frames;
    private readonly SpeakerEnrollmentSegmentCollector _collector;
    private readonly SpeakerEnrollmentQualityEvaluator _quality;
    private readonly ILogger _logger;
    private readonly object _vadLock = new();
    private volatile bool _doubleTalkActive;
    private long _predictingAttemptId;
    private SpeakerEnrollmentProgressEventArgs? _activeSegment;
    private bool _audioStarted;
    private bool _subscriptionsAttached;
    private bool _disposed;

    public SpeakerEnrollmentCaptureSession(
        IAudioDuplexService audio,
        IVoiceActivityDetectionService vad,
        int speakerSampleRate,
        SpeakerEnrollmentOptions options,
        ISpeakerEnrollmentStimulusPlayer? stimulus,
        SpeakerCaptureFrameFactory frames,
        SpeakerEnrollmentQualityEvaluator quality,
        ILogger logger)
    {
        _audio = audio;
        _vad = vad;
        _speakerSampleRate = speakerSampleRate;
        _options = options;
        _stimulus = stimulus;
        _frames = frames;
        _collector = new SpeakerEnrollmentSegmentCollector(speakerSampleRate, options.MaxBridgeSilence);
        _quality = quality;
        _logger = logger;
    }

    public event EventHandler<SpeakerEnrollmentProgressEventArgs>? ProgressChanged;

    public void AttachSubscriptions()
    {
        if (_subscriptionsAttached)
            return;
        _audio.DuplexFrameCaptured += OnDuplexFrame;
        _vad.ProbabilityUpdated += OnProbability;
        _collector.Progress += OnCollectorProgress;
        _subscriptionsAttached = true;
    }

    public async Task StartAudioAsync(CancellationToken ct)
    {
        lock (_vadLock)
            _vad.Reset();
        await _audio.StartAsync(cancellationToken: ct).ConfigureAwait(false);
        _audioStarted = true;
    }

    public async Task StopAudioAsync(CancellationToken ct)
    {
        await _audio.StopAsync(ct).ConfigureAwait(false);
        _audioStarted = false;
    }

    public async Task<SegmentEvaluation> RecordSegmentAsync(
        SpeakerEnrollmentStage stage,
        SpeakerEnrollmentCondition condition,
        int index,
        int count,
        int attempt,
        int requiredSamples,
        ISpeakerEnrollmentPacer? pacer,
        CancellationToken ct)
    {
        var announce = new SpeakerEnrollmentProgressEventArgs
        {
            Kind = SpeakerEnrollmentProgressKind.SegmentStarted,
            Stage = stage,
            Condition = condition,
            SegmentIndex = index,
            SegmentCount = count,
            Attempt = attempt,
            Collected = TimeSpan.Zero,
            Required = TimeSpan.FromSeconds(requiredSamples / (double)_speakerSampleRate),
        };
        if (pacer is not null)
            await pacer.WaitForSegmentStartAsync(announce, ct).ConfigureAwait(false);
        Volatile.Write(ref _activeSegment, announce);
        ProgressChanged?.Invoke(this, announce);

        (SpeakerEnrollmentSegmentCollector.Capture? capture, bool timedOut) = await CaptureAsync(condition, requiredSamples, ct).ConfigureAwait(false);
        if (capture is { FailureReason: not SpeakerEnrollmentReasonCode.None })
        {
            RaiseSegmentOutcome(stage, condition, index, count, attempt, requiredSamples, null, capture.FailureReason);
            return new SegmentEvaluation(capture.FailureReason, SpeakerEnrollmentSegmentQuality.Empty, null);
        }

        if (timedOut)
        {
            SpeakerEnrollmentReasonCode timeoutReason = capture is null || capture.VadSpeechSamples == 0
                ? SpeakerEnrollmentReasonCode.NoSpeechDetected
                : SpeakerEnrollmentReasonCode.SegmentTimeout;
            SpeakerEnrollmentSegmentQuality quality = capture is null ? SpeakerEnrollmentSegmentQuality.Empty : _quality.SummarizeQuality(capture);
            RaiseSegmentOutcome(stage, condition, index, count, attempt, requiredSamples, quality, timeoutReason);
            return new SegmentEvaluation(timeoutReason, quality, null);
        }

        SegmentEvaluation evaluation = _quality.Evaluate(capture!, condition, index, requiredSamples);
        RaiseSegmentOutcome(stage, condition, index, count, attempt, requiredSamples, evaluation.Quality, evaluation.Reason);
        return evaluation;
    }

    public async ValueTask DisposeAsync()
    {
        if (_disposed)
            return;
        _disposed = true;

        _collector.End();
        if (_subscriptionsAttached)
            _collector.Progress -= OnCollectorProgress;
        await StopStimulusAsync().ConfigureAwait(false);
        if (_audioStarted || _audio.IsRecording || _audio.IsPlaying)
        {
            try { await _audio.StopAsync().ConfigureAwait(false); }
            catch (Exception ex) { _logger.LogWarning(ex, "Stop duplex audio after speaker enrollment failed."); }
            _audioStarted = false;
        }

        if (_subscriptionsAttached)
        {
            _audio.DuplexFrameCaptured -= OnDuplexFrame;
            _vad.ProbabilityUpdated -= OnProbability;
            _subscriptionsAttached = false;
        }

        try
        {
            lock (_vadLock)
                _vad.Reset();
        }
        catch { }
    }

    private async Task<(SpeakerEnrollmentSegmentCollector.Capture? Capture, bool TimedOut)> CaptureAsync(
        SpeakerEnrollmentCondition condition,
        int requiredSamples,
        CancellationToken ct)
    {
        bool doubleTalk = condition == SpeakerEnrollmentCondition.DoubleTalk;
        if (doubleTalk)
            await _stimulus!.StartAsync(ct).ConfigureAwait(false);

        _doubleTalkActive = doubleTalk;
        int renderTimeoutSamples = doubleTalk ? (int)Math.Ceiling(_options.DoubleTalkRenderStartTimeout.TotalSeconds * _speakerSampleRate) : 0;
        int convergenceSamples = doubleTalk ? (int)Math.Ceiling(_options.DoubleTalkAecConvergenceDelay.TotalSeconds * _speakerSampleRate) : 0;
        Task<SpeakerEnrollmentSegmentCollector.Capture> segment;
        lock (_vadLock)
        {
            _vad.Reset();
            segment = _collector.Begin(requiredSamples, doubleTalk, renderTimeoutSamples, convergenceSamples, out _);
        }

        try
        {
            SpeakerEnrollmentSegmentCollector.Capture completed = await segment.WaitAsync(_options.SegmentTimeout, ct).ConfigureAwait(false);
            return (completed, false);
        }
        catch (TimeoutException)
        {
            return (_collector.End(), true);
        }
        finally
        {
            _doubleTalkActive = false;
            if (!segment.IsCompleted)
                _collector.End();
            lock (_vadLock)
                _vad.Reset();
            if (doubleTalk)
                await StopStimulusAsync().ConfigureAwait(false);
        }
    }

    private void OnDuplexFrame(in DuplexAudioFrame frame)
    {
        if (!_collector.IsActive || !_frames.TryCreate(in frame, out SpeakerCaptureFrame identity))
            return;

        bool renderActive = identity.RenderRms >= _options.RenderActiveRms;
        try
        {
            lock (_vadLock)
            {
                long attemptId = _collector.ActiveAttemptId;
                if (attemptId == 0)
                    return;
                if (!_collector.TryAcceptIdentityFrame(attemptId, in identity, renderActive, out bool timelineGap))
                {
                    if (timelineGap)
                        _vad.Reset();
                    return;
                }

                _predictingAttemptId = attemptId;
                try
                {
                    CaptureRange sourceRange = identity.SourceRange;
                    var segment = AudioSegment.From(in sourceRange);
                    _vad.FeedAudio(identity.Audio.Span, in segment);
                }
                finally { _predictingAttemptId = 0; }
            }
        }
        catch (Exception ex)
        {
            _collector.Fail(ex);
        }
    }

    private void OnProbability(object? sender, VadProbabilityEventArgs e)
    {
        long attemptId = Volatile.Read(ref _predictingAttemptId);
        if (attemptId == 0)
            attemptId = _collector.ActiveAttemptId;
        if (attemptId == 0)
            return;
        _collector.OnProbability(attemptId, e);
    }

    private void OnCollectorProgress(int collected, int required)
    {
        SpeakerEnrollmentProgressEventArgs? segment = Volatile.Read(ref _activeSegment);
        ProgressChanged?.Invoke(this, new SpeakerEnrollmentProgressEventArgs
        {
            Kind = SpeakerEnrollmentProgressKind.Collecting,
            Stage = segment?.Stage ?? (_doubleTalkActive ? SpeakerEnrollmentStage.DoubleTalkEnrollment : SpeakerEnrollmentStage.CleanEnrollment),
            Condition = segment?.Condition ?? (_doubleTalkActive ? SpeakerEnrollmentCondition.DoubleTalk : SpeakerEnrollmentCondition.Clean),
            SegmentIndex = segment?.SegmentIndex ?? 0,
            SegmentCount = segment?.SegmentCount ?? 0,
            Attempt = segment?.Attempt ?? 0,
            Collected = TimeSpan.FromSeconds(collected / (double)_speakerSampleRate),
            Required = TimeSpan.FromSeconds(required / (double)_speakerSampleRate),
        });
    }

    private void RaiseSegmentOutcome(
        SpeakerEnrollmentStage stage,
        SpeakerEnrollmentCondition condition,
        int index,
        int count,
        int attempt,
        int requiredSamples,
        SpeakerEnrollmentSegmentQuality? quality,
        SpeakerEnrollmentReasonCode reason)
        => ProgressChanged?.Invoke(this, new SpeakerEnrollmentProgressEventArgs
        {
            Kind = SpeakerEnrollmentProgressKind.SegmentOutcome,
            Stage = stage,
            Condition = condition,
            SegmentIndex = index,
            SegmentCount = count,
            Attempt = attempt,
            Collected = quality?.Duration ?? TimeSpan.Zero,
            Required = TimeSpan.FromSeconds(requiredSamples / (double)_speakerSampleRate),
            QualitySnapshot = quality,
            ReasonCode = reason,
        });

    private async Task StopStimulusAsync()
    {
        if (_stimulus is null)
            return;
        try { await _stimulus.StopAsync(CancellationToken.None).ConfigureAwait(false); }
        catch (Exception ex) { _logger.LogDebug(ex, "Stopping the enrollment stimulus failed."); }
    }

    internal readonly record struct SegmentEvaluation(
        SpeakerEnrollmentReasonCode Reason,
        SpeakerEnrollmentSegmentQuality Quality,
        SpeakerProfileBuilder.SegmentEmbedding? Embedding)
    {
        public bool Accepted => Reason == SpeakerEnrollmentReasonCode.SegmentAccepted && Embedding is not null;
    }
}
