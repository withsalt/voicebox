using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Modules.AudioFrontend.Adapters;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Core.Services.AudioService;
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
    private readonly IVoiceActivityDetectService _vad;
    private readonly int _speakerSampleRate;
    private readonly SpeakerEnrollmentOptions _options;
    private readonly ISpeakerEnrollmentStimulusPlayer? _stimulus;
    private readonly SpeakerCaptureFrameFactory _frames;
    private readonly SpeakerEnrollmentSegmentCollector _collector;
    private readonly SpeakerEnrollmentQualityEvaluator _quality;
    private readonly ILogger _logger;
    private readonly object _vadLock = new();
    private volatile bool _doubleTalkActive;
    private SpeakerEnrollmentProgressEventArgs? _activeSegment;
    private bool _audioStarted;
    private bool _subscriptionsAttached;
    private bool _disposed;

    public SpeakerEnrollmentCaptureSession(
        IAudioDuplexService audio,
        IVoiceActivityDetectService vad,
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
        _collector = new SpeakerEnrollmentSegmentCollector();
        _quality = quality;
        _logger = logger;
    }

    public event EventHandler<SpeakerEnrollmentProgressEventArgs>? ProgressChanged;

    public void AttachSubscriptions()
    {
        if (_subscriptionsAttached)
            return;
        _audio.OnDuplexAudioFrame += OnDuplexFrame;
        _vad.OnSpeaking += OnSpeaking;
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

    public async Task<SpeakerEnrollmentSegmentEvaluation> RecordSegmentAsync(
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

        SpeakerEnrollmentSegmentCapture capture;
        try
        {
            capture = await CaptureAsync(condition, requiredSamples, ct).ConfigureAwait(false);
        }
        catch (SpeakerEnrollmentSegmentException ex)
        {
            RaiseSegmentOutcome(stage, condition, index, count, attempt, requiredSamples, null, ex.Reason);
            return new SpeakerEnrollmentSegmentEvaluation(ex.Reason, SpeakerEnrollmentSegmentQuality.Empty, null);
        }
        catch (TimeoutException)
        {
            RaiseSegmentOutcome(stage, condition, index, count, attempt, requiredSamples, null, SpeakerEnrollmentReasonCode.SegmentTimeout);
            return new SpeakerEnrollmentSegmentEvaluation(SpeakerEnrollmentReasonCode.SegmentTimeout, SpeakerEnrollmentSegmentQuality.Empty, null);
        }

        SpeakerEnrollmentSegmentEvaluation evaluation = _quality.Evaluate(capture, condition, index, requiredSamples);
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
            _audio.OnDuplexAudioFrame -= OnDuplexFrame;
            _vad.OnSpeaking -= OnSpeaking;
            _subscriptionsAttached = false;
        }

        try
        {
            lock (_vadLock)
                _vad.Reset();
        }
        catch { }
    }

    private async Task<SpeakerEnrollmentSegmentCapture> CaptureAsync(SpeakerEnrollmentCondition condition, int requiredSamples, CancellationToken ct)
    {
        lock (_vadLock)
            _vad.Reset();
        bool doubleTalk = condition == SpeakerEnrollmentCondition.DoubleTalk;
        if (doubleTalk)
            await _stimulus!.StartAsync(ct).ConfigureAwait(false);

        _doubleTalkActive = doubleTalk;
        try
        {
            Task<SpeakerEnrollmentSegmentCapture> segment = _collector.Begin(requiredSamples);
            return await segment.WaitAsync(_options.SegmentTimeout, ct).ConfigureAwait(false);
        }
        finally
        {
            _doubleTalkActive = false;
            _collector.End();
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
            _collector.OnIdentityFrame(in identity, renderActive);
            lock (_vadLock)
                _vad.Predict(identity.Audio.Span);
        }
        catch (Exception ex)
        {
            _collector.Fail(ex);
        }
    }

    private void OnSpeaking(object? sender, VADEventArgs e)
    {
        if (e.Data.Length == 0)
            return;
        _collector.OnSpeech(e.Data);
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
}
