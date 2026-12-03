using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Modules.AudioFrontend.Adapters;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Core.Services.AcousticProcessing;
using VoiceBox.Core.Services.AudioService;
using VoiceBox.Core.Services.SpeakerService;
using VoiceBox.Core.Services.VadService;

namespace VoiceBox.Assistant.SpeakerEnrollment;

/// <summary>
/// Owner enrollment on the identity tap (after the capture processor / AEC / APM, before any
/// independent DNR) — the same tap and fingerprint the online verifier uses. It records several
/// clean segments, optionally several controlled double-talk segments while a calibration stimulus
/// plays through the real output path, runs an independent confirmation per bank with the online
/// window rules, and only then overwrites the owner-speaker-profile-v2 file for the current front end.
/// The assistant must not be running; the duplex service is used exclusively.
/// </summary>
public sealed class SpeakerEnrollmentCoordinator
{
    private readonly IAudioDuplexService _audio;
    private readonly IVoiceActivityDetectService _vad;
    private readonly ISpeakerService _speaker;
    private readonly VoiceAssistantSpeakerOptions _speakerOptions;
    private readonly SpeakerEnrollmentOptions _options;
    private readonly ISpeakerEnrollmentStimulusPlayer? _stimulus;
    private readonly ILogger _logger;
    private readonly SpeakerCaptureDescriptor _descriptor;
    private readonly SpeakerCaptureFrameFactory _frames;
    private readonly SpeakerEnrollmentQualityEvaluator _quality;
    private readonly SpeakerEnrollmentProfileAssembler _assembler;
    private int _running;
    private SpeakerEnrollmentCheckpoint? _pending;

    public SpeakerEnrollmentCoordinator(
        IAudioDuplexService audio,
        IVoiceActivityDetectService vad,
        ISpeakerService speaker,
        VoiceAssistantSpeakerOptions speakerOptions,
        SpeakerEnrollmentOptions? enrollmentOptions = null,
        ISpeakerEnrollmentStimulusPlayer? stimulusPlayer = null,
        IAcousticProcessingMetricsSource? acousticDiagnostics = null,
        ILogger<SpeakerEnrollmentCoordinator>? logger = null)
    {
        _audio = audio ?? throw new ArgumentNullException(nameof(audio));
        _vad = vad ?? throw new ArgumentNullException(nameof(vad));
        _speaker = speaker ?? throw new ArgumentNullException(nameof(speaker));
        _speakerOptions = speakerOptions ?? throw new ArgumentNullException(nameof(speakerOptions));
        _options = enrollmentOptions ?? new SpeakerEnrollmentOptions();
        _stimulus = stimulusPlayer;
        _logger = logger ?? NullLogger<SpeakerEnrollmentCoordinator>.Instance;
        _ = _speakerOptions.ResolveProfilePath();
        if (_speakerOptions.Confirmation is null)
            throw new ArgumentException("Speaker.Confirmation must not be null.", nameof(speakerOptions));
        ValidateEnrollmentOptions(_options);
        _descriptor = SpeakerCaptureDescriptor.FromDuplexService(_audio, acousticDiagnostics);
        ValidateAudioFormat();
        _frames = new SpeakerCaptureFrameFactory(_descriptor);
        _quality = new SpeakerEnrollmentQualityEvaluator(_speaker, _options);
        var builder = new SpeakerProfileBuilder(_speaker, _options);
        float threshold = _speakerOptions.Confirmation.Threshold ?? _speakerOptions.Threshold ?? _speaker.Threshold;
        if (!float.IsFinite(threshold) || threshold is < -1f or > 1f)
            throw new ArgumentException($"Speaker threshold {threshold} must be within [-1, 1].", nameof(speakerOptions));
        _assembler = new SpeakerEnrollmentProfileAssembler(_speaker, _descriptor, _options, builder, threshold, _logger);
    }

    public event EventHandler<SpeakerEnrollmentProgressEventArgs>? ProgressChanged;

    public string ProfilePath => _speakerOptions.ResolveProfilePath();

    /// <summary>Frozen identity-tap fingerprint the new variant will carry.</summary>
    public string FrontendFingerprint => _descriptor.FrontendFingerprint;

    /// <summary>
    /// Accepted segments kept after a failed <see cref="EnrollAsync(CancellationToken)"/>; the next
    /// call continues here instead of re-recording earlier segments. Null when nothing is pending.
    /// </summary>
    public SpeakerEnrollmentResumeInfo? PendingResume => _pending?.ToResumeInfo();

    /// <summary>Drops kept segments so the next <see cref="EnrollAsync(CancellationToken)"/> starts from clean segment 1.</summary>
    public void DiscardPendingEnrollment()
    {
        if (Volatile.Read(ref _running) != 0)
            throw new InvalidOperationException("Cannot discard a pending enrollment while enrollment is running.");
        _pending = null;
    }

    /// <summary>True when a v2 profile exists and holds a usable variant for the current front end.</summary>
    public bool HasUsableProfile(bool requireDoubleTalkBank = false) => _assembler.HasUsableProfile(ProfilePath, requireDoubleTalkBank);

    /// <summary>
    /// Records every segment back-to-back and completes the profile. A later call on the same
    /// instance after a quality-gate or confirmation failure continues from the failed segment
    /// and keeps embeddings that already passed.
    /// </summary>
    public Task<SpeakerEnrollmentResult> EnrollAsync(CancellationToken ct = default) => EnrollCoreAsync(pacer: null, ct);

    /// <summary>
    /// Records the profile, asking <paramref name="pacer"/> before each segment attempt so an
    /// interactive host can show the prompt and wait for the user. Collection and the segment timeout
    /// only start after the pacer returns.
    /// </summary>
    public Task<SpeakerEnrollmentResult> EnrollAsync(ISpeakerEnrollmentPacer pacer, CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(pacer);
        return EnrollCoreAsync(pacer, ct);
    }

    private async Task<SpeakerEnrollmentResult> EnrollCoreAsync(ISpeakerEnrollmentPacer? pacer, CancellationToken ct)
    {
        if (Interlocked.CompareExchange(ref _running, 1, 0) != 0)
            throw new InvalidOperationException("Speaker enrollment is already running.");
        if (_audio.IsRecording || _audio.IsPlaying)
        {
            Interlocked.Exchange(ref _running, 0);
            throw new InvalidOperationException("Cannot enroll a speaker while the duplex audio service is already running.");
        }

        bool wantDoubleTalk = _options.DoubleTalkSegmentCount > 0;
        if (wantDoubleTalk && _stimulus is null)
        {
            Interlocked.Exchange(ref _running, 0);
            throw new InvalidOperationException(
                "Double-talk enrollment requires an ISpeakerEnrollmentStimulusPlayer; pass DoubleTalkSegmentCount = 0 to enroll the clean bank only.");
        }

        var captureSession = new SpeakerEnrollmentCaptureSession(_audio, _vad, _speaker.SampleRate, _options, _stimulus, _frames, _quality, _logger);
        captureSession.ProgressChanged += OnSessionProgress;
        captureSession.AttachSubscriptions();

        bool resuming = _pending is not null;
        SpeakerEnrollmentCheckpoint session = (_pending ?? new SpeakerEnrollmentCheckpoint()).Clone();
        try
        {
            RaiseProgress(new SpeakerEnrollmentProgressEventArgs
            {
                Stage = SpeakerEnrollmentStage.PreparingFrontend,
            });
            if (resuming)
            {
                _logger.LogInformation(
                    "Resuming owner enrollment from {Stage} segment {Index} (kept clean={Clean}, doubleTalk={DoubleTalk}).",
                    session.NextStage,
                    session.NextIndex + 1,
                    session.Clean.Count,
                    session.DoubleTalk.Count);
                RaiseProgress(new SpeakerEnrollmentProgressEventArgs
                {
                    Kind = SpeakerEnrollmentProgressKind.Resumed,
                    Stage = session.NextStage,
                    SegmentIndex = session.NextIndex,
                    SegmentCount = session.NextStage switch
                    {
                        SpeakerEnrollmentStage.CleanEnrollment => _options.CleanSegmentCount,
                        SpeakerEnrollmentStage.DoubleTalkEnrollment => _options.DoubleTalkSegmentCount,
                        _ => 1,
                    },
                    Attempt = 1,
                });
            }

            await captureSession.StartAudioAsync(ct).ConfigureAwait(false);

            int requiredSamples = SamplesFor(_options.SegmentSpeech);
            int confirmationSamples = SamplesFor(_options.ConfirmationSpeech);
            SpeakerEnrollmentStage resumeStage = session.NextStage;
            int resumeIndex = session.NextIndex;

            if (resumeStage == SpeakerEnrollmentStage.CleanEnrollment)
            {
                await CollectSegmentsAsync(
                    captureSession,
                    SpeakerEnrollmentStage.CleanEnrollment,
                    SpeakerEnrollmentCondition.Clean,
                    _options.CleanSegmentCount,
                    requiredSamples,
                    session.Clean,
                    resumeIndex,
                    session,
                    pacer,
                    ct).ConfigureAwait(false);
                bool needDoubleTalk = wantDoubleTalk && session.DoubleTalk.Count < _options.DoubleTalkSegmentCount;
                resumeStage = needDoubleTalk ? SpeakerEnrollmentStage.DoubleTalkEnrollment : SpeakerEnrollmentStage.CleanConfirmation;
                resumeIndex = needDoubleTalk ? session.DoubleTalk.Count : 0;
                Persist(session, resumeStage, resumeIndex);
            }

            if (wantDoubleTalk && resumeStage == SpeakerEnrollmentStage.DoubleTalkEnrollment)
            {
                await CollectSegmentsAsync(
                    captureSession,
                    SpeakerEnrollmentStage.DoubleTalkEnrollment,
                    SpeakerEnrollmentCondition.DoubleTalk,
                    _options.DoubleTalkSegmentCount,
                    requiredSamples,
                    session.DoubleTalk,
                    resumeIndex,
                    session,
                    pacer,
                    ct).ConfigureAwait(false);
                Persist(session, SpeakerEnrollmentStage.CleanConfirmation, 0);
            }

            RaiseProgress(new SpeakerEnrollmentProgressEventArgs
            {
                Stage = SpeakerEnrollmentStage.BuildingProfile,
            });
            SpeakerBankBuildResult cleanBank = BuildRequiredBank(session, SpeakerEnrollmentCondition.Clean, _options.MinCleanSegmentsRetained);
            SpeakerBankBuildResult? doubleTalkBank = wantDoubleTalk
                ? BuildRequiredBank(session, SpeakerEnrollmentCondition.DoubleTalk, _options.MinDoubleTalkSegmentsRetained)
                : null;

            double cleanConfirmation = await ConfirmBankWithCheckpointAsync(
                captureSession,
                session,
                SpeakerEnrollmentCondition.Clean,
                cleanBank.Bank,
                wantDoubleTalk,
                confirmationSamples,
                pacer,
                ct).ConfigureAwait(false);
            double doubleTalkConfirmation = doubleTalkBank is null
                ? double.NaN
                : await ConfirmBankWithCheckpointAsync(
                    captureSession,
                    session,
                    SpeakerEnrollmentCondition.DoubleTalk,
                    doubleTalkBank.Bank,
                    wantDoubleTalk,
                    confirmationSamples,
                    pacer,
                    ct).ConfigureAwait(false);

            Persist(session, SpeakerEnrollmentStage.SavingProfile, 0);
            await captureSession.StopAudioAsync(ct).ConfigureAwait(false);

            RaiseProgress(new SpeakerEnrollmentProgressEventArgs
            {
                Stage = SpeakerEnrollmentStage.SavingProfile,
            });
            SpeakerEnrollmentResult result;
            try
            {
                result = await _assembler.SaveProfileAsync(ProfilePath, cleanBank, doubleTalkBank, cleanConfirmation, doubleTalkConfirmation, session.RetriedSegments, ct)
                    .ConfigureAwait(false);
            }
            catch
            {
                Persist(session, SpeakerEnrollmentStage.SavingProfile, 0);
                throw;
            }

            _pending = null;
            RaiseProgress(new SpeakerEnrollmentProgressEventArgs
            {
                Stage = SpeakerEnrollmentStage.Completed,
            });
            return result;
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            RaiseProgress(new SpeakerEnrollmentProgressEventArgs
            {
                Stage = SpeakerEnrollmentStage.Failed,
                ReasonCode = (ex as SpeakerEnrollmentException)?.Reason ?? SpeakerEnrollmentReasonCode.None,
            });
            throw;
        }
        finally
        {
            try
            {
                await captureSession.DisposeAsync().ConfigureAwait(false);
                captureSession.ProgressChanged -= OnSessionProgress;
            }
            finally
            {
                Interlocked.Exchange(ref _running, 0);
            }
        }
    }

    private SpeakerBankBuildResult BuildRequiredBank(SpeakerEnrollmentCheckpoint session, SpeakerEnrollmentCondition condition, int minRetained)
    {
        bool isClean = condition == SpeakerEnrollmentCondition.Clean;
        List<SpeakerEnrollmentSegmentEmbedding> segments = isClean ? session.Clean : session.DoubleTalk;
        SpeakerBankBuildResult? built = _assembler.TryBuildBank(segments, minRetained);
        if (built is not null && built.Bank.IsUsable && built.Retained.Count >= minRetained)
            return built;

        SpeakerEnrollmentStage rebuildStage = isClean ? SpeakerEnrollmentStage.CleanEnrollment : SpeakerEnrollmentStage.DoubleTalkEnrollment;
        if (isClean)
            session.ResetCleanForRebuild();
        else
            session.ResetDoubleTalkForRebuild();
        Persist(session, rebuildStage, 0);

        string label = isClean ? "clean" : "double-talk";
        string message = built is null
            ? $"{label} 段无法构建 bank。"
            : $"{label} 段保留 {built.Retained.Count} 段，少于要求的 {minRetained} 段（剔除离群 {built.Discarded.Count} 段）。";
        throw Failure(SpeakerEnrollmentReasonCode.NotEnoughSegments, message, rebuildStage, 0);
    }

    private async Task<double> ConfirmBankWithCheckpointAsync(
        SpeakerEnrollmentCaptureSession captureSession,
        SpeakerEnrollmentCheckpoint session,
        SpeakerEnrollmentCondition condition,
        SpeakerPrototypeBank bank,
        bool wantDoubleTalk,
        int confirmationSamples,
        ISpeakerEnrollmentPacer? pacer,
        CancellationToken ct)
    {
        bool isClean = condition == SpeakerEnrollmentCondition.Clean;
        if (isClean && session.CleanConfirmationPassed)
            return session.CleanConfirmationScore;
        if (!isClean && session.DoubleTalkConfirmationPassed)
            return session.DoubleTalkConfirmationScore;

        SpeakerEnrollmentStage stage = isClean ? SpeakerEnrollmentStage.CleanConfirmation : SpeakerEnrollmentStage.DoubleTalkConfirmation;
        Persist(session, stage, 0);
        double score;
        try
        {
            score = await _assembler.ConfirmBankAsync(captureSession, stage, condition, bank, _speakerOptions.Confirmation, confirmationSamples, pacer, ct)
                .ConfigureAwait(false);
        }
        catch (Exception ex) when (ex is SpeakerEnrollmentException or OperationCanceledException)
        {
            Persist(session, stage, 0);
            throw;
        }

        if (isClean)
        {
            session.CleanConfirmationPassed = true;
            session.CleanConfirmationScore = score;
            Persist(session, wantDoubleTalk ? SpeakerEnrollmentStage.DoubleTalkConfirmation : SpeakerEnrollmentStage.SavingProfile, 0);
        }
        else
        {
            session.DoubleTalkConfirmationPassed = true;
            session.DoubleTalkConfirmationScore = score;
        }

        return score;
    }

    private async Task CollectSegmentsAsync(
        SpeakerEnrollmentCaptureSession captureSession,
        SpeakerEnrollmentStage stage,
        SpeakerEnrollmentCondition condition,
        int count,
        int requiredSamples,
        List<SpeakerEnrollmentSegmentEmbedding> segments,
        int startIndex,
        SpeakerEnrollmentCheckpoint session,
        ISpeakerEnrollmentPacer? pacer,
        CancellationToken ct)
    {
        for (int index = startIndex; index < count; index++)
        {
            Persist(session, stage, index);
            SpeakerEnrollmentSegmentEvaluation evaluation = default;
            for (int attempt = 1; attempt <= _options.MaxAttemptsPerSegment; attempt++)
            {
                evaluation = await captureSession.RecordSegmentAsync(stage, condition, index, count, attempt, requiredSamples, pacer, ct).ConfigureAwait(false);
                if (evaluation.Accepted)
                    break;
                session.RetriedSegments++;
                Persist(session, stage, index);
                _logger.LogInformation(
                    "Enrollment segment retried: condition={Condition}, segment={Segment}/{Count}, attempt={Attempt}, reason={Reason}.",
                    condition,
                    index + 1,
                    count,
                    attempt,
                    evaluation.Reason);
            }

            if (!evaluation.Accepted)
            {
                throw Failure(
                    SpeakerEnrollmentReasonCode.TooManyRetries,
                    $"{condition} 第 {index + 1} 段连续 {_options.MaxAttemptsPerSegment} 次未通过质量门（最后原因 {evaluation.Reason}）。",
                    stage,
                    index);
            }

            segments.Add(evaluation.Embedding!);
        }
    }

    private void OnSessionProgress(object? sender, SpeakerEnrollmentProgressEventArgs args) => RaiseProgress(args);

    private void RaiseProgress(SpeakerEnrollmentProgressEventArgs args)
    {
        foreach (Delegate subscriber in ProgressChanged?.GetInvocationList() ?? [])
        {
            try { ((EventHandler<SpeakerEnrollmentProgressEventArgs>)subscriber).Invoke(this, args); }
            catch (Exception ex) { _logger.LogDebug(ex, "Speaker enrollment progress subscriber failed."); }
        }
    }

    private int SamplesFor(TimeSpan duration) => checked((int)Math.Ceiling(duration.TotalSeconds * _speaker.SampleRate));

    private void ValidateAudioFormat()
    {
        if (_descriptor.SampleRate != _speaker.SampleRate || _descriptor.Channels != 1)
        {
            throw new InvalidOperationException(
                "Speaker enrollment requires the duplex identity tap to match the SpeakerService: " +
                $"audio={_descriptor.SampleRate}Hz/{_descriptor.Channels}ch, speaker={_speaker.SampleRate}Hz/1ch.");
        }
    }

    private static void ValidateEnrollmentOptions(SpeakerEnrollmentOptions options)
    {
        if (options.CleanSegmentCount < 1)
            throw new ArgumentException("CleanSegmentCount must be >= 1.", nameof(options));
        if (options.DoubleTalkSegmentCount < 0)
            throw new ArgumentException("DoubleTalkSegmentCount must be >= 0.", nameof(options));
        if (options.SegmentSpeech <= TimeSpan.Zero)
            throw new ArgumentException("SegmentSpeech must be > 0.", nameof(options));
        if (options.ConfirmationSpeech <= TimeSpan.Zero)
            throw new ArgumentException("ConfirmationSpeech must be > 0.", nameof(options));
        if (options.SegmentTimeout < options.SegmentSpeech)
            throw new ArgumentException("SegmentTimeout must be >= SegmentSpeech.", nameof(options));
        if (options.SegmentTimeout < options.ConfirmationSpeech)
            throw new ArgumentException("SegmentTimeout must be >= ConfirmationSpeech.", nameof(options));
        if (options.MaxAttemptsPerSegment < 1)
            throw new ArgumentException("MaxAttemptsPerSegment must be >= 1.", nameof(options));
        if (options.MinCleanSegmentsRetained < SpeakerPrototypeBank.MinPrototypes || options.MinCleanSegmentsRetained > options.CleanSegmentCount)
        {
            throw new ArgumentException($"MinCleanSegmentsRetained must be within [{SpeakerPrototypeBank.MinPrototypes}, CleanSegmentCount].", nameof(options));
        }

        if (options.DoubleTalkSegmentCount > 0 &&
            (options.MinDoubleTalkSegmentsRetained < SpeakerPrototypeBank.MinPrototypes || options.MinDoubleTalkSegmentsRetained > options.DoubleTalkSegmentCount))
        {
            throw new ArgumentException($"MinDoubleTalkSegmentsRetained must be within [{SpeakerPrototypeBank.MinPrototypes}, DoubleTalkSegmentCount].", nameof(options));
        }

        if (options.MaxPrototypesPerBank < options.MinPrototypesPerBank ||
            options.MinPrototypesPerBank < SpeakerPrototypeBank.MinPrototypes ||
            options.MaxPrototypesPerBank > SpeakerPrototypeBank.MaxPrototypes)
        {
            throw new ArgumentException("Prototype counts must satisfy 2 <= Min <= Max <= 8.", nameof(options));
        }

        if (!float.IsFinite(options.MinimumRms) || options.MinimumRms < 0f)
            throw new ArgumentException("MinimumRms must be finite and >= 0.", nameof(options));
        if (!double.IsFinite(options.MaxClippingRatio) || options.MaxClippingRatio is < 0 or > 1)
            throw new ArgumentException("MaxClippingRatio must be finite and within [0, 1].", nameof(options));
        if (!double.IsFinite(options.MaxDcOffset) || options.MaxDcOffset < 0)
            throw new ArgumentException("MaxDcOffset must be finite and >= 0.", nameof(options));
        if (!double.IsFinite(options.MinSpeechRatio) || !double.IsFinite(options.MaxSpeechRatio)
            || options.MinSpeechRatio is < 0 or > 1 || options.MaxSpeechRatio is < 0 or > 1 || options.MinSpeechRatio > options.MaxSpeechRatio)
        {
            throw new ArgumentException("MinSpeechRatio/MaxSpeechRatio must be finite within [0, 1] and Min <= Max.", nameof(options));
        }
        if (!double.IsFinite(options.MinRenderActiveRatio) || options.MinRenderActiveRatio is < 0 or > 1)
            throw new ArgumentException("MinRenderActiveRatio must be finite and within [0, 1].", nameof(options));
        if (!double.IsFinite(options.MinWithinSegmentSimilarity) || options.MinWithinSegmentSimilarity is < -1 or > 1)
            throw new ArgumentException("MinWithinSegmentSimilarity must be finite and within [-1, 1].", nameof(options));
        if (!double.IsFinite(options.OutlierMadMultiplier) || options.OutlierMadMultiplier < 0)
            throw new ArgumentException("OutlierMadMultiplier must be finite and >= 0.", nameof(options));
        if (!double.IsFinite(options.OutlierMadFloor) || options.OutlierMadFloor < 0)
            throw new ArgumentException("OutlierMadFloor must be finite and >= 0.", nameof(options));
        if (!float.IsFinite(options.RenderActiveRms) || options.RenderActiveRms < 0f)
            throw new ArgumentException("RenderActiveRms must be finite and >= 0.", nameof(options));
    }

    private void Persist(SpeakerEnrollmentCheckpoint session, SpeakerEnrollmentStage stage, int index)
    {
        session.NextStage = stage;
        session.NextIndex = index;
        _pending = session.Clone();
    }

    private static SpeakerEnrollmentException Failure(
        SpeakerEnrollmentReasonCode reason,
        string message,
        SpeakerEnrollmentStage stage = SpeakerEnrollmentStage.Failed,
        int segmentIndex = 0)
        => new(reason, message, stage, segmentIndex);
}
