using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Capabilities.AudioFrontend.Adapters;
using VoiceBox.Assistant.Capabilities.Speaker.Models;
using VoiceBox.Assistant.Capabilities.Speaker.Policies;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Core.Services.AcousticProcessing;
using VoiceBox.Core.Services.AudioService;
using VoiceBox.Core.Services.SpeakerService;
using VoiceBox.Core.Services.VadService;

namespace VoiceBox.Assistant.SpeakerEnrollment;

/// <summary>
/// Multi-user speaker enrollment on the identity tap (after the capture processor / AEC / APM,
/// before any independent DNR) — the same tap and fingerprint the online 1:N verifier uses.
/// Records clean, wakeup-phrase, and optional controlled double-talk segments, performs targeted
/// outlier replacement, runs independent confirmation and cross-user collision screening, and
/// persists to the directory-based <c>speaker-registry-v1</c> store atomically.
/// </summary>
public sealed class SpeakerEnrollmentCoordinator
{
    private readonly IAudioDuplexService _audio;
    private readonly IVoiceActivityDetectionService _vad;
    private readonly IStreamingSpeakerService _speaker;
    private readonly VoiceAssistantSpeakerOptions _speakerOptions;
    private readonly SpeakerEnrollmentOptions _options;
    private readonly ISpeakerEnrollmentStimulusPlayer? _stimulus;
    private readonly ILogger _logger;
    private readonly IdentityCaptureDescriptor _descriptor;
    private readonly IdentityCaptureFrameFactory _frames;
    private readonly SpeakerEnrollmentQualityEvaluator _quality;
    private readonly SpeakerProfileBuilder _builder;
    private int _running;
    private string? _activeUserId;
    private string? _pendingUserId;
    private SpeakerEnrollmentCheckpoint? _pending;

    public SpeakerEnrollmentCoordinator(
        IAudioDuplexService audio,
        IVoiceActivityDetectionService vad,
        IStreamingSpeakerService speaker,
        VoiceAssistantSpeakerOptions speakerOptions,
        SpeakerEnrollmentOptions? enrollmentOptions = null,
        ISpeakerEnrollmentStimulusPlayer? stimulusPlayer = null,
        IAcousticProcessingMetricsSource? acousticDiagnostics = null,
        ILogger<SpeakerEnrollmentCoordinator>? logger = null,
        TimeProvider? timeProvider = null)
    {
        _audio = audio ?? throw new ArgumentNullException(nameof(audio));
        _vad = vad ?? throw new ArgumentNullException(nameof(vad));
        _speaker = speaker ?? throw new ArgumentNullException(nameof(speaker));
        _speakerOptions = speakerOptions ?? throw new ArgumentNullException(nameof(speakerOptions));
        _options = enrollmentOptions ?? new SpeakerEnrollmentOptions();
        _stimulus = stimulusPlayer;
        _logger = logger ?? NullLogger<SpeakerEnrollmentCoordinator>.Instance;
        _ = _speakerOptions.ResolveRegistryDirectory();
        _options.Validate(nameof(enrollmentOptions));
        _descriptor = IdentityCaptureDescriptorFactory.FromDuplexService(_audio, acousticDiagnostics);
        ValidateAudioFormat();
        _frames = new IdentityCaptureFrameFactory(_descriptor);
        _quality = new SpeakerEnrollmentQualityEvaluator(_speaker, _options);
        SpeakerDecisionPolicy.ValidateThresholds(_speakerOptions.Thresholds, explicitHighConfidenceThreshold: null, nameof(speakerOptions));
        SpeakerDecisionPolicy.ValidateCohort(_speaker, _speakerOptions);
        _builder = new SpeakerProfileBuilder(_speaker, _options, _descriptor, _speakerOptions, _logger, timeProvider ?? TimeProvider.System);
    }

    public event EventHandler<SpeakerEnrollmentProgressEventArgs>? ProgressChanged;

    public string RegistryDirectory => _speakerOptions.ResolveRegistryDirectory();

    public string FrontendFingerprint => _descriptor.FrontendFingerprint;

    public SpeakerEnrollmentResumeInfo? PendingResume => _pending?.ToResumeInfo();

    public string? PendingUserId => _pendingUserId;

    public void DiscardPendingEnrollment()
    {
        if (Volatile.Read(ref _running) != 0)
            throw new InvalidOperationException("Cannot discard a pending enrollment while enrollment is running.");
        _pending = null;
        _pendingUserId = null;
    }

    public IReadOnlyList<AssistantUserProfile> ListRegisteredUsers() => _builder.ListRegisteredUsers(RegistryDirectory);

    public bool HasUsableProfile(string userId, bool requireDoubleTalkBank = false)
        => _builder.HasUsableProfile(RegistryDirectory, userId, requireDoubleTalkBank);

    public bool HasAnyUsableProfile(bool requireDoubleTalkBank = false) => _builder.HasAnyUsableProfile(RegistryDirectory, requireDoubleTalkBank);

    public Task<bool> RemoveUserAsync(string userId, CancellationToken ct = default)
    {
        if (Volatile.Read(ref _running) != 0)
            throw new InvalidOperationException("Cannot remove a user while enrollment is running.");
        return _builder.RemoveUserAsync(RegistryDirectory, userId, ct);
    }

    public Task<SpeakerEnrollmentResult> EnrollAsync(AssistantUserProfile user, CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(user);
        return EnrollCoreAsync(user, pacer: null, ct);
    }

    public Task<SpeakerEnrollmentResult> EnrollAsync(AssistantUserProfile user, ISpeakerEnrollmentPacer pacer, CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(user);
        ArgumentNullException.ThrowIfNull(pacer);
        return EnrollCoreAsync(user, pacer, ct);
    }

    private async Task<SpeakerEnrollmentResult> EnrollCoreAsync(AssistantUserProfile user, ISpeakerEnrollmentPacer? pacer, CancellationToken ct)
    {
        if (Interlocked.CompareExchange(ref _running, 1, 0) != 0)
            throw new InvalidOperationException("Speaker enrollment is already running.");
        if (_audio.IsRecording || _audio.IsPlaying)
        {
            Interlocked.Exchange(ref _running, 0);
            throw new InvalidOperationException("Cannot enroll a speaker while the duplex audio service is already running.");
        }

        bool wantDoubleTalk = _options.DoubleTalkSegmentCount > 0;
        bool wantWakeupPhrase = _options.WakeupPhraseSegmentCount > 0;
        if (wantDoubleTalk && _stimulus is null)
        {
            Interlocked.Exchange(ref _running, 0);
            throw new InvalidOperationException(
                "Double-talk enrollment requires an ISpeakerEnrollmentStimulusPlayer; pass DoubleTalkSegmentCount = 0 to enroll the clean bank only.");
        }

        try { SpeakerDecisionPolicy.ValidateCohort(_speaker, _speakerOptions); }
        catch
        {
            Interlocked.Exchange(ref _running, 0);
            throw;
        }

        var captureSession = new SpeakerEnrollmentCaptureSession(_audio, _vad, _speaker.SampleRate, _options, _stimulus, _frames, _quality, _logger);
        captureSession.ProgressChanged += OnSessionProgress;
        captureSession.AttachSubscriptions();

        bool resuming = _pending is not null && string.Equals(_pendingUserId, user.UserId, StringComparison.Ordinal);
        if (!resuming)
        {
            // Never retain another user's incomplete checkpoint across a user switch.
            _pending = null;
            _pendingUserId = null;
        }

        SpeakerEnrollmentCheckpoint session = (resuming ? _pending! : new SpeakerEnrollmentCheckpoint()).Clone();
        _activeUserId = user.UserId;
        try
        {
            ct.ThrowIfCancellationRequested();
            RaiseProgress(new SpeakerEnrollmentProgressEventArgs { Stage = SpeakerEnrollmentStage.PreparingFrontend });
            if (resuming)
            {
                _logger.LogInformation(
                    "Resuming speaker enrollment for user '{UserId}' from {Stage} segment {Index} (kept clean={Clean}, doubleTalk={DoubleTalk}).",
                    user.UserId, session.NextStage, session.NextIndex + 1, session.Clean.Count, session.DoubleTalk.Count);
                RaiseProgress(new SpeakerEnrollmentProgressEventArgs
                {
                    Kind = SpeakerEnrollmentProgressKind.Resumed,
                    Stage = session.NextStage,
                    SegmentIndex = session.NextIndex,
                    SegmentCount = session.NextStage switch
                    {
                        SpeakerEnrollmentStage.CleanEnrollment => _options.CleanSegmentCount,
                        SpeakerEnrollmentStage.WakeupPhraseEnrollment => _options.WakeupPhraseSegmentCount,
                        SpeakerEnrollmentStage.DoubleTalkEnrollment => _options.DoubleTalkSegmentCount,
                        _ => 1,
                    },
                    Attempt = 1,
                });
            }

            await captureSession.StartAudioAsync(ct).ConfigureAwait(false);

            int requiredSamples = SamplesFor(_options.SegmentDuration);
            int wakeupSamples = SamplesFor(_options.WakeupPhraseDuration);
            int confirmationSamples = SamplesFor(_options.ConfirmationDuration);
            SpeakerEnrollmentStage resumeStage = session.NextStage;
            int resumeIndex = session.NextIndex;

            if (resumeStage == SpeakerEnrollmentStage.CleanEnrollment)
            {
                await CollectSegmentsAsync(
                    captureSession, SpeakerEnrollmentStage.CleanEnrollment, SpeakerEnrollmentCondition.Clean,
                    _options.CleanSegmentCount, requiredSamples, session.Clean, Math.Min(resumeIndex, session.Clean.Count),
                    session, pacer, ct).ConfigureAwait(false);
                resumeStage = wantWakeupPhrase && session.WakeupPhrase.Count < _options.WakeupPhraseSegmentCount
                    ? SpeakerEnrollmentStage.WakeupPhraseEnrollment
                    : wantDoubleTalk && session.DoubleTalk.Count < _options.DoubleTalkSegmentCount
                        ? SpeakerEnrollmentStage.DoubleTalkEnrollment
                        : SpeakerEnrollmentStage.CleanConfirmation;
                resumeIndex = resumeStage switch
                {
                    SpeakerEnrollmentStage.WakeupPhraseEnrollment => session.WakeupPhrase.Count,
                    SpeakerEnrollmentStage.DoubleTalkEnrollment => session.DoubleTalk.Count,
                    _ => 0,
                };
                Persist(session, resumeStage, resumeIndex);
            }

            if (wantWakeupPhrase && resumeStage == SpeakerEnrollmentStage.WakeupPhraseEnrollment)
            {
                await CollectSegmentsAsync(
                    captureSession, SpeakerEnrollmentStage.WakeupPhraseEnrollment, SpeakerEnrollmentCondition.WakeupPhrase,
                    _options.WakeupPhraseSegmentCount, wakeupSamples, session.WakeupPhrase, Math.Min(resumeIndex, session.WakeupPhrase.Count),
                    session, pacer, ct).ConfigureAwait(false);
                bool needDoubleTalk = wantDoubleTalk && session.DoubleTalk.Count < _options.DoubleTalkSegmentCount;
                resumeStage = needDoubleTalk ? SpeakerEnrollmentStage.DoubleTalkEnrollment : SpeakerEnrollmentStage.CleanConfirmation;
                resumeIndex = needDoubleTalk ? session.DoubleTalk.Count : 0;
                Persist(session, resumeStage, resumeIndex);
            }

            if (wantDoubleTalk && resumeStage == SpeakerEnrollmentStage.DoubleTalkEnrollment)
            {
                await CollectSegmentsAsync(
                    captureSession, SpeakerEnrollmentStage.DoubleTalkEnrollment, SpeakerEnrollmentCondition.DoubleTalk,
                    _options.DoubleTalkSegmentCount, requiredSamples, session.DoubleTalk, Math.Min(resumeIndex, session.DoubleTalk.Count),
                    session, pacer, ct).ConfigureAwait(false);
                Persist(session, SpeakerEnrollmentStage.CleanConfirmation, 0);
            }

            RaiseProgress(new SpeakerEnrollmentProgressEventArgs { Stage = SpeakerEnrollmentStage.BuildingProfile });
            SpeakerProfileBuilder.BankBuildResult cleanBank = await BuildRequiredBankWithTargetedSupplementAsync(
                captureSession, session, SpeakerEnrollmentCondition.Clean,
                _options.CleanSegmentCount, _options.MinCleanSegmentsRetained, requiredSamples,
                cleanAnchorCentroid: null, pacer, ct).ConfigureAwait(false);

            SpeakerProfileBuilder.BankBuildResult? wakeupBank = wantWakeupPhrase
                ? await BuildRequiredBankWithTargetedSupplementAsync(
                    captureSession, session, SpeakerEnrollmentCondition.WakeupPhrase,
                    _options.WakeupPhraseSegmentCount, SpeakerPrototypeBank.MinPrototypes, wakeupSamples,
                    cleanAnchorCentroid: null, pacer, ct).ConfigureAwait(false)
                : null;

            SpeakerProfileBuilder.BankBuildResult? doubleTalkBank = wantDoubleTalk
                ? await BuildRequiredBankWithTargetedSupplementAsync(
                    captureSession, session, SpeakerEnrollmentCondition.DoubleTalk,
                    _options.DoubleTalkSegmentCount, _options.MinDoubleTalkSegmentsRetained, requiredSamples,
                    cleanAnchorCentroid: cleanBank.Bank.Centroid, pacer, ct).ConfigureAwait(false)
                : null;

            double cleanConfirmation = await ConfirmBankWithCheckpointAsync(
                captureSession, session, SpeakerEnrollmentCondition.Clean, cleanBank.Bank,
                wantDoubleTalk && _options.EnableDoubleTalkConfirmation, confirmationSamples, pacer, ct).ConfigureAwait(false);

            double doubleTalkConfirmation = doubleTalkBank is null || !_options.EnableDoubleTalkConfirmation
                ? double.NaN
                : await ConfirmBankWithCheckpointAsync(
                    captureSession, session, SpeakerEnrollmentCondition.DoubleTalk, doubleTalkBank.Bank,
                    confirmDoubleTalkAfterClean: false, confirmationSamples, pacer, ct).ConfigureAwait(false);

            Persist(session, SpeakerEnrollmentStage.SavingProfile, 0);
            await captureSession.StopAudioAsync(ct).ConfigureAwait(false);

            RaiseProgress(new SpeakerEnrollmentProgressEventArgs { Stage = SpeakerEnrollmentStage.SavingProfile });
            SpeakerEnrollmentResult result;
            try
            {
                result = await _builder.SaveProfileAsync(
                    RegistryDirectory, user, cleanBank, doubleTalkBank, cleanConfirmation, doubleTalkConfirmation,
                    session.RetriedSegments, ct, wakeupBank).ConfigureAwait(false);
            }
            catch (SpeakerEnrollmentException ex) when (ex.Reason == SpeakerEnrollmentReasonCode.SpeakerCollisionWithExistingUser)
            {
                // Cross-user voiceprint collision cannot be resolved by re-saving the same recordings;
                // clear the checkpoint so a retry starts cleanly with fresh speech.
                _pending = null;
                _pendingUserId = null;
                throw;
            }
            catch
            {
                Persist(session, SpeakerEnrollmentStage.SavingProfile, 0);
                throw;
            }

            _pending = null;
            _pendingUserId = null;
            RaiseProgress(new SpeakerEnrollmentProgressEventArgs { Stage = SpeakerEnrollmentStage.Completed });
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
                _activeUserId = null;
                Interlocked.Exchange(ref _running, 0);
            }
        }
    }

    private async Task<SpeakerProfileBuilder.BankBuildResult> BuildRequiredBankWithTargetedSupplementAsync(
        SpeakerEnrollmentCaptureSession captureSession,
        SpeakerEnrollmentCheckpoint session,
        SpeakerEnrollmentCondition condition,
        int targetCount,
        int minRetained,
        int requiredSamples,
        float[]? cleanAnchorCentroid,
        ISpeakerEnrollmentPacer? pacer,
        CancellationToken ct)
    {
        SpeakerEnrollmentStage enrollStage = condition switch
        {
            SpeakerEnrollmentCondition.Clean => SpeakerEnrollmentStage.CleanEnrollment,
            SpeakerEnrollmentCondition.WakeupPhrase => SpeakerEnrollmentStage.WakeupPhraseEnrollment,
            _ => SpeakerEnrollmentStage.DoubleTalkEnrollment,
        };
        List<SpeakerProfileBuilder.SegmentEmbedding> segments = condition switch
        {
            SpeakerEnrollmentCondition.Clean => session.Clean,
            SpeakerEnrollmentCondition.WakeupPhrase => session.WakeupPhrase,
            _ => session.DoubleTalk,
        };

        for (int round = 0; round <= _options.MaxTargetedSupplementsPerStage; round++)
        {
            SpeakerProfileBuilder.BankBuildResult? built = _builder.TryBuildBank(segments, minRetained);
            bool bankUsable = built is not null && built.Bank.IsUsable && built.Retained.Count >= minRetained;
            bool crossBankOk = bankUsable && (cleanAnchorCentroid is null || _options.EnableDoubleTalkConfirmation
                || _speaker.CompareEmbeddings(cleanAnchorCentroid, built!.Bank.Centroid) >= _options.MinCrossBankSimilarity);
            if (bankUsable && crossBankOk)
                return built!;

            IReadOnlyCollection<SpeakerProfileBuilder.SegmentEmbedding> toDrop = SelectSegmentsToReplace(segments, built, cleanAnchorCentroid);
            if (toDrop.Count > 0)
            {
                int removed = session.RemoveSegments(condition, toDrop);
                _logger.LogInformation(
                    "Targeted outlier removal: condition={Condition}, removed={Removed}, kept={Kept}, round={Round}.",
                    condition, removed, segments.Count, round + 1);
            }

            if (round == _options.MaxTargetedSupplementsPerStage)
            {
                int resumeIdx = segments.Count;
                Persist(session, enrollStage, resumeIdx);
                string label = condition switch
                {
                    SpeakerEnrollmentCondition.Clean => "clean",
                    SpeakerEnrollmentCondition.WakeupPhrase => "wakeup-phrase",
                    _ => "double-talk",
                };
                string message = !bankUsable
                    ? (built is null
                        ? $"{label} 段无法构建 bank。"
                        : $"{label} 段保留 {built.Retained.Count} 段，少于要求的 {minRetained} 段（剔除离群 {built.Discarded.Count} 段）。")
                    : $"{label} 声纹与安静环境声纹一致性过低（可能混入回声或他人声音），已移除异常段，请继续补录。";
                throw Failure(
                    bankUsable ? SpeakerEnrollmentReasonCode.OutlierSegment : SpeakerEnrollmentReasonCode.NotEnoughSegments,
                    message, enrollStage, resumeIdx);
            }

            int supplementTarget = Math.Max(minRetained, Math.Min(targetCount, segments.Count + Math.Max(1, toDrop.Count)));
            Persist(session, enrollStage, segments.Count);
            await CollectSegmentsAsync(
                captureSession,
                enrollStage,
                condition,
                supplementTarget,
                requiredSamples,
                segments,
                segments.Count,
                session,
                pacer,
                ct).ConfigureAwait(false);
            RaiseProgress(new SpeakerEnrollmentProgressEventArgs { Stage = SpeakerEnrollmentStage.BuildingProfile });
        }

        throw Failure(SpeakerEnrollmentReasonCode.NotEnoughSegments, $"{condition} 段无法构建可用声纹。", enrollStage, segments.Count);
    }

    private IReadOnlyCollection<SpeakerProfileBuilder.SegmentEmbedding> SelectSegmentsToReplace(
        IReadOnlyList<SpeakerProfileBuilder.SegmentEmbedding> segments,
        SpeakerProfileBuilder.BankBuildResult? built,
        float[]? cleanAnchorCentroid)
    {
        if (built is not null && built.Discarded.Count > 0)
        {
            return built.Discarded.Count == segments.Count && segments.Count > 1
                ? [FindWeakestSegment(segments, cleanAnchorCentroid)]
                : built.Discarded;
        }
        return segments.Count > 0 ? [FindWeakestSegment(segments, cleanAnchorCentroid)] : [];
    }

    private SpeakerProfileBuilder.SegmentEmbedding FindWeakestSegment(
        IReadOnlyList<SpeakerProfileBuilder.SegmentEmbedding> segments,
        float[]? cleanAnchorCentroid)
    {
        SpeakerProfileBuilder.SegmentEmbedding weakest = segments[0];
        double worstScore = double.PositiveInfinity;
        for (int i = 0; i < segments.Count; i++)
        {
            double score = cleanAnchorCentroid is not null
                ? _speaker.CompareEmbeddings(cleanAnchorCentroid, segments[i].Embedding)
                : segments[i].Quality.WithinSegmentSimilarityMedian;
            if (!double.IsFinite(score) || score < worstScore)
            {
                worstScore = score;
                weakest = segments[i];
            }
        }
        return weakest;
    }

    private async Task<double> ConfirmBankWithCheckpointAsync(
        SpeakerEnrollmentCaptureSession captureSession,
        SpeakerEnrollmentCheckpoint session,
        SpeakerEnrollmentCondition condition,
        SpeakerPrototypeBank bank,
        bool confirmDoubleTalkAfterClean,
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
            score = await _builder.ConfirmBankAsync(captureSession, stage, condition, bank, confirmationSamples, pacer, ct).ConfigureAwait(false);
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
            Persist(session, confirmDoubleTalkAfterClean ? SpeakerEnrollmentStage.DoubleTalkConfirmation : SpeakerEnrollmentStage.SavingProfile, 0);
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
        List<SpeakerProfileBuilder.SegmentEmbedding> segments,
        int startIndex,
        SpeakerEnrollmentCheckpoint session,
        ISpeakerEnrollmentPacer? pacer,
        CancellationToken ct)
    {
        for (int index = startIndex; index < count; index++)
        {
            ct.ThrowIfCancellationRequested();
            Persist(session, stage, index);
            SpeakerEnrollmentCaptureSession.SegmentEvaluation evaluation = default;
            for (int attempt = 1; attempt <= _options.MaxAttemptsPerSegment; attempt++)
            {
                evaluation = await captureSession.RecordSegmentAsync(stage, condition, index, count, attempt, requiredSamples, pacer, ct).ConfigureAwait(false);
                if (evaluation.Accepted)
                    break;
                session.RetriedSegments++;
                Persist(session, stage, index);
                _logger.LogInformation(
                    "Enrollment segment retried: condition={Condition}, segment={Segment}/{Count}, attempt={Attempt}, reason={Reason}.",
                    condition, index + 1, count, attempt, evaluation.Reason);
            }

            if (!evaluation.Accepted)
            {
                throw Failure(
                    SpeakerEnrollmentReasonCode.TooManyRetries,
                    $"{condition} 第 {index + 1} 段连续 {_options.MaxAttemptsPerSegment} 次未通过质量门（最后原因 {evaluation.Reason}）。",
                    stage, index);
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

    private void Persist(SpeakerEnrollmentCheckpoint session, SpeakerEnrollmentStage stage, int index)
    {
        session.NextStage = stage;
        session.NextIndex = index;
        _pending = session.Clone();
        _pendingUserId = _activeUserId;
    }

    private static SpeakerEnrollmentException Failure(
        SpeakerEnrollmentReasonCode reason,
        string message,
        SpeakerEnrollmentStage stage = SpeakerEnrollmentStage.Failed,
        int segmentIndex = 0)
        => new(reason, message, stage, segmentIndex);
}
