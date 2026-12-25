using Microsoft.Extensions.Logging;
using System.Diagnostics;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.Speaker.Buffering;
using VoiceBox.Assistant.Modules.Speaker.Contracts;
using VoiceBox.Assistant.Modules.Speaker.Diagnostics;
using VoiceBox.Assistant.Modules.Speaker.Evidence;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;
using VoiceBox.Assistant.Modules.Speaker.Profiles;
using VoiceBox.Assistant.Modules.Speaker.State;
using VoiceBox.Core.Services.SpeakerService;

namespace VoiceBox.Assistant.Modules.Speaker.Controllers;

/// <summary>
/// Online owner-speaker verifier imperative shell. Owns lifecycle, identity-tap frame ingress,
/// online TTS competitor tracking, waiter coordination, and fixed-stage query orchestration
/// (single-pass evidence read -> static lossless <see cref="SpeakerDecisionPolicy"/> -> bounded schedule -> prior &amp; diagnostics).
/// </summary>
internal sealed class SpeakerVerifier : ISpeakerVerifier
{
    private const int MaxAlreadyKnownRereadAttempts = 3;

    private readonly SpeakerCaptureDescriptor _descriptor;
    private readonly SpeakerVerificationPolicy _policy;
    private readonly ILogger _logger;
    private readonly TimeProvider _timeProvider;
    private readonly SpeakerAudioTimelineBuffer _timeline;
    private readonly SpeakerEvidenceCache _cache;
    private readonly SpeakerInferenceScheduler _scheduler;
    private readonly SpeakerSpeechPrefetchGate _prefetch;
    private readonly SpeakerVerificationDiagnostics _diagnostics;
    private readonly RecentOwnerMatchState _recentOwnerMatch;
    private readonly SpeakerCompetitorBank _competitors;
    private readonly SpeakerCompetitorTracker _competitorTracker;
    private readonly SessionOwnerPrototypeBank _sessionOwner;
    private readonly SpeakerAsNormCohort? _asNormCohort;
    private readonly SpeakerEvidenceReader _reader;
    private readonly float[] _ownerConditioningEmbedding;
    private readonly string? _ownerConditioningModelId;
    private readonly string? _ownerConditioningModelDigest;
    private readonly int _ownerConditioningWindowMs;
    private long _nextCandidateId;
    private long _lastTrimStart = long.MinValue;
    private long _lastTrimEpoch;
    private volatile bool _playbackActive;
    private int _disposed;

    public SpeakerVerifier(
        ISpeakerService speaker,
        SpeakerVerificationPolicy policy,
        OwnerSpeakerProfileVariant variant,
        SpeakerCaptureDescriptor descriptor,
        ILogger logger,
        TimeProvider? timeProvider = null)
    {
        ArgumentNullException.ThrowIfNull(speaker);
        _policy = policy ?? throw new ArgumentNullException(nameof(policy));
        ArgumentNullException.ThrowIfNull(variant);
        _descriptor = descriptor ?? throw new ArgumentNullException(nameof(descriptor));
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
        _timeProvider = timeProvider ?? TimeProvider.System;
        _diagnostics = new SpeakerVerificationDiagnostics(logger);
        Dictionary<SpeakerPurposeBank, SpeakerPrototypeBank> banks = variant.Banks
            .Where(static pair => pair.Value.IsUsable)
            .ToDictionary(static pair => pair.Key, static pair => pair.Value);
        _timeline = new SpeakerAudioTimelineBuffer(checked((int)Math.Max(policy.RetentionSamples, policy.WindowSamples * 2L)), policy.SampleRate, _diagnostics);
        _cache = new SpeakerEvidenceCache();
        var quality = new SpeakerWindowQualityEvaluator(policy.MinFrameRms, policy.SampleRate);
        var windows = new SpeakerEvidenceWindowSelector(policy);
        _competitors = new SpeakerCompetitorBank(policy.Scoring.MaxCompetitorPrototypes);
        _competitorTracker = new SpeakerCompetitorTracker(policy.SampleRate, policy.WindowSamples, policy.Scoring.RenderActiveRms, policy.Scoring.MaxCompetitorPrototypes);
        float[]? priorMean = ResolveEligibleChannelMeanPrior(speaker, policy, variant, descriptor, logger, out float priorWeightFrames);
        _asNormCohort = TryInitializeAsNormShadow(speaker, policy, banks, logger, out Dictionary<SpeakerPurposeBank, SpeakerAsNormBankStats>? asNormBankStats);
        var executor = new SpeakerInferenceExecutor(speaker, _timeline, _cache, quality, policy, _competitors, logger, _diagnostics, priorMean, priorWeightFrames, _asNormCohort);
        HasEnrolledChannelMeanPrior = executor.HasEnrolledChannelMeanPrior;
        _scheduler = new SpeakerInferenceScheduler(executor, _cache, Math.Max(_timeline.Capacity, policy.Scoring.MaxEvaluationWindowSamples), policy.InferenceQueueCapacity, _diagnostics);
        _prefetch = new SpeakerSpeechPrefetchGate(_timeline, windows, quality, _scheduler, policy.PrefetchMaxWindows, hangoverSamples: policy.HopSamples * 2);
        _recentOwnerMatch = new RecentOwnerMatchState();
        float[]? cleanCentroid = banks.TryGetValue(SpeakerPurposeBank.CleanNearEnd, out SpeakerPrototypeBank? cleanBank)
            ? cleanBank.Centroid
            : banks.Values.FirstOrDefault()?.Centroid;
        // Prefer the isolated persisted conditioning embedding so future prototype tweaks never shift DTD input;
        // fall back to clean centroid only when reading a legacy v2 variant that predates isolated conditioning.
        _ownerConditioningEmbedding = CreateNormalizedConditioningEmbedding(variant.ConditioningEmbedding ?? cleanCentroid);
        _ownerConditioningModelId = speaker.ModelId;
        _ownerConditioningModelDigest = speaker.ModelDigest;
        _ownerConditioningWindowMs = speaker.SampleRate > 0 ? (int)Math.Round(speaker.StreamingWindowSamples * 1000.0 / speaker.SampleRate) : 0;
        _sessionOwner = new SessionOwnerPrototypeBank(policy.Scoring.EnableSessionOwnerAdaptation, cleanCentroid);
        _reader = new SpeakerEvidenceReader(
            policy,
            banks,
            _timeline,
            _cache,
            windows,
            _scheduler,
            _recentOwnerMatch,
            _competitors,
            _diagnostics,
            _sessionOwner,
            _asNormCohort,
            asNormBankStats);
    }

    public static SpeakerVerifier Create(
        ISpeakerService speaker,
        VoiceAssistantSpeakerOptions options,
        SpeakerPurposeSet effectivePurposes,
        SpeakerCaptureDescriptor descriptor,
        int audioSampleRate,
        int audioChannels,
        ILogger logger,
        TimeProvider? timeProvider = null)
    {
        ArgumentNullException.ThrowIfNull(speaker);
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(descriptor);
        ArgumentNullException.ThrowIfNull(logger);
        if (!effectivePurposes.Any)
            throw new InvalidOperationException("SpeakerVerifier must not be created without an effective online purpose; Confirmation.Enable-off compositions skip it.");

        SpeakerVerificationPolicy policy = SpeakerVerificationPolicy.Create(speaker, options, audioSampleRate, audioChannels, effectivePurposes);
        if (policy.SampleRate != descriptor.SampleRate || descriptor.Channels != 1)
            throw new InvalidOperationException($"Identity tap format {descriptor.SampleRate}Hz/{descriptor.Channels}ch does not match the speaker service {policy.SampleRate}Hz/1ch.");

        string profilePath = options.ResolveProfilePath();
        OwnerSpeakerProfile profile = SpeakerProfileStore.Load(speaker, profilePath);
        OwnerSpeakerProfileVariant variant = SpeakerProfileStore.RequireVariant(profile, descriptor, policy.RequiredBanks, profilePath);
        return new SpeakerVerifier(speaker, policy, variant, descriptor, logger, timeProvider);
    }

    public SpeakerCaptureDescriptor Descriptor => _descriptor;

    public Task EvidenceChanged => _cache.UpdateSignal;

    public SpeakerVerificationPolicy Policy => _policy;

    public SpeakerEvidenceCache Cache => _cache;

    public SpeakerVerificationDiagnostics Diagnostics => _diagnostics;

    public SpeakerCompetitorBank Competitors => _competitors;

    public bool HasEnrolledChannelMeanPrior { get; }

    public bool IsAsNormShadowActive => _asNormCohort is not null;

    internal SpeakerAsNormCohort? AsNormCohort => _asNormCohort;

    public ReadOnlyMemory<float> OwnerConditioningEmbedding => _ownerConditioningEmbedding;

    public string? OwnerConditioningModelId => _ownerConditioningModelId;

    public string? OwnerConditioningModelDigest => _ownerConditioningModelDigest;

    public int OwnerConditioningWindowMs => _ownerConditioningWindowMs;

    public void Start()
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        _timeline.Clear();
        _cache.Clear();
        _prefetch.Reset();
        _recentOwnerMatch.ResetForStart();
        _competitors.Reset();
        _competitorTracker.Reset();
        _sessionOwner.Reset();
        _playbackActive = false;
        _lastTrimEpoch = 0;
        _lastTrimStart = long.MinValue;
        _scheduler.Start();
    }

    public async Task StopAsync(CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        _recentOwnerMatch.ResetForStop();
        _playbackActive = false;
        await _scheduler.StopAsync().ConfigureAwait(false);
        _diagnostics.LogSummary();
        _cache.Clear();
        _prefetch.Reset();
        _competitors.Reset();
        _competitorTracker.Reset();
        _sessionOwner.Reset();
    }

    public void OnSpeakerCapture(in SpeakerCaptureFrame frame)
    {
        if (Volatile.Read(ref _disposed) != 0 || !_scheduler.IsStarted)
            return;

        if (!_timeline.Append(in frame, out long epoch, out long retainedStart, out bool timelineReset))
            return;

        if (!frame.RenderAudio.IsEmpty)
            _competitorTracker.ObserveRender(frame.SourceRange.StreamEpoch, frame.RenderAudio.Span, frame.RenderRms, _playbackActive, _scheduler);

        if (_playbackActive)
            _recentOwnerMatch.ObservePlaybackSamples(frame.SourceRange.StreamEpoch, frame.SourceRange.Length);

        if (timelineReset)
        {
            _recentOwnerMatch.InvalidateCurrentStream();
            _sessionOwner.Reset();
            _lastTrimEpoch = epoch;
            _lastTrimStart = retainedStart;
            _cache.Clear();
        }
        else
        {
            if (epoch != _lastTrimEpoch)
            {
                _recentOwnerMatch.ObserveStreamEpoch(epoch);
                _sessionOwner.Reset();
            }
            if (epoch != _lastTrimEpoch || _lastTrimStart == long.MinValue || retainedStart - _lastTrimStart >= _policy.HopSamples)
            {
                _lastTrimEpoch = epoch;
                _lastTrimStart = retainedStart;
                _cache.Trim(epoch, retainedStart);
            }
        }

        _prefetch.Observe(in frame);
        _cache.NotifyAudioProgress(epoch, frame.SourceRange.EndSampleExclusive);
    }

    public void ObserveNearEndQuality(in SpeakerNearEndFrameQuality quality)
    {
        if (Volatile.Read(ref _disposed) != 0 || !_scheduler.IsStarted)
            return;
        _timeline.RecordNearEndQuality(in quality);
        if (_playbackActive)
        {
            if (quality.IsNearEndSpeech || (!quality.IsEchoLike && quality.NearEndProbability >= _policy.Scoring.NearEndMaskMinProbability))
                _prefetch.NotifyNearEndSpeech(quality.StreamEpoch, quality.StartSample, quality.EndSampleExclusive);
            _competitorTracker.ObserveEchoQuality(in quality, _playbackActive, _scheduler);
        }
    }

    public void ObserveLinearAecAudio(long streamEpoch, long startSample, long endSampleExclusive, ReadOnlySpan<float> audio, bool isConverged)
    {
        if (Volatile.Read(ref _disposed) != 0 || !_scheduler.IsStarted || !_playbackActive)
            return;

        _timeline.RecordLinearAecAudio(streamEpoch, startSample, endSampleExclusive, audio, isConverged);
    }

    public SpeakerCandidateId NewCandidateId() => new(Interlocked.Increment(ref _nextCandidateId));

    public TimeSpan GetInferenceTimeout(SpeakerVerificationPurpose purpose) => _policy.Confirmation.InferenceTimeout;

    public void Cancel(SpeakerCandidateId candidateId)
    {
        _scheduler.Cancel(candidateId);
        _diagnostics.Forget(candidateId);
    }

    public void SetPlaybackActive(bool active)
    {
        _playbackActive = active;
        _prefetch.IsPlaybackActive = active;
        _prefetch.PrefetchPriority = active && _policy.IsEnabled(SpeakerVerificationPurpose.BargeInCommand)
            ? SpeakerInferencePriority.BargeInPrefetch
            : SpeakerInferencePriority.WakeupPrefetch;
    }

    public SpeakerVerificationResult Evaluate(in SpeakerEvidenceQuery query)
    {
        _diagnostics.RecordQuery();
        SpeakerVerificationResult result = EvaluateCore(in query, out SpeakerAsNormShadowSummary shadowAsNorm);
        _diagnostics.RecordResult(result.Status, result.Reason);
        _diagnostics.ObserveDecision(in query, in result, in shadowAsNorm);
        return result;
    }

    public async Task<SpeakerVerificationResult> WaitForDecisionAsync(SpeakerEvidenceQuery query, TimeSpan timeout, CancellationToken cancellationToken = default)
    {
        if (timeout < TimeSpan.Zero)
            throw new ArgumentOutOfRangeException(nameof(timeout));

        long startedAt = _timeProvider.GetTimestamp();
        while (true)
        {
            Task update = _cache.UpdateSignal;
            SpeakerVerificationResult result = Evaluate(in query);
            if (result.IsFinal)
                return result;

            TimeSpan remaining = timeout - _timeProvider.GetElapsedTime(startedAt);
            if (remaining <= TimeSpan.Zero)
                return ObserveInferenceTimeout(in query, in result);

            Task waitSignal = update;
            if (result.Reason is SpeakerVerificationReason.WaitingForEvidence or SpeakerVerificationReason.CollectingCandidate)
            {
                bool hasBounds = _timeline.TryGetBounds(out long preEpoch, out _, out long segmentOrigin, out long preRetainedEnd);
                long targetEnd = ComputeAudioWaitTarget(in query, in result, hasBounds, preEpoch, segmentOrigin, preRetainedEnd);
                bool waitingForMoreAudio = !hasBounds || (preEpoch == query.StreamEpoch && targetEnd > preRetainedEnd);
                if (waitingForMoreAudio)
                {
                    Task audioSignal = _cache.WaitForAudioTarget(query.StreamEpoch, targetEnd);
                    // Re-check timeline bounds after arming the waiter so audio arriving concurrently cannot be missed.
                    if (_timeline.TryGetBounds(out long postEpoch, out _, out _, out long postRetainedEnd)
                        && (postEpoch != query.StreamEpoch || postRetainedEnd >= targetEnd))
                    {
                        continue;
                    }
                    waitSignal = Task.WhenAny(update, audioSignal);
                }
            }

            try { await waitSignal.WaitAsync(remaining, _timeProvider, cancellationToken).ConfigureAwait(false); }
            catch (TimeoutException) { return ObserveInferenceTimeout(in query, in result); }
        }
    }

    private long ComputeAudioWaitTarget(
        in SpeakerEvidenceQuery query,
        in SpeakerVerificationResult result,
        bool hasBounds,
        long currentEpoch,
        long segmentOrigin,
        long retainedEnd)
    {
        long upperBound = result.RequiredEvidenceEndSampleExclusive > 0 && (!hasBounds || result.RequiredEvidenceEndSampleExclusive > retainedEnd)
            ? Math.Min(query.CandidateEndSampleExclusive, result.RequiredEvidenceEndSampleExclusive)
            : query.CandidateEndSampleExclusive;
        long alignedStart = query.CandidateStartSample;
        if (hasBounds && currentEpoch == query.StreamEpoch)
        {
            long offset = query.CandidateStartSample - segmentOrigin;
            alignedStart = offset <= 0
                ? segmentOrigin
                : checked(segmentOrigin + ((offset + _policy.HopSamples - 1) / _policy.HopSamples) * _policy.HopSamples);
        }

        long firstWindowEnd = checked(alignedStart + _policy.WindowSamples);
        long nextMilestone = !hasBounds || currentEpoch != query.StreamEpoch || retainedEnd < firstWindowEnd
            ? firstWindowEnd
            : checked(firstWindowEnd + ((retainedEnd - firstWindowEnd) / _policy.HopSamples + 1) * _policy.HopSamples);
        return Math.Min(upperBound, nextMilestone);
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;
        _recentOwnerMatch.ResetForStop();
        _scheduler.Dispose();
    }

    private SpeakerVerificationResult EvaluateCore(in SpeakerEvidenceQuery query, out SpeakerAsNormShadowSummary shadowAsNorm)
    {
        shadowAsNorm = SpeakerAsNormShadowSummary.Empty;
        SpeakerPurposePolicy confirmation = _policy.Confirmation;
        if (!_policy.IsEnabled(query.Purpose) || Volatile.Read(ref _disposed) != 0 || !_scheduler.IsStarted)
            return SpeakerVerificationResult.Unavailable(confirmation.Threshold, in query, SpeakerVerificationReason.NotReady, confirmation.RequiredMatches);

        SpeakerEvidenceReadSnapshot read = default;
        SpeakerEvaluationDecision decision = default;
        for (int attempt = 0; attempt < MaxAlreadyKnownRereadAttempts; attempt++)
        {
            read = _reader.Read(in query, recordCacheDiagnostics: attempt == 0);
            shadowAsNorm = read.ShadowAsNorm;
            SpeakerCandidateProgress progress = read.Progress;
            SpeakerEvidenceSummary summary = read.Summary;
            decision = SpeakerDecisionPolicy.Decide(in progress, in summary, read.PurposePolicy, read.CompletionMode, read.FailureReason);
            if (decision.Kind != SpeakerEvaluationDecisionKind.NeedsInference || decision.IsExistingCandidateJob)
                break;

            SpeakerInferenceMode jobMode = decision.RequestedMode == SpeakerInferenceMode.RawWindow ? read.RawWindowMode : decision.RequestedMode;
            var job = new SpeakerInferenceJob(
                query.StreamEpoch,
                decision.PendingWindow.StartSample,
                decision.PendingWindow.EndSampleExclusive,
                CandidatePriority(query.Purpose),
                query.CandidateId,
                IsPrefetch: false,
                Mode: jobMode);
            SpeakerScheduleReceipt receipt = _scheduler.TrySchedule(in job);
            if (receipt.Result == SpeakerScheduleResult.AlreadyKnown && !receipt.HasPendingWindow && attempt + 1 < MaxAlreadyKnownRereadAttempts)
                continue;

            decision = SpeakerDecisionPolicy.ResolveScheduleReceipt(in progress, in summary, read.PurposePolicy, read.CompletionMode, in receipt);
            break;
        }

        SpeakerVerificationResult result = SpeakerDecisionPolicy.BuildResult(in query, in read, in decision, out long priorEvidenceEnd);
        if (result.Status == SpeakerVerificationStatus.Match)
        {
            _recentOwnerMatch.TryRecordMatch(read.PriorRunGeneration, query.StreamEpoch, priorEvidenceEnd);
            if (result.HighConfidenceMatch && !read.Summary.HasEchoDominatedEvidence && read.BestCleanOwnerEmbedding is { Length: > 0 } cleanOwnerEmbedding)
                _sessionOwner.ObserveHighConfidenceOwner(query.StreamEpoch, cleanOwnerEmbedding);
            if (_logger.IsEnabled(LogLevel.Trace))
            {
                _logger.LogTrace(
                    "本人说话人验证通过: purpose={Purpose}, candidate={CandidateId}, reason={Reason}, score={Score:F4} "
                    + "(centroid={Centroid:F4}, best={Best:F4}, top2={Top2:F4}, llr={Llr:F2}, tts={Tts:F3}, ortho={Ortho:F3}), "
                    + "observed={Observed}, matched={Matched}/{Required}, ambiguous={Ambiguous}, rejected={Rejected}, invalid={Invalid}, missing={Missing}, "
                    + "epoch={Epoch}, evidence=[{Start},{End}).",
                    query.Purpose,
                    query.CandidateId,
                    result.Reason,
                    result.Score,
                    result.CentroidScore,
                    result.BestPrototypeScore,
                    result.Top2MeanScore,
                    result.LogLikelihoodRatio,
                    result.CompetitorScore,
                    result.OrthogonalOwnerScore,
                    result.ObservedWindows,
                    result.MatchedWindows,
                    result.RequiredMatches,
                    result.AmbiguousWindows,
                    result.RejectedWindows,
                    result.InvalidWindows,
                    result.MissingWindows,
                    query.StreamEpoch,
                    result.EvidenceStartSample,
                    result.EvidenceEndSampleExclusive);
            }
        }
        else if (result.Status == SpeakerVerificationStatus.Mismatch && result.Reason != SpeakerVerificationReason.EchoDominatedMismatch)
        {
            _recentOwnerMatch.ClearMatch(read.PriorRunGeneration, query.StreamEpoch, query.CandidateEndSampleExclusive);
            _sessionOwner.ResetIfEpoch(query.StreamEpoch);
        }

        return result;
    }

    private SpeakerVerificationResult ObserveInferenceTimeout(in SpeakerEvidenceQuery query, in SpeakerVerificationResult pending)
    {
        SpeakerVerificationResult result = pending.WithInferenceTimeout();
        _diagnostics.RecordResult(result.Status, result.Reason);
        _diagnostics.ObserveDecision(in query, in result);
        return result;
    }

    private static SpeakerAsNormCohort? TryInitializeAsNormShadow(
        ISpeakerService speaker,
        SpeakerVerificationPolicy policy,
        IReadOnlyDictionary<SpeakerPurposeBank, SpeakerPrototypeBank> banks,
        ILogger logger,
        out Dictionary<SpeakerPurposeBank, SpeakerAsNormBankStats>? bankStats)
    {
        bankStats = null;
        if (!policy.Scoring.EnableAsNormShadow)
            return null;

        string? cohortPath = !string.IsNullOrWhiteSpace(policy.Scoring.AsNormCohortPath)
            ? policy.Scoring.AsNormCohortPath
            : speaker.CohortPath;
        if (string.IsNullOrWhiteSpace(cohortPath))
        {
            logger.LogDebug("AS-Norm shadow disabled: no cohort file configured or bundled with speaker service.");
            return null;
        }

        if (!SpeakerAsNormCohort.TryLoad(cohortPath, speaker.EmbeddingSize, speaker.ModelDigest, out SpeakerAsNormCohort? cohort, out string? error)
            || cohort is null)
        {
            logger.LogWarning("AS-Norm shadow disabled due to cohort load failure ({Path}): {Error}", cohortPath, error ?? "unknown error");
            return null;
        }

        var precomputed = new Dictionary<SpeakerPurposeBank, SpeakerAsNormBankStats>(banks.Count);
        foreach ((SpeakerPurposeBank kind, SpeakerPrototypeBank bank) in banks)
        {
            if (cohort.TryComputeBankStats(bank, policy.Scoring.AsNormTopK, policy.Scoring.AsNormMinStd, out SpeakerAsNormBankStats? stats)
                && stats is not null)
            {
                precomputed[kind] = stats;
            }
            else
            {
                logger.LogWarning("AS-Norm shadow disabled: failed to precompute cohort statistics for bank {Bank} (minStd={MinStd}).", kind, policy.Scoring.AsNormMinStd);
                return null;
            }
        }

        bankStats = precomputed;
        logger.LogDebug(
            "AS-Norm shadow enabled for SingleTalk: cohort={CohortId}, speakers={Count}, dim={Dim}, topK={TopK}, earlyZ={EarlyZ:F2}, lateZ={LateZ:F2}.",
            cohort.CohortId,
            cohort.Count,
            cohort.EmbeddingSize,
            policy.Scoring.AsNormTopK > 0 ? policy.Scoring.AsNormTopK : cohort.DefaultTopK,
            policy.Scoring.AsNormShadowEarlyThreshold,
            policy.Scoring.AsNormShadowLateThreshold);
        return cohort;
    }

    private static float[]? ResolveEligibleChannelMeanPrior(
        ISpeakerService speaker,
        SpeakerVerificationPolicy policy,
        OwnerSpeakerProfileVariant variant,
        SpeakerCaptureDescriptor descriptor,
        ILogger logger,
        out float weightFrames)
    {
        weightFrames = 0f;
        if (!policy.Scoring.EnableChannelMeanPrior || policy.Scoring.ChannelMeanPriorWeightFrames <= 0f)
        {
            logger.LogDebug("Channel-mean pre-warming disabled by configuration.");
            return null;
        }
        if (speaker is not ISpeakerFeatureService featureService)
            return null;
        if (variant.ChannelMeanFbank is not { Length: > 0 } prior)
        {
            logger.LogDebug("Channel-mean pre-warming inactive: variant has no persisted channelMeanFbank.");
            return null;
        }
        if (prior.Length != featureService.FeatureDim)
        {
            logger.LogDebug("Channel-mean pre-warming disabled: prior dim {PriorDim} != feature dim {FeatureDim}.", prior.Length, featureService.FeatureDim);
            return null;
        }
        if (!IsKnownDevice(variant.CaptureDeviceId) || !IsKnownDevice(descriptor.CaptureDeviceId))
        {
            logger.LogDebug(
                "Channel-mean pre-warming disabled: capture device unknown (enrolled={EnrolledDevice}, active={ActiveDevice}).",
                variant.CaptureDeviceId ?? SpeakerCaptureDescriptor.Unknown,
                descriptor.CaptureDeviceId);
            return null;
        }
        if (!string.Equals(variant.CaptureDeviceId, descriptor.CaptureDeviceId, StringComparison.Ordinal))
        {
            logger.LogDebug(
                "Channel-mean pre-warming disabled: capture device mismatch (enrolled={EnrolledDevice}, active={ActiveDevice}); falling back to dynamic channel mean.",
                variant.CaptureDeviceId,
                descriptor.CaptureDeviceId);
            return null;
        }
        for (int i = 0; i < prior.Length; i++)
        {
            if (!float.IsFinite(prior[i]))
            {
                logger.LogDebug("Channel-mean pre-warming disabled: non-finite prior entry.");
                return null;
            }
        }

        weightFrames = policy.Scoring.ChannelMeanPriorWeightFrames;
        logger.LogDebug(
            "Channel-mean pre-warming enabled for device '{Device}' (dim={Dim}, weightFrames={WeightFrames}, enrolledFrames={EnrolledFrames}).",
            descriptor.CaptureDeviceId,
            prior.Length,
            weightFrames,
            variant.ChannelMeanFrameCount);
        return prior;
    }

    private static bool IsKnownDevice(string? deviceId)
        => !string.IsNullOrWhiteSpace(deviceId) && !string.Equals(deviceId, SpeakerCaptureDescriptor.Unknown, StringComparison.OrdinalIgnoreCase);

    private static float[] CreateNormalizedConditioningEmbedding(float[]? source)
    {
        if (source is not { Length: > 0 })
            return [];

        var copy = new float[source.Length];
        source.CopyTo(copy, 0);
        return SpeakerEmbeddingMath.TryNormalizeInPlace(copy) ? copy : [];
    }

    private static SpeakerInferencePriority CandidatePriority(SpeakerVerificationPurpose purpose)
        => purpose switch
        {
            SpeakerVerificationPurpose.BargeInCommand => SpeakerInferencePriority.BargeInCommandCandidate,
            SpeakerVerificationPurpose.Wakeup => SpeakerInferencePriority.WakeupCandidate,
            _ => SpeakerInferencePriority.SingleTalk,
        };
}
