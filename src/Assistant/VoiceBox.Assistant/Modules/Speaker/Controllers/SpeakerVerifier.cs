using System.Buffers;
using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.Speaker.Contracts;
using VoiceBox.Assistant.Modules.Speaker.Diagnostics;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;
using VoiceBox.Assistant.Modules.Speaker.Profiles;
using VoiceBox.Assistant.Modules.Speaker.State;
using VoiceBox.Assistant.Modules.Speaker.Streaming;
using VoiceBox.Core.Services.SpeakerService;

namespace VoiceBox.Assistant.Modules.Speaker.Controllers;

/// <summary>
/// Native true causal streaming owner-speaker verifier imperative shell (pure AS-Norm, fail-closed
/// on missing or mismatched cohort). Wires <see cref="StreamingSpeakerLane"/>,
/// <see cref="StreamingIntervalPooler"/>, <see cref="SpeakerScoringBackend"/>, and
/// <see cref="ProgressiveDecisionPolicy"/> without legacy sliding windows or PCM compaction.
/// </summary>
internal sealed class SpeakerVerifier : ISpeakerVerifier
{
    private const float MaxSessionAdaptationBoostZ = 0.30f;
    private const float MinLlrMarginScaleZ = 0.25f;
    private const int FocusLeadingPadMs = 100;

    private readonly IStreamSpeakerService _encoder;
    private readonly SpeakerCaptureDescriptor _descriptor;
    private readonly SpeakerVerificationPolicy _policy;
    private readonly ILogger _logger;
    private readonly TimeProvider _timeProvider;
    private readonly IReadOnlyDictionary<SpeakerPurposeBank, SpeakerPrototypeBank> _banks;
    private readonly IReadOnlyDictionary<SpeakerPurposeBank, SpeakerAsNormBankStats> _bankStats;
    private readonly SpeakerAsNormCohort _asNormCohort;
    private readonly SpeakerVerificationDiagnostics _diagnostics;
    private readonly RecentOwnerMatchState _recentOwnerMatch;
    private readonly SpeakerCompetitorBank _competitors;
    private readonly SpeakerCompetitorTracker _competitorTracker;
    private readonly SessionOwnerPrototypeBank _sessionOwner;
    private readonly StreamingSpeakerLane _lane;
    private readonly float[] _ownerConditioningEmbedding;
    private readonly string? _ownerConditioningModelId;
    private readonly string? _ownerConditioningModelDigest;
    private readonly int _ownerConditioningWindowMs;
    private long _nextCandidateId;
    private long _lastEpoch;
    private volatile bool _playbackActive;
    private int _disposed;

    public SpeakerVerifier(
        IStreamSpeakerService encoder,
        SpeakerVerificationPolicy policy,
        OwnerSpeakerProfileVariant variant,
        SpeakerCaptureDescriptor descriptor,
        ILogger logger,
        TimeProvider? timeProvider = null)
    {
        _encoder = encoder ?? throw new ArgumentNullException(nameof(encoder));
        _policy = policy ?? throw new ArgumentNullException(nameof(policy));
        ArgumentNullException.ThrowIfNull(variant);
        _descriptor = descriptor ?? throw new ArgumentNullException(nameof(descriptor));
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
        _timeProvider = timeProvider ?? TimeProvider.System;
        _diagnostics = new SpeakerVerificationDiagnostics(logger);

        Dictionary<SpeakerPurposeBank, SpeakerPrototypeBank> banks = variant.Banks
            .Where(static pair => pair.Value.IsUsable)
            .ToDictionary(static pair => pair.Key, static pair => pair.Value);
        if (banks.Count == 0)
            throw new InvalidOperationException("Speaker profile variant has no usable prototype banks.");
        _banks = banks;

        _asNormCohort = SpeakerAsNormCohort.LoadRequired(encoder, policy.Scoring.AsNormCohortPath);
        _bankStats = _asNormCohort.ComputeRequiredBankStats(banks, policy.Scoring.AsNormTopK, policy.Scoring.AsNormMinStd);

        logger.LogDebug(
            "Streaming AS-Norm speaker verifier initialized: cohort={CohortId}, speakers={Count}, dim={Dim}, topK={TopK}, " +
            "priorMean={PriorMean:F4}, priorStd={PriorStd:F4}, thresholdZ={Threshold:F2}, highConfidenceZ={HighZ:F2}.",
            _asNormCohort.CohortId,
            _asNormCohort.Count,
            _asNormCohort.EmbeddingSize,
            policy.Scoring.AsNormTopK > 0 ? policy.Scoring.AsNormTopK : _asNormCohort.DefaultTopK,
            _asNormCohort.PriorMean,
            _asNormCohort.PriorStd,
            policy.Confirmation.Threshold,
            policy.Confirmation.HighConfidenceThreshold);

        _competitors = new SpeakerCompetitorBank(policy.Scoring.MaxCompetitorPrototypes);
        _competitorTracker = new SpeakerCompetitorTracker(
            policy.SampleRate,
            policy.SampleRate / 2,
            policy.Scoring.RenderActiveRms,
            policy.Scoring.MaxCompetitorPrototypes);
        float[]? devicePrior = ResolveEligibleDeviceResidualPrior(encoder, policy, variant, descriptor, logger);
        HasEnrolledDeviceResidualPrior = devicePrior is not null;
        _lane = new StreamingSpeakerLane(encoder, policy, _competitors, _diagnostics, logger, devicePrior);
        _recentOwnerMatch = new RecentOwnerMatchState();

        float[]? cleanCentroid = banks.TryGetValue(SpeakerPurposeBank.CleanNearEnd, out SpeakerPrototypeBank? cleanBank)
            ? cleanBank.Centroid
            : banks.Values.FirstOrDefault()?.Centroid;
        _ownerConditioningEmbedding = CreateNormalizedConditioningEmbedding(variant.ConditioningEmbedding ?? cleanCentroid);
        _ownerConditioningModelId = encoder.ModelId;
        _ownerConditioningModelDigest = encoder.ModelDigest;
        _ownerConditioningWindowMs = 0;

        _sessionOwner = new SessionOwnerPrototypeBank(
            policy.Scoring.EnableSessionOwnerAdaptation,
            cleanCentroid,
            _asNormCohort,
            policy.Scoring.AsNormTopK,
            policy.Scoring.AsNormMinStd);
    }

    public static SpeakerVerifier Create(
        IStreamSpeakerService encoder,
        VoiceAssistantSpeakerOptions options,
        SpeakerPurposeSet effectivePurposes,
        SpeakerCaptureDescriptor descriptor,
        int audioSampleRate,
        int audioChannels,
        ILogger logger,
        TimeProvider? timeProvider = null,
        int wakeupPreRollMs = 0)
    {
        ArgumentNullException.ThrowIfNull(encoder);
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(descriptor);
        ArgumentNullException.ThrowIfNull(logger);
        if (!effectivePurposes.Any)
        {
            throw new InvalidOperationException(
                "SpeakerVerifier must not be created without an effective online purpose; Confirmation.Enable-off compositions skip it.");
        }

        SpeakerVerificationPolicy policy = SpeakerVerificationPolicy.Create(
            encoder,
            options,
            audioSampleRate,
            audioChannels,
            effectivePurposes,
            wakeupPreRollMs);
        if (policy.SampleRate != descriptor.SampleRate || descriptor.Channels != 1)
        {
            throw new InvalidOperationException(
                $"Identity tap format {descriptor.SampleRate}Hz/{descriptor.Channels}ch does not match the speaker encoder {policy.SampleRate}Hz/1ch.");
        }

        string profilePath = options.ResolveProfilePath();
        OwnerSpeakerProfile profile = SpeakerProfileStore.Load(encoder, profilePath);
        OwnerSpeakerProfileVariant variant = SpeakerProfileStore.RequireVariant(profile, descriptor, policy.RequiredBanks, profilePath);
        return new SpeakerVerifier(encoder, policy, variant, descriptor, logger, timeProvider);
    }

    public SpeakerCaptureDescriptor Descriptor => _descriptor;
    public Task EvidenceChanged => _lane.EvidenceChanged;
    public SpeakerVerificationPolicy Policy => _policy;
    public SpeakerVerificationDiagnostics Diagnostics => _diagnostics;
    public SpeakerCompetitorBank Competitors => _competitors;
    public bool HasEnrolledDeviceResidualPrior { get; }
    internal bool HasPendingBackgroundWork => _lane.HasPendingBackgroundWork;
    internal SpeakerAsNormCohort AsNormCohort => _asNormCohort;
    public ReadOnlyMemory<float> OwnerConditioningEmbedding => _ownerConditioningEmbedding;
    public string? OwnerConditioningModelId => _ownerConditioningModelId;
    public string? OwnerConditioningModelDigest => _ownerConditioningModelDigest;
    public int OwnerConditioningWindowMs => _ownerConditioningWindowMs;

    public void Start()
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        _recentOwnerMatch.ResetForStart();
        _competitors.Reset();
        _competitorTracker.Reset();
        _sessionOwner.Reset();
        _playbackActive = false;
        _lastEpoch = 0;
        _lane.PlaybackActive = false;
        _lane.Start();
    }

    public async Task StopAsync(CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        _recentOwnerMatch.ResetForStop();
        _playbackActive = false;
        _lane.PlaybackActive = false;
        await _lane.StopAsync().ConfigureAwait(false);
        _diagnostics.LogSummary();
        _competitors.Reset();
        _competitorTracker.Reset();
        _sessionOwner.Reset();
    }

    public void OnSpeakerCapture(in SpeakerCaptureFrame frame)
    {
        if (Volatile.Read(ref _disposed) != 0 || !_lane.IsStarted)
            return;

        if (!_lane.AppendPrimaryFrame(in frame, out long epoch, out _, out bool timelineReset))
        {
            if (timelineReset)
            {
                _recentOwnerMatch.InvalidateCurrentStream();
                _sessionOwner.Reset();
            }
            return;
        }

        if (!frame.RenderAudio.IsEmpty)
            _competitorTracker.ObserveRender(frame.SourceRange.StreamEpoch, frame.RenderAudio.Span, frame.RenderRms, _playbackActive, _lane);

        if (_playbackActive)
            _recentOwnerMatch.ObservePlaybackSamples(frame.SourceRange.StreamEpoch, frame.SourceRange.Length);

        if (timelineReset)
        {
            _recentOwnerMatch.InvalidateCurrentStream();
            _sessionOwner.Reset();
            _lastEpoch = epoch;
        }
        else if (epoch != _lastEpoch)
        {
            _recentOwnerMatch.ObserveStreamEpoch(epoch);
            _sessionOwner.Reset();
            _lastEpoch = epoch;
        }
    }

    public void ObserveNearEndQuality(in SpeakerNearEndFrameQuality quality)
    {
        if (Volatile.Read(ref _disposed) != 0 || !_lane.IsStarted)
            return;
        _lane.RecordNearEndQuality(in quality);
        if (_playbackActive)
            _competitorTracker.ObserveEchoQuality(in quality, _playbackActive, _lane);
    }

    public void ObserveLinearAecAudio(long streamEpoch, long startSample, long endSampleExclusive, ReadOnlySpan<float> audio, bool isConverged)
    {
        if (Volatile.Read(ref _disposed) != 0 || !_lane.IsStarted || !_playbackActive)
            return;
        _lane.RecordLinearAecAudio(streamEpoch, startSample, endSampleExclusive, audio, isConverged);
    }

    public SpeakerCandidateId NewCandidateId() => new(Interlocked.Increment(ref _nextCandidateId));

    public TimeSpan GetInferenceTimeout(SpeakerVerificationPurpose purpose) => _policy.Confirmation.InferenceTimeout;

    public void Cancel(SpeakerCandidateId candidateId) => _diagnostics.Forget(candidateId);

    public void SetPlaybackActive(bool active)
    {
        _playbackActive = active;
        _lane.PlaybackActive = active;
    }

    public SpeakerVerificationResult Evaluate(in SpeakerEvidenceQuery query)
    {
        _diagnostics.RecordQuery();
        SpeakerVerificationResult result = EvaluateCore(in query);
        _diagnostics.RecordResult(result.Status, result.Reason);
        _diagnostics.ObserveDecision(in query, in result);
        return result;
    }

    public async Task<SpeakerVerificationResult> WaitForDecisionAsync(
        SpeakerEvidenceQuery query,
        TimeSpan timeout,
        CancellationToken cancellationToken = default)
    {
        if (timeout < TimeSpan.Zero)
            throw new ArgumentOutOfRangeException(nameof(timeout));

        long startedAt = _timeProvider.GetTimestamp();
        while (true)
        {
            Task update = _lane.EvidenceChanged;
            SpeakerVerificationResult result = Evaluate(in query);
            if (result.IsFinal)
                return result;

            TimeSpan remaining = timeout - _timeProvider.GetElapsedTime(startedAt);
            if (remaining <= TimeSpan.Zero)
                return ObserveInferenceTimeout(in query, in result);

            CancellationTokenSource? audioWaitCts = null;
            try
            {
                Task waitSignal = update;
                if (result.Reason is SpeakerVerificationReason.WaitingForEvidence or SpeakerVerificationReason.CollectingCandidate)
                {
                    StreamingLaneBounds bounds = _lane.GetBounds();
                    long targetEnd = ComputeAudioWaitTarget(in query, in bounds);
                    bool waitingForMoreAudio = !bounds.HasStream || (bounds.StreamEpoch == query.StreamEpoch && targetEnd > bounds.RawPcmEnd);
                    if (waitingForMoreAudio)
                    {
                        audioWaitCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
                        Task audioSignal = _lane.WaitForAudioTarget(query.StreamEpoch, targetEnd, audioWaitCts.Token);
                        StreamingLaneBounds post = _lane.GetBounds();
                        if (post.HasStream && (post.StreamEpoch != query.StreamEpoch || post.RawPcmEnd >= targetEnd))
                            continue;
                        waitSignal = Task.WhenAny(update, audioSignal);
                    }
                }

                await waitSignal.WaitAsync(remaining, _timeProvider, cancellationToken).ConfigureAwait(false);
            }
            catch (TimeoutException)
            {
                return ObserveInferenceTimeout(in query, in result);
            }
            finally
            {
                if (audioWaitCts is not null)
                {
                    audioWaitCts.Cancel();
                    audioWaitCts.Dispose();
                }
            }
        }
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;
        _recentOwnerMatch.ResetForStop();
        _lane.Dispose();
    }

    private SpeakerVerificationResult EvaluateCore(in SpeakerEvidenceQuery query)
    {
        SpeakerPurposePolicy confirmation = _policy.GetConfirmation(query.Purpose);
        if (!_policy.IsEnabled(query.Purpose) || Volatile.Read(ref _disposed) != 0 || !_lane.IsStarted)
            return SpeakerVerificationResult.Unavailable(confirmation.Threshold, in query, SpeakerVerificationReason.NotReady, requiredMatches: 1);

        SpeakerPurposeBank primaryBankKind = SpeakerVerificationPolicy.GetBank(query.Purpose);
        if (!_banks.TryGetValue(primaryBankKind, out SpeakerPrototypeBank? primaryBank)
            || !primaryBank.IsUsable
            || !_bankStats.TryGetValue(primaryBankKind, out SpeakerAsNormBankStats? primaryBankStats)
            || !primaryBankStats.IsValid)
        {
            return SpeakerVerificationResult.Unavailable(confirmation.Threshold, in query, SpeakerVerificationReason.MissingPurposeBank, requiredMatches: 1);
        }

        if (query.CandidateEndSampleExclusive <= query.CandidateStartSample)
            return SpeakerVerificationResult.Unavailable(confirmation.Threshold, in query, SpeakerVerificationReason.CandidateRangeInvalid, requiredMatches: 1);
        if (query.HasFocusInterval
            && (query.FocusStartSample < query.CandidateStartSample || query.FocusEndSampleExclusive > query.CandidateEndSampleExclusive))
        {
            return SpeakerVerificationResult.Unavailable(confirmation.Threshold, in query, SpeakerVerificationReason.CandidateRangeInvalid, requiredMatches: 1);
        }

        StreamingLaneBounds bounds = _lane.GetBounds();
        if (!bounds.HasStream)
            return SpeakerVerificationResult.Unavailable(confirmation.Threshold, in query, SpeakerVerificationReason.NotReady, requiredMatches: 1);

        RecentOwnerMatchSnapshot prior = _recentOwnerMatch.CaptureSnapshot(bounds.StreamEpoch);
        if (query.StreamEpoch != bounds.StreamEpoch)
            return SpeakerVerificationResult.Unavailable(confirmation.Threshold, in query, SpeakerVerificationReason.StreamEpochMismatch, requiredMatches: 1);
        if (query.CandidateStartSample < bounds.RetainedStart)
            return SpeakerVerificationResult.Unavailable(confirmation.Threshold, in query, SpeakerVerificationReason.AudioExpired, requiredMatches: 1);
        if (query.CandidateStartSample < bounds.SegmentStart)
            return SpeakerVerificationResult.Unavailable(confirmation.Threshold, in query, SpeakerVerificationReason.TimelineGap, requiredMatches: 1);

        long targetEnd = Math.Min(query.CandidateEndSampleExclusive, bounds.RawPcmEnd);
        bool workerPending = query.InputComplete
            ? bounds.EncodedWatermark < targetEnd
            : (targetEnd - bounds.EncodedWatermark) >= _policy.StepSamples;
        if (workerPending)
            _lane.RequestFlush(query.StreamEpoch, targetEnd);
        bool audioPending = query.InputComplete && bounds.RawPcmEnd < query.CandidateEndSampleExclusive;
        bool ringCaughtUp = !workerPending;
        bool effectiveInputComplete = query.InputComplete && !audioPending;

        long poolStart = ResolvePoolStart(in query, targetEnd);
        long poolEnd = Math.Min(targetEnd, bounds.EncodedWatermark);
        bool useNearEndMask = query.Purpose == SpeakerVerificationPurpose.BargeInCommand;
        bool preferLinearAec = useNearEndMask && bounds.HasLinearStream;
        int minPooledSteps = Math.Max(1, _policy.Scoring.MinPooledSpeechSamples / _policy.StepSamples);
        int halfSplitMinSteps = Math.Max(2, confirmation.HalfSplitMinSpeechSamples / _policy.StepSamples);
        int embDim = _encoder.EmbeddingSize;

        float[] fullEmb = ArrayPool<float>.Shared.Rent(embDim);
        float[] half1Emb = ArrayPool<float>.Shared.Rent(embDim);
        float[] half2Emb = ArrayPool<float>.Shared.Rent(embDim);
        try
        {
            StreamingPoolResult pool = poolEnd > poolStart
                ? _lane.PoolInterval(
                    query.StreamEpoch,
                    poolStart,
                    poolEnd,
                    useNearEndMask,
                    preferLinearAec,
                    minPooledSteps,
                    halfSplitMinSteps,
                    fullEmb.AsSpan(0, embDim),
                    half1Emb.AsSpan(0, embDim),
                    half2Emb.AsSpan(0, embDim))
                : default;

            int effectiveSpeechSamples = pool.EffectiveSteps * _policy.StepSamples;
            int totalActiveSpeechSamples = pool.TotalActiveSteps * _policy.StepSamples;
            float speechSeconds = effectiveSpeechSamples / (float)_policy.SampleRate;
            bool hasRecentPrior = prior.AppliesTo(in query, confirmation);
            SpeakerCompetitorSnapshot competitors = _competitors.Snapshot;
            bool isDoubleTalkContext = useNearEndMask || pool.RenderActiveRatio >= 0.25f;
            float effectiveMatchThreshold = ComputeEffectiveMatchThreshold(
                confirmation.Threshold,
                speechSeconds,
                hasRecentPrior,
                isDoubleTalkContext,
                competitors.IsUsable,
                _policy.Scoring);

            ResolveSecondaryBank(query.Purpose, out SpeakerPurposeBank? secKind, out SpeakerPrototypeBank? secBank, out SpeakerAsNormBankStats? secStats);

            bool hasFullScore = false;
            SpeakerWindowScore fullScore = default;
            if (pool.HasEmbedding
                && _asNormCohort.TryComputeStats(
                    fullEmb.AsSpan(0, embDim),
                    _policy.Scoring.AsNormTopK,
                    _policy.Scoring.AsNormMinStd,
                    out SpeakerAsNormStats fullTestStats))
            {
                fullScore = ScoreEmbeddingAcrossBanks(
                    query.StreamEpoch,
                    fullEmb.AsSpan(0, embDim),
                    in fullTestStats,
                    primaryBankKind,
                    primaryBank,
                    primaryBankStats,
                    secKind,
                    secBank,
                    secStats,
                    confirmation.Threshold,
                    effectiveMatchThreshold,
                    confirmation.IndeterminateScoreMargin,
                    competitors,
                    speechSeconds,
                    pool.MeanNearEndProbability,
                    isDoubleTalkContext);
                hasFullScore = fullScore.IsFinite;
            }

            bool hasHalfSplit = false;
            SpeakerWindowScore half1Score = default;
            SpeakerWindowScore half2Score = default;
            if (hasFullScore && pool.HasHalfSplit)
            {
                float halfSec = speechSeconds * 0.5f;
                SpeakerAsNormStats h1Stats = default;
                SpeakerAsNormStats h2Stats = default;
                bool okH1 = _asNormCohort.TryComputeStats(
                    half1Emb.AsSpan(0, embDim),
                    _policy.Scoring.AsNormTopK,
                    _policy.Scoring.AsNormMinStd,
                    out h1Stats);
                bool okH2 = okH1 && _asNormCohort.TryComputeStats(
                    half2Emb.AsSpan(0, embDim),
                    _policy.Scoring.AsNormTopK,
                    _policy.Scoring.AsNormMinStd,
                    out h2Stats);
                if (okH2)
                {
                    half1Score = ScoreEmbeddingAcrossBanks(
                        query.StreamEpoch,
                        half1Emb.AsSpan(0, embDim),
                        in h1Stats,
                        primaryBankKind,
                        primaryBank,
                        primaryBankStats,
                        secKind,
                        secBank,
                        secStats,
                        confirmation.Threshold,
                        effectiveMatchThreshold,
                        confirmation.IndeterminateScoreMargin,
                        competitors,
                        halfSec,
                        pool.MeanNearEndProbability,
                        isDoubleTalkContext);
                    half2Score = ScoreEmbeddingAcrossBanks(
                        query.StreamEpoch,
                        half2Emb.AsSpan(0, embDim),
                        in h2Stats,
                        primaryBankKind,
                        primaryBank,
                        primaryBankStats,
                        secKind,
                        secBank,
                        secStats,
                        confirmation.Threshold,
                        effectiveMatchThreshold,
                        confirmation.IndeterminateScoreMargin,
                        competitors,
                        halfSec,
                        pool.MeanNearEndProbability,
                        isDoubleTalkContext);
                    hasHalfSplit = half1Score.IsFinite && half2Score.IsFinite;
                }
            }

            var input = new StreamingDecisionInput(
                query.Purpose,
                effectiveInputComplete,
                ringCaughtUp,
                query.HasFocusInterval,
                query.StrongUpstreamEvidence,
                hasRecentPrior,
                effectiveSpeechSamples,
                totalActiveSpeechSamples,
                pool.EchoMaskedSteps,
                pool.MeanQualityQ,
                pool.UsedLinearAec,
                pool.EvidenceRange,
                hasFullScore,
                fullScore,
                hasHalfSplit,
                half1Score,
                half2Score,
                effectiveMatchThreshold);

            StreamingDecision decision = ProgressiveDecisionPolicy.Decide(in input, confirmation, _policy.Scoring);
            int supportTail = _policy.StepSupportSamples - _policy.StepSamples;
            long requiredEnd = Math.Max(query.CandidateEndSampleExclusive, poolStart + confirmation.MinimumSpeechSamples + supportTail);
            long pendingStart = !ringCaughtUp ? bounds.EncodedWatermark : -1;
            long pendingEnd = !ringCaughtUp
                ? (bounds.EncodedWatermark < targetEnd
                    ? (query.InputComplete ? targetEnd : Math.Min(targetEnd, bounds.EncodedWatermark + _policy.StepSamples))
                    : query.CandidateEndSampleExclusive)
                : -1;
            SpeakerVerificationResult result = ProgressiveDecisionPolicy.BuildResult(
                in query,
                in input,
                in decision,
                confirmation,
                requiredEnd,
                pendingStart,
                pendingEnd,
                out long priorEvidenceEnd);

            if (result.Status == SpeakerVerificationStatus.Match)
            {
                _recentOwnerMatch.TryRecordMatch(prior.RunGeneration, query.StreamEpoch, priorEvidenceEnd);
                if (result.HighConfidenceMatch && !fullScore.IsEchoDominated && pool.HasEmbedding && !isDoubleTalkContext)
                    _sessionOwner.ObserveHighConfidenceOwner(query.StreamEpoch, fullEmb.AsSpan(0, embDim));

                if (_logger.IsEnabled(LogLevel.Trace))
                {
                    _logger.LogTrace(
                        "流式声纹验证通过: purpose={Purpose}, candidate={CandidateId}, reason={Reason}, scoreZ={Score:F3}/th={Threshold:F3}, " +
                        "rawCos={RawCos:F4}, meanQ={MeanQ:F3}, effMs={EffMs}, linearAec={LinearAec}, halfSplit={HalfSplit}, epoch={Epoch}, evidence=[{Start},{End}).",
                        query.Purpose,
                        query.CandidateId,
                        result.Reason,
                        result.Score,
                        result.Threshold,
                        result.RawCosineScore,
                        pool.MeanQualityQ,
                        effectiveSpeechSamples * 1000 / _policy.SampleRate,
                        pool.UsedLinearAec,
                        hasHalfSplit,
                        query.StreamEpoch,
                        result.EvidenceStartSample,
                        result.EvidenceEndSampleExclusive);
                }
            }
            else if (result.Status == SpeakerVerificationStatus.Mismatch && result.Reason != SpeakerVerificationReason.EchoDominatedMismatch)
            {
                _recentOwnerMatch.ClearMatch(prior.RunGeneration, query.StreamEpoch, query.CandidateEndSampleExclusive);
                _sessionOwner.ResetIfEpoch(query.StreamEpoch);
            }

            return result;
        }
        finally
        {
            ArrayPool<float>.Shared.Return(half2Emb);
            ArrayPool<float>.Shared.Return(half1Emb);
            ArrayPool<float>.Shared.Return(fullEmb);
        }
    }

    private long ResolvePoolStart(in SpeakerEvidenceQuery query, long targetEnd)
    {
        long anchorStart = query.CandidateStartSample;
        if (query.HasFocusInterval)
        {
            int padSamples = checked((int)((long)_policy.SampleRate * FocusLeadingPadMs / 1000));
            anchorStart = Math.Max(query.CandidateStartSample, query.FocusStartSample - padSamples);
        }

        long maxWindowFloor = targetEnd - _policy.Scoring.MaxEvaluationWindowSamples;
        return Math.Max(anchorStart, maxWindowFloor);
    }

    private long ComputeAudioWaitTarget(in SpeakerEvidenceQuery query, in StreamingLaneBounds bounds)
    {
        if (!bounds.HasStream || bounds.StreamEpoch != query.StreamEpoch)
            return query.CandidateEndSampleExclusive;
        long nextChunk = checked(bounds.RawPcmEnd + (_playbackActive ? _policy.PlaybackChunkSamples : _policy.ChunkSamples));
        return Math.Min(query.CandidateEndSampleExclusive, nextChunk);
    }

    private void ResolveSecondaryBank(
        SpeakerVerificationPurpose purpose,
        out SpeakerPurposeBank? secondaryKind,
        out SpeakerPrototypeBank? secondaryBank,
        out SpeakerAsNormBankStats? secondaryStats)
    {
        secondaryKind = purpose switch
        {
            SpeakerVerificationPurpose.Wakeup => SpeakerPurposeBank.WakeupPhrase,
            SpeakerVerificationPurpose.BargeInCommand => SpeakerPurposeBank.CleanNearEnd,
            _ => null,
        };
        secondaryBank = null;
        secondaryStats = null;
        if (secondaryKind is not { } kind)
            return;
        if (_banks.TryGetValue(kind, out SpeakerPrototypeBank? bank)
            && bank.IsUsable
            && _bankStats.TryGetValue(kind, out SpeakerAsNormBankStats? stats)
            && stats.IsValid)
        {
            secondaryBank = bank;
            secondaryStats = stats;
        }
    }

    private SpeakerWindowScore ScoreEmbeddingAcrossBanks(
        long streamEpoch,
        ReadOnlySpan<float> embedding,
        in SpeakerAsNormStats testStats,
        SpeakerPurposeBank primaryBankKind,
        SpeakerPrototypeBank primaryBank,
        SpeakerAsNormBankStats primaryBankStats,
        SpeakerPurposeBank? secondaryBankKind,
        SpeakerPrototypeBank? secondaryBank,
        SpeakerAsNormBankStats? secondaryBankStats,
        float baseThreshold,
        float effectiveMatchThreshold,
        float indeterminateMargin,
        SpeakerCompetitorSnapshot competitors,
        float speechDurationSeconds,
        float meanNearEndProbability,
        bool isDoubleTalkContext)
    {
        SpeakerWindowScore best = SpeakerScoringBackend.Score(
            embedding,
            in testStats,
            primaryBank,
            primaryBankStats,
            _asNormCohort,
            baseThreshold,
            indeterminateMargin,
            _policy.Scoring,
            competitors,
            speechDurationSeconds,
            meanNearEndProbability,
            isDoubleTalkContext,
            effectiveMatchThreshold);
        best = ApplySessionAdaptationIfClean(streamEpoch, embedding, in testStats, primaryBankKind, best, effectiveMatchThreshold, indeterminateMargin);

        if (secondaryBank is not null
            && secondaryBankStats is { IsValid: true }
            && !ReferenceEquals(secondaryBank, primaryBank)
            && secondaryBank.Centroid.Length == embedding.Length)
        {
            SpeakerWindowScore alt = SpeakerScoringBackend.Score(
                embedding,
                in testStats,
                secondaryBank,
                secondaryBankStats,
                _asNormCohort,
                baseThreshold,
                indeterminateMargin,
                _policy.Scoring,
                competitors,
                speechDurationSeconds,
                meanNearEndProbability,
                isDoubleTalkContext,
                effectiveMatchThreshold);
            if (secondaryBankKind is { } secKind)
            {
                alt = ApplySessionAdaptationIfClean(
                    streamEpoch,
                    embedding,
                    in testStats,
                    secKind,
                    alt,
                    effectiveMatchThreshold,
                    indeterminateMargin);
            }

            bool altBetter = alt.IsFinite
                && (!best.IsFinite || (best.IsEchoDominated && !alt.IsEchoDominated) || (!alt.IsEchoDominated && alt.Reported > best.Reported));
            if (altBetter)
                best = alt;
        }

        return best;
    }

    private SpeakerWindowScore ApplySessionAdaptationIfClean(
        long streamEpoch,
        ReadOnlySpan<float> embedding,
        in SpeakerAsNormStats testStats,
        SpeakerPurposeBank bankKind,
        SpeakerWindowScore score,
        float effectiveMatchThreshold,
        float indeterminateMargin)
    {
        if (bankKind != SpeakerPurposeBank.CleanNearEnd
            || !_policy.Scoring.EnableSessionOwnerAdaptation
            || !score.IsFinite
            || score.IsEchoDominated
            || !_sessionOwner.TryGetTetheredCentroid(streamEpoch, out float[] tethered, out SpeakerAsNormStats tetheredStats)
            || tethered.Length != embedding.Length)
        {
            return score;
        }

        float sessionCos = SpeakerEmbeddingMath.CosineSimilarity(embedding, tethered);
        float sessionZ = SpeakerAsNormScorer.SymmetricZ(sessionCos, in tetheredStats, in testStats);
        float sessionGainZ = sessionZ - score.CentroidScore;
        if (!float.IsFinite(sessionGainZ) || sessionGainZ <= 0f)
            return score;

        float deltaZ = Math.Min(sessionGainZ, MaxSessionAdaptationBoostZ);
        float boostedCentroid = score.EffectiveCentroid + deltaZ;
        float newCalibrated = Math.Max(score.EffectiveTop2, Math.Min(boostedCentroid, score.EffectiveBest));
        if (newCalibrated <= score.CalibratedScore)
            return score;

        float marginScale = Math.Max(indeterminateMargin, MinLlrMarginScaleZ);
        float newLlr = (newCalibrated - effectiveMatchThreshold) / marginScale * score.QualityWeight;
        return score with
        {
            CalibratedScore = newCalibrated,
            LogLikelihoodRatio = newLlr,
            EffectiveCentroidScore = boostedCentroid,
        };
    }

    private static float ComputeEffectiveMatchThreshold(
        float baseThreshold,
        float speechSeconds,
        bool hasRecentOwnerPrior,
        bool isDoubleTalkContext,
        bool hasActiveCompetitors,
        SpeakerScoringPolicy scoring)
    {
        if (!hasRecentOwnerPrior
            || isDoubleTalkContext
            || hasActiveCompetitors
            || !(scoring.ShortUtterancePriorThresholdRelaxation > 0f)
            || !float.IsFinite(speechSeconds))
        {
            return baseThreshold;
        }

        float refSec = scoring.QmfDurationReferenceSeconds;
        if (speechSeconds >= refSec)
            return baseThreshold;

        float span = Math.Max(0.1f, refSec - 0.2f);
        float shortness = Math.Clamp((refSec - speechSeconds) / span, 0f, 1f);
        return Math.Max(-5f, baseThreshold - scoring.ShortUtterancePriorThresholdRelaxation * shortness);
    }

    private SpeakerVerificationResult ObserveInferenceTimeout(in SpeakerEvidenceQuery query, in SpeakerVerificationResult pending)
    {
        SpeakerVerificationResult result = pending.WithInferenceTimeout();
        if (result.Reason != pending.Reason || result.Status != pending.Status)
        {
            _diagnostics.RecordResult(result.Status, result.Reason);
            _diagnostics.ObserveDecision(in query, in result);
        }
        return result;
    }

    private static float[]? ResolveEligibleDeviceResidualPrior(
        IStreamSpeakerService encoder,
        SpeakerVerificationPolicy policy,
        OwnerSpeakerProfileVariant variant,
        SpeakerCaptureDescriptor descriptor,
        ILogger logger)
    {
        if (!policy.Scoring.EnableDeviceResidualPrior)
            return null;
        if (variant.DeviceResidualPrior is not { Length: > 0 } prior || prior.Length != encoder.FeatureDim)
            return null;
        if (!IsKnownDevice(variant.CaptureDeviceId)
            || !IsKnownDevice(descriptor.CaptureDeviceId)
            || !string.Equals(variant.CaptureDeviceId, descriptor.CaptureDeviceId, StringComparison.Ordinal))
        {
            return null;
        }
        for (int i = 0; i < prior.Length; i++)
        {
            if (!float.IsFinite(prior[i]))
                return null;
        }
        logger.LogDebug(
            "Device residual prior enabled for '{Device}' (dim={Dim}, frames={Frames}).",
            descriptor.CaptureDeviceId,
            prior.Length,
            variant.DeviceResidualFrameCount);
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
}
