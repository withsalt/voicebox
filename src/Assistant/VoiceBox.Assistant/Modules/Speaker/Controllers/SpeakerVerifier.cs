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
/// on missing or mismatched cohort). Coordinates <see cref="StreamingSpeakerLane"/>,
/// <see cref="SpeakerIntervalPooler"/>, <see cref="SpeakerScorer"/>, and <see cref="SpeakerDecisionPolicy"/>.
/// </summary>
internal sealed class SpeakerVerifier : ISpeakerVerifier
{
    private const int FocusLeadingPadMs = 100;

    private readonly IStreamSpeakerService _encoder;
    private readonly SpeakerCaptureDescriptor _descriptor;
    private readonly SpeakerDecisionPolicy _policy;
    private readonly ILogger _logger;
    private readonly TimeProvider _timeProvider;
    private readonly IReadOnlyDictionary<SpeakerPurposeBank, SpeakerPrototypeBank> _banks;
    private readonly IReadOnlyDictionary<SpeakerPurposeBank, SpeakerAsNormCohort.BankStats> _bankStats;
    private readonly SpeakerAsNormCohort _asNormCohort;
    private readonly SpeakerVerificationDiagnostics _diagnostics;
    private readonly RecentOwnerMatchState _recentOwnerMatch;
    private readonly SpeakerCompetitorBank _competitors;
    private readonly StreamingSpeakerLane _lane;
    private readonly float[] _ownerConditioningEmbedding;
    private readonly string? _ownerConditioningModelId;
    private readonly string? _ownerConditioningModelDigest;
    private long _nextCandidateId;
    private long _lastEpoch;
    private volatile bool _playbackActive;
    private int _disposed;

    public SpeakerVerifier(
        IStreamSpeakerService encoder,
        SpeakerDecisionPolicy policy,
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
            "priorMean={PriorMean:F4}, priorStd={PriorStd:F4}, wakeupZ={WakeupZ:F2}/{WakeupHighZ:F2}, " +
            "bargeInZ={BargeInZ:F2}/{BargeInHighZ:F2}, singleTalkZ={SingleTalkZ:F2}/{SingleTalkHighZ:F2}.",
            _asNormCohort.CohortId,
            _asNormCohort.Count,
            _asNormCohort.EmbeddingSize,
            policy.Scoring.AsNormTopK > 0 ? policy.Scoring.AsNormTopK : _asNormCohort.DefaultTopK,
            _asNormCohort.PriorMean,
            _asNormCohort.PriorStd,
            policy.WakeupConfirmation.Threshold,
            policy.WakeupConfirmation.HighConfidenceThreshold,
            policy.BargeInConfirmation.Threshold,
            policy.BargeInConfirmation.HighConfidenceThreshold,
            policy.SingleTalkConfirmation.Threshold,
            policy.SingleTalkConfirmation.HighConfidenceThreshold);

        _competitors = new SpeakerCompetitorBank(
            policy.Scoring.MaxCompetitorPrototypes,
            policy.SampleRate,
            policy.SampleRate / 2,
            policy.Scoring.RenderActiveRms);
        _lane = new StreamingSpeakerLane(encoder, policy, _competitors, _diagnostics, logger);
        _recentOwnerMatch = new RecentOwnerMatchState();

        float[]? cleanCentroid = banks.TryGetValue(SpeakerPurposeBank.CleanNearEnd, out SpeakerPrototypeBank? cleanBank)
            ? cleanBank.Centroid
            : banks.Values.FirstOrDefault()?.Centroid;
        _ownerConditioningEmbedding = CreateNormalizedConditioningEmbedding(variant.ConditioningEmbedding ?? cleanCentroid);
        _ownerConditioningModelId = encoder.ModelId;
        _ownerConditioningModelDigest = encoder.ModelDigest;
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
        int wakeupPreRollMs = 0,
        SpeakerTuning? tuning = null)
    {
        ArgumentNullException.ThrowIfNull(encoder);
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(descriptor);
        ArgumentNullException.ThrowIfNull(logger);
        if (!effectivePurposes.Any)
            throw new InvalidOperationException("SpeakerVerifier must not be created without an effective online purpose.");

        SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(
            encoder,
            options,
            audioSampleRate,
            audioChannels,
            effectivePurposes,
            wakeupPreRollMs,
            tuning);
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
    public SpeakerDecisionPolicy Policy => _policy;
    public SpeakerVerificationDiagnostics Diagnostics => _diagnostics;
    public SpeakerCompetitorBank Competitors => _competitors;
    internal bool HasPendingBackgroundWork => _lane.HasPendingBackgroundWork;
    internal SpeakerAsNormCohort AsNormCohort => _asNormCohort;
    public ReadOnlyMemory<float> OwnerConditioningEmbedding => _ownerConditioningEmbedding;
    public string? OwnerConditioningModelId => _ownerConditioningModelId;
    public string? OwnerConditioningModelDigest => _ownerConditioningModelDigest;

    public void Start()
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        _recentOwnerMatch.ResetForStart();
        _competitors.Reset();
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
    }

    public void OnSpeakerCapture(in SpeakerCaptureFrame frame)
    {
        if (Volatile.Read(ref _disposed) != 0 || !_lane.IsStarted)
            return;

        if (!_lane.AppendPrimaryFrame(in frame, out long epoch, out _, out bool timelineReset))
        {
            if (timelineReset)
                _recentOwnerMatch.InvalidateCurrentStream();
            return;
        }

        if (!frame.RenderAudio.IsEmpty)
            _competitors.ObserveRender(frame.SourceRange.StreamEpoch, frame.RenderAudio.Span, frame.RenderRms, _playbackActive, _lane);

        if (_playbackActive)
            _recentOwnerMatch.ObservePlaybackSamples(frame.SourceRange.StreamEpoch, frame.SourceRange.Length);

        if (timelineReset)
        {
            _recentOwnerMatch.InvalidateCurrentStream();
            _lastEpoch = epoch;
        }
        else if (epoch != _lastEpoch)
        {
            _recentOwnerMatch.ObserveStreamEpoch(epoch);
            _lastEpoch = epoch;
        }
    }

    public void ObserveNearEndQuality(in SpeakerNearEndFrameQuality quality)
    {
        if (Volatile.Read(ref _disposed) != 0 || !_lane.IsStarted)
            return;
        _lane.RecordNearEndQuality(in quality);
        if (_playbackActive)
            _competitors.ObserveEchoQuality(in quality, _playbackActive, _lane);
    }

    public void ObserveLinearAecAudio(long streamEpoch, long startSample, long endSampleExclusive, ReadOnlySpan<float> audio, bool isConverged)
    {
        if (Volatile.Read(ref _disposed) != 0 || !_lane.IsStarted || !_playbackActive)
            return;
        _lane.RecordLinearAecAudio(streamEpoch, startSample, endSampleExclusive, audio, isConverged);
    }

    public SpeakerCandidateId NewCandidateId() => new(Interlocked.Increment(ref _nextCandidateId));

    public TimeSpan GetInferenceTimeout(SpeakerVerificationPurpose purpose) => _policy.GetConfirmation(purpose).InferenceTimeout;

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
                    StreamingSpeakerLane.Bounds bounds = _lane.GetBounds();
                    long targetEnd = ComputeAudioWaitTarget(in query, in bounds);
                    bool waitingForMoreAudio = !bounds.HasStream || (bounds.StreamEpoch == query.StreamEpoch && targetEnd > bounds.RawPcmEnd);
                    if (waitingForMoreAudio)
                    {
                        audioWaitCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
                        Task audioSignal = _lane.WaitForAudioTarget(query.StreamEpoch, targetEnd, audioWaitCts.Token);
                        StreamingSpeakerLane.Bounds post = _lane.GetBounds();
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
        SpeakerDecisionPolicy.PurposePolicy confirmation = _policy.GetConfirmation(query.Purpose);
        if (!_policy.IsEnabled(query.Purpose) || Volatile.Read(ref _disposed) != 0 || !_lane.IsStarted)
            return SpeakerVerificationResult.Unavailable(confirmation.Threshold, in query, SpeakerVerificationReason.NotReady, requiredMatches: 1);

        SpeakerPurposeBank primaryBankKind = SpeakerDecisionPolicy.GetBank(query.Purpose);
        if (!_banks.TryGetValue(primaryBankKind, out SpeakerPrototypeBank? primaryBank)
            || !primaryBank.IsUsable
            || !_bankStats.TryGetValue(primaryBankKind, out SpeakerAsNormCohort.BankStats? primaryBankStats)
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

        StreamingSpeakerLane.Bounds bounds = _lane.GetBounds();
        if (!bounds.HasStream)
            return SpeakerVerificationResult.Unavailable(confirmation.Threshold, in query, SpeakerVerificationReason.NotReady, requiredMatches: 1);

        RecentOwnerMatchState.Snapshot prior = _recentOwnerMatch.CaptureSnapshot(bounds.StreamEpoch);
        if (query.StreamEpoch != bounds.StreamEpoch)
            return SpeakerVerificationResult.Unavailable(confirmation.Threshold, in query, SpeakerVerificationReason.StreamEpochMismatch, requiredMatches: 1);
        if (query.CandidateStartSample < bounds.RetainedStart)
            return SpeakerVerificationResult.Unavailable(confirmation.Threshold, in query, SpeakerVerificationReason.AudioExpired, requiredMatches: 1);
        if (query.CandidateStartSample < bounds.SegmentStart)
            return SpeakerVerificationResult.Unavailable(confirmation.Threshold, in query, SpeakerVerificationReason.TimelineGap, requiredMatches: 1);

        // RequestFlush ONLY on InputComplete tail drain so live streaming keeps hitting pinned 80/120ms OrtIoBinding hot slots & batch=2 pairing.
        long targetEnd = Math.Min(query.CandidateEndSampleExclusive, bounds.RawPcmEnd);
        int activeChunk = _playbackActive ? _policy.PlaybackChunkSamples : _policy.ChunkSamples;
        bool workerPending = query.InputComplete
            ? bounds.EncodedWatermark < targetEnd
            : (targetEnd - bounds.EncodedWatermark) >= activeChunk;
        if (query.InputComplete && workerPending)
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
            SpeakerIntervalPooler.PoolResult pool = poolEnd > poolStart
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
            SpeakerCompetitorBank.BankSnapshot competitors = _competitors.Snapshot;
            bool isDoubleTalkContext = useNearEndMask || pool.RenderActiveRatio >= 0.25f;
            float effectiveMatchThreshold = ComputeEffectiveMatchThreshold(
                confirmation.Threshold,
                speechSeconds,
                hasRecentPrior,
                isDoubleTalkContext,
                competitors.IsUsable,
                _policy.Scoring);

            ResolveSecondaryBank(query.Purpose, out SpeakerPrototypeBank? secBank, out SpeakerAsNormCohort.BankStats? secStats);

            bool hasFullScore = false;
            SpeakerWindowScore fullScore = default;
            if (pool.HasEmbedding
                && _asNormCohort.TryComputeStats(fullEmb.AsSpan(0, embDim), _policy.Scoring.AsNormTopK, _policy.Scoring.AsNormMinStd, out SpeakerAsNormCohort.Stats fullTestStats))
            {
                fullScore = SpeakerScorer.ScoreAcrossBanks(
                    fullEmb.AsSpan(0, embDim),
                    in fullTestStats,
                    primaryBank,
                    primaryBankStats,
                    secBank,
                    secStats,
                    _asNormCohort,
                    confirmation.Threshold,
                    effectiveMatchThreshold,
                    confirmation.IndeterminateScoreMargin,
                    _policy.Scoring,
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
                if (_asNormCohort.TryComputeStats(half1Emb.AsSpan(0, embDim), _policy.Scoring.AsNormTopK, _policy.Scoring.AsNormMinStd, out SpeakerAsNormCohort.Stats h1Stats)
                    && _asNormCohort.TryComputeStats(half2Emb.AsSpan(0, embDim), _policy.Scoring.AsNormTopK, _policy.Scoring.AsNormMinStd, out SpeakerAsNormCohort.Stats h2Stats))
                {
                    half1Score = SpeakerScorer.ScoreAcrossBanks(
                        half1Emb.AsSpan(0, embDim),
                        in h1Stats,
                        primaryBank,
                        primaryBankStats,
                        secBank,
                        secStats,
                        _asNormCohort,
                        confirmation.Threshold,
                        effectiveMatchThreshold,
                        confirmation.IndeterminateScoreMargin,
                        _policy.Scoring,
                        competitors,
                        halfSec,
                        pool.MeanNearEndProbability,
                        isDoubleTalkContext);
                    half2Score = SpeakerScorer.ScoreAcrossBanks(
                        half2Emb.AsSpan(0, embDim),
                        in h2Stats,
                        primaryBank,
                        primaryBankStats,
                        secBank,
                        secStats,
                        _asNormCohort,
                        confirmation.Threshold,
                        effectiveMatchThreshold,
                        confirmation.IndeterminateScoreMargin,
                        _policy.Scoring,
                        competitors,
                        halfSec,
                        pool.MeanNearEndProbability,
                        isDoubleTalkContext);
                    hasHalfSplit = half1Score.IsFinite && half2Score.IsFinite;
                }
            }

            var input = new SpeakerDecisionPolicy.DecisionInput(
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
                pool.HasEvidenceRange,
                pool.EvidenceStartSample,
                pool.EvidenceEndSampleExclusive,
                hasFullScore,
                fullScore,
                hasHalfSplit,
                half1Score,
                half2Score,
                effectiveMatchThreshold);

            int supportTail = _policy.StepSupportSamples - _policy.StepSamples;
            long requiredEnd = Math.Max(query.CandidateEndSampleExclusive, poolStart + confirmation.MinimumSpeechSamples + supportTail);
            long pendingStart = !ringCaughtUp ? bounds.EncodedWatermark : -1;
            long pendingEnd = !ringCaughtUp
                ? (bounds.EncodedWatermark < targetEnd
                    ? (query.InputComplete ? targetEnd : Math.Min(targetEnd, bounds.EncodedWatermark + activeChunk))
                    : query.CandidateEndSampleExclusive)
                : -1;

            SpeakerVerificationResult result = SpeakerDecisionPolicy.Decide(
                in query, in input, confirmation, _policy.Scoring, requiredEnd, pendingStart, pendingEnd, out long priorEvidenceEnd);

            if (result.Status == SpeakerVerificationStatus.Match)
            {
                _recentOwnerMatch.TryRecordMatch(prior.RunGeneration, query.StreamEpoch, priorEvidenceEnd);
                if (_logger.IsEnabled(LogLevel.Trace))
                {
                    _logger.LogTrace(
                        "流式声纹验证通过: purpose={Purpose}, candidate={CandidateId}, reason={Reason}, scoreZ={Score:F3}/th={Threshold:F3}, " +
                        "rawCos={RawCos:F4}, meanQ={MeanQ:F3}, effMs={EffMs}, linearAec={LinearAec}, halfSplit={HalfSplit}, epoch={Epoch}, evidence=[{Start},{End}).",
                        query.Purpose, query.CandidateId, result.Reason, result.Score, result.Threshold, result.RawCosineScore,
                        pool.MeanQualityQ, effectiveSpeechSamples * 1000 / _policy.SampleRate, pool.UsedLinearAec, hasHalfSplit,
                        query.StreamEpoch, result.EvidenceStartSample, result.EvidenceEndSampleExclusive);
                }
            }
            else if (result.Status == SpeakerVerificationStatus.Mismatch && result.Reason != SpeakerVerificationReason.EchoDominatedMismatch)
            {
                _recentOwnerMatch.ClearMatch(prior.RunGeneration, query.StreamEpoch, query.CandidateEndSampleExclusive);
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
        return Math.Max(anchorStart, targetEnd - _policy.Scoring.MaxEvaluationWindowSamples);
    }

    private long ComputeAudioWaitTarget(in SpeakerEvidenceQuery query, in StreamingSpeakerLane.Bounds bounds)
    {
        if (!bounds.HasStream || bounds.StreamEpoch != query.StreamEpoch)
            return query.CandidateEndSampleExclusive;
        long nextChunk = checked(bounds.RawPcmEnd + (_playbackActive ? _policy.PlaybackChunkSamples : _policy.ChunkSamples));
        return Math.Min(query.CandidateEndSampleExclusive, nextChunk);
    }

    private void ResolveSecondaryBank(SpeakerVerificationPurpose purpose, out SpeakerPrototypeBank? secondaryBank, out SpeakerAsNormCohort.BankStats? secondaryStats)
    {
        SpeakerPurposeBank? secondaryKind = purpose switch
        {
            SpeakerVerificationPurpose.Wakeup => SpeakerPurposeBank.WakeupPhrase,
            SpeakerVerificationPurpose.BargeInCommand => SpeakerPurposeBank.CleanNearEnd,
            _ => null,
        };
        secondaryBank = null;
        secondaryStats = null;
        if (secondaryKind is { } kind
            && _banks.TryGetValue(kind, out SpeakerPrototypeBank? bank)
            && bank.IsUsable
            && _bankStats.TryGetValue(kind, out SpeakerAsNormCohort.BankStats? stats)
            && stats.IsValid)
        {
            secondaryBank = bank;
            secondaryStats = stats;
        }
    }

    private static float ComputeEffectiveMatchThreshold(
        float baseThreshold,
        float speechSeconds,
        bool hasRecentOwnerPrior,
        bool isDoubleTalkContext,
        bool hasActiveCompetitors,
        SpeakerDecisionPolicy.ScoringPolicy scoring)
    {
        if (!hasRecentOwnerPrior || isDoubleTalkContext || hasActiveCompetitors || !(scoring.ShortUtterancePriorThresholdRelaxation > 0f) || !float.IsFinite(speechSeconds))
            return baseThreshold;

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

    private static float[] CreateNormalizedConditioningEmbedding(float[]? source)
    {
        if (source is not { Length: > 0 })
            return [];
        var copy = new float[source.Length];
        source.CopyTo(copy, 0);
        return SpeakerEmbeddingMath.TryNormalizeInPlace(copy) ? copy : [];
    }
}
