using System.Buffers;
using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Capabilities.Speaker.Contracts;
using VoiceBox.Assistant.Capabilities.Speaker.Diagnostics;
using VoiceBox.Assistant.Capabilities.Speaker.Models;
using VoiceBox.Assistant.Capabilities.Speaker.Policies;
using VoiceBox.Assistant.Capabilities.Speaker.Profiles;
using VoiceBox.Assistant.Capabilities.Speaker.State;
using VoiceBox.Assistant.Capabilities.Speaker.Streaming;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.CoreDomain.Configuration;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Core.Services.SpeakerService;

namespace VoiceBox.Assistant.Capabilities.Speaker.Controllers;

/// <summary>
/// 因果流式开放集 1:N 多说话人声纹验证器控制外壳：
/// 纯 AS-Norm、对缺失或不匹配队列严格 fail-closed、Top-1/Top-2 竞争边际与 H1/H2 同说话人一致性；
/// 全量注册用户共享同一 <see cref="StreamingSpeakerLane"/> 实例。
/// </summary>
internal sealed class SpeakerVerifier : ISpeakerVerifier
{
    private const int FocusLeadingPadMs = 100;

    private readonly IStreamingSpeakerService _encoder;
    private readonly IdentityCaptureDescriptor _descriptor;
    private readonly SpeakerDecisionPolicy _policy;
    private readonly ILogger _logger;
    private readonly TimeProvider _timeProvider;
    private readonly EnrolledUserSlot[] _enrolledSlots;
    private readonly Dictionary<string, EnrolledUserSlot> _slotsByUserId;
    private readonly IReadOnlyList<AssistantUserProfile> _enrolledUsers;
    private readonly SpeakerAsNormCohort _asNormCohort;
    private readonly SpeakerVerificationDiagnostics _diagnostics;
    private readonly RecentSpeakerMatchState _recentSpeakerMatch;
    private readonly SpeakerCompetitorBank _competitors;
    private readonly StreamingSpeakerLane _lane;
    private readonly string? _conditioningModelId;
    private readonly string? _conditioningModelDigest;
    private long _nextCandidateId;
    private long _lastEpoch;
    private volatile bool _playbackActive;
    private int _disposed;

    public SpeakerVerifier(
        IStreamingSpeakerService encoder,
        SpeakerDecisionPolicy policy,
        IReadOnlyList<EnrolledSpeakerRecord> enrolledSpeakers,
        IdentityCaptureDescriptor descriptor,
        ILogger logger,
        TimeProvider timeProvider)
    {
        _encoder = encoder ?? throw new ArgumentNullException(nameof(encoder));
        _policy = policy ?? throw new ArgumentNullException(nameof(policy));
        ArgumentNullException.ThrowIfNull(enrolledSpeakers);
        if (enrolledSpeakers.Count == 0)
            throw new InvalidOperationException("SpeakerVerifier requires at least one enrolled speaker.");
        _descriptor = descriptor ?? throw new ArgumentNullException(nameof(descriptor));
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
        _timeProvider = timeProvider ?? throw new ArgumentNullException(nameof(timeProvider));
        _diagnostics = new SpeakerVerificationDiagnostics(logger, timeProvider);

        _asNormCohort = SpeakerAsNormCohort.LoadRequired(encoder, policy.Scoring.AsNormCohortPath);

        var slots = new EnrolledUserSlot[enrolledSpeakers.Count];
        var caseInsensitiveGuard = new HashSet<string>(enrolledSpeakers.Count, StringComparer.OrdinalIgnoreCase);
        var byUserId = new Dictionary<string, EnrolledUserSlot>(enrolledSpeakers.Count, StringComparer.Ordinal);
        var users = new AssistantUserProfile[enrolledSpeakers.Count];
        for (int i = 0; i < enrolledSpeakers.Count; i++)
        {
            EnrolledSpeakerRecord record = enrolledSpeakers[i]
                ?? throw new ArgumentException("Enrolled speakers cannot contain null.", nameof(enrolledSpeakers));
            if (!caseInsensitiveGuard.Add(record.User.UserId))
                throw new InvalidOperationException($"Duplicate enrolled speaker userId '{record.User.UserId}'.");
            Dictionary<SpeakerPurposeBank, SpeakerPrototypeBank> banks = record.Variant.Banks
                .Where(static pair => pair.Value.IsUsable)
                .ToDictionary(static pair => pair.Key, static pair => pair.Value);
            if (banks.Count == 0)
                throw new InvalidOperationException($"Speaker profile variant for user '{record.User.UserId}' has no usable prototype banks.");

            IReadOnlyDictionary<SpeakerPurposeBank, SpeakerAsNormCohort.BankStats> bankStats =
                _asNormCohort.ComputeRequiredBankStats(banks, policy.Scoring.AsNormTopK, policy.Scoring.AsNormMinStd);

            float[]? cleanCentroid = banks.TryGetValue(SpeakerPurposeBank.CleanNearEnd, out SpeakerPrototypeBank? cleanBank)
                ? cleanBank.Centroid
                : banks.Values.FirstOrDefault()?.Centroid;
            float[] conditioning = CreateNormalizedConditioningEmbedding(record.Variant.ConditioningEmbedding ?? cleanCentroid);

            var slot = new EnrolledUserSlot(record.User, banks, bankStats, conditioning);
            byUserId.Add(record.User.UserId, slot);
            slots[i] = slot;
            users[i] = record.User;
        }

        _enrolledSlots = slots;
        _slotsByUserId = byUserId;
        _enrolledUsers = Array.AsReadOnly(users);

        logger.LogDebug(
            "Streaming 1:N AS-Norm speaker verifier initialized: users={UserCount}, cohort={CohortId}, speakers={Count}, dim={Dim}, topK={TopK}, "
            + "marginZ={MarginZ:F2}, wakeupZ={WakeupZ:F2}/{WakeupHighZ:F2}, "
            + "bargeInZ={BargeInZ:F2}/{BargeInHighZ:F2}, singleTalkZ={SingleTalkZ:F2}/{SingleTalkHighZ:F2}.",
            _enrolledSlots.Length,
            _asNormCohort.CohortId,
            _asNormCohort.Count,
            _asNormCohort.EmbeddingDimension,
            policy.Scoring.AsNormTopK > 0 ? policy.Scoring.AsNormTopK : _asNormCohort.DefaultTopK,
            policy.SingleTalkConfirmation.CompetitorMargin,
            policy.WakeupConfirmation.Threshold,
            policy.WakeupConfirmation.HighConfidenceThreshold,
            policy.BargeInConfirmation.Threshold,
            policy.BargeInConfirmation.HighConfidenceThreshold,
            policy.SingleTalkConfirmation.Threshold,
            policy.SingleTalkConfirmation.HighConfidenceThreshold);

        _conditioningModelId = encoder.ModelId;
        _conditioningModelDigest = encoder.ModelDigest;
        _recentSpeakerMatch = new RecentSpeakerMatchState();
        _competitors = new SpeakerCompetitorBank(
            policy.Scoring.MaxCompetitorPrototypes,
            policy.SampleRate,
            policy.SampleRate / 2,
            policy.Scoring.RenderActiveRms);
        _lane = new StreamingSpeakerLane(encoder, policy, _competitors, _diagnostics, timeProvider, logger);
    }

    public static SpeakerVerifier Create(
        IStreamingSpeakerService encoder,
        VoiceAssistantSpeakerOptions options,
        SpeakerPurposeSet effectivePurposes,
        IdentityCaptureDescriptor descriptor,
        int audioSampleRate,
        int audioChannels,
        ILogger logger,
        TimeProvider timeProvider,
        int wakeupPreRollMs = 0,
        SpeakerTuning? tuning = null)
    {
        ArgumentNullException.ThrowIfNull(encoder);
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(descriptor);
        ArgumentNullException.ThrowIfNull(logger);
        ArgumentNullException.ThrowIfNull(timeProvider);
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

        string registryDirectory = options.ResolveRegistryDirectory();
        IReadOnlyList<EnrolledSpeakerRecord> enrolled = SpeakerRegistryStore.LoadEnrolledSpeakers(registryDirectory, encoder, descriptor, policy.RequiredBanks);
        return new SpeakerVerifier(encoder, policy, enrolled, descriptor, logger, timeProvider);
    }

    public IdentityCaptureDescriptor Descriptor => _descriptor;
    public AudioRetentionRequirement RetentionRequirement => _policy.RetentionRequirement;
    public Task EvidenceChanged => _lane.EvidenceChanged;
    public SpeakerDecisionPolicy Policy => _policy;
    public SpeakerVerificationDiagnostics Diagnostics => _diagnostics;
    public SpeakerCompetitorBank Competitors => _competitors;
    internal bool HasPendingBackgroundWork => _lane.HasPendingBackgroundWork;
    internal SpeakerAsNormCohort AsNormCohort => _asNormCohort;
    public IReadOnlyList<AssistantUserProfile> EnrolledUsers => _enrolledUsers;
    public string? ConditioningModelId => _conditioningModelId;
    public string? ConditioningModelDigest => _conditioningModelDigest;

    public bool TryGetConditioningEmbedding(string userId, out ReadOnlyMemory<float> embedding)
    {
        if (!string.IsNullOrEmpty(userId)
            && _slotsByUserId.TryGetValue(userId, out EnrolledUserSlot? slot)
            && slot.ConditioningEmbedding.Length > 0)
        {
            embedding = slot.ConditioningEmbedding;
            return true;
        }

        embedding = ReadOnlyMemory<float>.Empty;
        return false;
    }

    public void ResetEchoCompetitors() => _competitors.Reset();

    public void Start()
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        _recentSpeakerMatch.ResetForStart();
        _competitors.Reset();
        _playbackActive = false;
        _lastEpoch = 0;
        _lane.PlaybackActive = false;
        _lane.Start();
    }

    public async Task StopAsync(CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        _recentSpeakerMatch.ResetForStop();
        _playbackActive = false;
        _lane.PlaybackActive = false;
        await _lane.StopAsync().ConfigureAwait(false);
        _diagnostics.LogSummary();
        _competitors.Reset();
    }

    public void OnIdentityCapture(in IdentityCaptureFrame frame)
    {
        if (Volatile.Read(ref _disposed) != 0 || !_lane.IsStarted)
            return;

        if (!_lane.AppendPrimaryFrame(in frame, out long epoch, out _, out bool timelineReset))
        {
            if (timelineReset || frame.HasDiscontinuity)
                _competitors.ResetTimeline();
            if (timelineReset)
                _recentSpeakerMatch.InvalidateCurrentStream();
            return;
        }

        bool resetCompetitorTimeline = timelineReset || frame.HasDiscontinuity;
        if (!frame.RenderAudio.IsEmpty)
        {
            _competitors.ObserveRender(
                frame.SourceRange.StreamEpoch,
                frame.RenderAudio.Span,
                frame.RenderRms,
                _playbackActive,
                _lane,
                resetCompetitorTimeline);
        }
        else if (resetCompetitorTimeline)
        {
            _competitors.ResetTimeline();
        }

        if (_playbackActive)
            _recentSpeakerMatch.ObservePlaybackSamples(frame.SourceRange.StreamEpoch, frame.SourceRange.Length);

        if (timelineReset)
        {
            _recentSpeakerMatch.InvalidateCurrentStream();
            _lastEpoch = epoch;
        }
        else if (epoch != _lastEpoch)
        {
            _recentSpeakerMatch.ObserveStreamEpoch(epoch);
            _lastEpoch = epoch;
        }
    }

    public void ObserveNearEndQuality(in ResolvedNearEndQuality quality)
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
        _recentSpeakerMatch.ResetForStop();
        _lane.Dispose();
    }

    private SpeakerVerificationResult EvaluateCore(in SpeakerEvidenceQuery query)
    {
        SpeakerDecisionPolicy.PurposePolicy confirmation = _policy.GetConfirmation(query.Purpose);
        if (!_policy.IsEnabled(query.Purpose) || Volatile.Read(ref _disposed) != 0 || !_lane.IsStarted)
            return SpeakerVerificationResult.Unavailable(confirmation.Threshold, in query, SpeakerVerificationReason.NotReady, requiredMatches: 1);

        SpeakerPurposeBank primaryBankKind = SpeakerDecisionPolicy.GetBank(query.Purpose);
        if (!HasAnyUsableBank(primaryBankKind))
            return SpeakerVerificationResult.Unavailable(confirmation.Threshold, in query, SpeakerVerificationReason.MissingPurposeBank, requiredMatches: 1);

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

        RecentSpeakerMatchState.Snapshot prior = _recentSpeakerMatch.CaptureSnapshot(bounds.StreamEpoch);
        if (query.StreamEpoch != bounds.StreamEpoch)
            return SpeakerVerificationResult.Unavailable(confirmation.Threshold, in query, SpeakerVerificationReason.StreamEpochMismatch, requiredMatches: 1);
        if (query.CandidateStartSample < bounds.RetainedStart)
            return SpeakerVerificationResult.Unavailable(confirmation.Threshold, in query, SpeakerVerificationReason.AudioExpired, requiredMatches: 1);
        if (query.CandidateStartSample < bounds.SegmentStart)
            return SpeakerVerificationResult.Unavailable(confirmation.Threshold, in query, SpeakerVerificationReason.TimelineGap, requiredMatches: 1);

        // 仅在 InputComplete 尾刷时触发 RequestFlush，确保在线流式始终命中 80/120ms OrtIoBinding 固定槽与 batch=2 配对。
        long targetEnd = Math.Min(query.CandidateEndSampleExclusive, bounds.RawPcmEnd);
        int activeChunk = _playbackActive ? _policy.PlaybackChunkSamples : _policy.ChunkSamples;
        bool workerPending = query.InputComplete ? bounds.EncodedWatermark < targetEnd : (targetEnd - bounds.EncodedWatermark) >= activeChunk;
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
        int embDim = _encoder.EmbeddingDimension;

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
            SpeakerCompetitorBank.BankSnapshot competitors = _competitors.Snapshot;
            bool isDoubleTalkContext = useNearEndMask || pool.RenderActiveRatio >= 0.25f;

            // Step 1：全量注册用户无偏置 1:N 打分（单次 testStats 计算）。
            MultiUserScoreResult fullEval = default;
            SpeakerAsNormCohort.Stats fullTestStats = default;
            bool hasFullTestStats = pool.HasEmbedding
                && _asNormCohort.TryComputeStats(fullEmb.AsSpan(0, embDim), _policy.Scoring.AsNormTopK, _policy.Scoring.AsNormMinStd, out fullTestStats);
            if (hasFullTestStats)
            {
                fullEval = ScoreAllUsers(
                    fullEmb.AsSpan(0, embDim),
                    in fullTestStats,
                    query.Purpose,
                    primaryBankKind,
                    confirmation.Threshold,
                    confirmation.Threshold,
                    confirmation.IndeterminateScoreMargin,
                    competitors,
                    speechSeconds,
                    pool.MeanNearEndProbability,
                    isDoubleTalkContext);
            }

            // 防粘滞近期先验：仅当同一说话人已在原始 1:N 领先时生效。
            bool hasRecentPrior = fullEval.HasTop1
                && prior.AppliesTo(fullEval.Top1UserId, in query, confirmation)
                && (!fullEval.HasRunnerUp || fullEval.MarginZ >= SpeakerDecisionPolicy.RecentPriorMinLeadMarginZ);

            float effectiveMatchThreshold = ComputeEffectiveMatchThreshold(
                confirmation.Threshold,
                speechSeconds,
                hasRecentPrior,
                isDoubleTalkContext,
                competitors.IsUsable,
                _policy.Scoring);

            SpeakerWindowScore fullScore = fullEval.Top1Score;
            if (fullEval.HasTop1 && hasFullTestStats && effectiveMatchThreshold != confirmation.Threshold && fullEval.Top1Slot is not null)
            {
                fullScore = ScoreSingleUser(
                    fullEval.Top1Slot,
                    fullEmb.AsSpan(0, embDim),
                    in fullTestStats,
                    query.Purpose,
                    primaryBankKind,
                    confirmation.Threshold,
                    effectiveMatchThreshold,
                    confirmation.IndeterminateScoreMargin,
                    competitors,
                    speechSeconds,
                    pool.MeanNearEndProbability,
                    isDoubleTalkContext);
            }

            // Step 2：0% 重叠 H1/H2 1:N 半切分评估，拦截句中换人抢话。
            bool hasHalfSplit = false;
            string? half1UserId = null;
            string? half2UserId = null;
            SpeakerWindowScore half1Score = default;
            SpeakerWindowScore half2Score = default;
            float half2MarginZ = float.PositiveInfinity;
            if (fullEval.HasTop1 && pool.HasHalfSplit)
            {
                float halfSec = speechSeconds * 0.5f;
                if (_asNormCohort.TryComputeStats(
                        half1Emb.AsSpan(0, embDim),
                        _policy.Scoring.AsNormTopK,
                        _policy.Scoring.AsNormMinStd,
                        out SpeakerAsNormCohort.Stats h1Stats)
                    && _asNormCohort.TryComputeStats(
                        half2Emb.AsSpan(0, embDim),
                        _policy.Scoring.AsNormTopK,
                        _policy.Scoring.AsNormMinStd,
                        out SpeakerAsNormCohort.Stats h2Stats))
                {
                    MultiUserScoreResult h1Eval = ScoreAllUsers(
                        half1Emb.AsSpan(0, embDim),
                        in h1Stats,
                        query.Purpose,
                        primaryBankKind,
                        confirmation.Threshold,
                        effectiveMatchThreshold,
                        confirmation.IndeterminateScoreMargin,
                        competitors,
                        halfSec,
                        pool.MeanNearEndProbability,
                        isDoubleTalkContext);
                    MultiUserScoreResult h2Eval = ScoreAllUsers(
                        half2Emb.AsSpan(0, embDim),
                        in h2Stats,
                        query.Purpose,
                        primaryBankKind,
                        confirmation.Threshold,
                        effectiveMatchThreshold,
                        confirmation.IndeterminateScoreMargin,
                        competitors,
                        halfSec,
                        pool.MeanNearEndProbability,
                        isDoubleTalkContext);
                    if (h1Eval.HasTop1 && h2Eval.HasTop1)
                    {
                        hasHalfSplit = true;
                        half1UserId = h1Eval.Top1UserId;
                        half1Score = h1Eval.Top1Score;
                        half2UserId = h2Eval.Top1UserId;
                        half2Score = h2Eval.Top1Score;
                        half2MarginZ = h2Eval.MarginZ;
                    }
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
                fullEval.HasTop1,
                fullScore,
                hasHalfSplit,
                half1Score,
                half2Score,
                effectiveMatchThreshold,
                Top1UserId: fullEval.Top1UserId,
                RunnerUpUserId: fullEval.RunnerUpUserId,
                HasRunnerUp: fullEval.HasRunnerUp,
                RunnerUpScore: fullEval.RunnerUpScore,
                MarginZ: fullEval.MarginZ,
                Half1UserId: half1UserId,
                Half2UserId: half2UserId,
                Half2MarginZ: half2MarginZ);

            int supportTail = _policy.StepSupportSamples - _policy.StepSamples;
            long requiredEnd = Math.Max(query.CandidateEndSampleExclusive, poolStart + confirmation.MinimumSpeechSamples + supportTail);
            long pendingStart = !ringCaughtUp ? bounds.EncodedWatermark : -1;
            long pendingEnd = !ringCaughtUp
                ? (bounds.EncodedWatermark < targetEnd
                    ? (query.InputComplete ? targetEnd : Math.Min(targetEnd, bounds.EncodedWatermark + activeChunk))
                    : query.CandidateEndSampleExclusive)
                : -1;

            SpeakerVerificationResult result = SpeakerDecisionEngine.Decide(
                in query,
                in input,
                confirmation,
                _policy.Scoring,
                requiredEnd,
                pendingStart,
                pendingEnd,
                out long priorEvidenceEnd);

            if (result.Status == SpeakerVerificationStatus.Match && !string.IsNullOrEmpty(result.MatchedUserId))
            {
                _recentSpeakerMatch.TryRecordMatch(prior.RunGeneration, result.MatchedUserId, query.StreamEpoch, priorEvidenceEnd);
                if (_logger.IsEnabled(LogLevel.Trace))
                {
                    _logger.LogTrace(
                        "流式 1:N 声纹识别通过: user={UserId}, runnerUp={RunnerUp}, marginZ={MarginZ:F3}, purpose={Purpose}, candidate={CandidateId}, "
                        + "reason={Reason}, scoreZ={Score:F3}/th={Threshold:F3}, rawCos={RawCos:F4}, "
                        + "meanQ={MeanQ:F3}, effMs={EffMs}, linearAec={LinearAec}, halfSplit={HalfSplit}.",
                        result.MatchedUserId,
                        result.RunnerUpUserId ?? "-",
                        result.MarginZ,
                        query.Purpose,
                        query.CandidateId,
                        result.Reason,
                        result.Score,
                        result.Threshold,
                        result.RawCosineScore,
                        pool.MeanQualityQ,
                        effectiveSpeechSamples * 1000 / _policy.SampleRate,
                        pool.UsedLinearAec,
                        hasHalfSplit);
                }
            }
            else if ((result.Status == SpeakerVerificationStatus.Mismatch && result.Reason != SpeakerVerificationReason.EchoDominatedMismatch)
                || result.Reason == SpeakerVerificationReason.AmbiguousSpeakerConflict)
            {
                _recentSpeakerMatch.ClearMatch(prior.RunGeneration, query.StreamEpoch, query.CandidateEndSampleExclusive);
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

    private MultiUserScoreResult ScoreAllUsers(
        ReadOnlySpan<float> embedding,
        in SpeakerAsNormCohort.Stats testStats,
        SpeakerVerificationPurpose purpose,
        SpeakerPurposeBank primaryBankKind,
        float baseThreshold,
        float effectiveMatchThreshold,
        float indeterminateMargin,
        SpeakerCompetitorBank.BankSnapshot competitors,
        float speechSeconds,
        float meanNearEndProbability,
        bool isDoubleTalkContext)
    {
        EnrolledUserSlot? top1Slot = null;
        SpeakerWindowScore top1Score = default;
        bool hasTop1 = false;

        string? runnerUpUserId = null;
        SpeakerWindowScore runnerUpScore = default;
        bool hasRunnerUp = false;

        for (int i = 0; i < _enrolledSlots.Length; i++)
        {
            EnrolledUserSlot slot = _enrolledSlots[i];
            SpeakerWindowScore score = ScoreSingleUser(
                slot,
                embedding,
                in testStats,
                purpose,
                primaryBankKind,
                baseThreshold,
                effectiveMatchThreshold,
                indeterminateMargin,
                competitors,
                speechSeconds,
                meanNearEndProbability,
                isDoubleTalkContext);
            if (!score.IsFinite)
                continue;

            if (!hasTop1)
            {
                top1Slot = slot;
                top1Score = score;
                hasTop1 = true;
                continue;
            }

            if (IsBetterCandidate(in score, in top1Score))
            {
                if (!hasRunnerUp || IsBetterCandidate(in top1Score, in runnerUpScore))
                {
                    runnerUpUserId = top1Slot!.User.UserId;
                    runnerUpScore = top1Score;
                    hasRunnerUp = true;
                }

                top1Slot = slot;
                top1Score = score;
            }
            else if (!hasRunnerUp || IsBetterCandidate(in score, in runnerUpScore))
            {
                runnerUpUserId = slot.User.UserId;
                runnerUpScore = score;
                hasRunnerUp = true;
            }
        }

        // 被回声主导的候选不得作为非回声 Top-1 的竞争者拉低 MarginZ。
        bool effectiveHasRunnerUp = hasRunnerUp && (top1Score.IsEchoDominated || !runnerUpScore.IsEchoDominated);
        string? effectiveRunnerUpUserId = effectiveHasRunnerUp ? runnerUpUserId : null;
        float effectiveRunnerUpReported = effectiveHasRunnerUp ? runnerUpScore.Reported : float.NaN;
        float marginZ = hasTop1 && effectiveHasRunnerUp ? top1Score.Reported - effectiveRunnerUpReported : float.PositiveInfinity;
        return new MultiUserScoreResult(
            hasTop1,
            top1Slot,
            top1Slot?.User.UserId,
            top1Score,
            effectiveHasRunnerUp,
            effectiveRunnerUpUserId,
            effectiveRunnerUpReported,
            marginZ);
    }

    private SpeakerWindowScore ScoreSingleUser(
        EnrolledUserSlot slot,
        ReadOnlySpan<float> embedding,
        in SpeakerAsNormCohort.Stats testStats,
        SpeakerVerificationPurpose purpose,
        SpeakerPurposeBank primaryBankKind,
        float baseThreshold,
        float effectiveMatchThreshold,
        float indeterminateMargin,
        SpeakerCompetitorBank.BankSnapshot competitors,
        float speechSeconds,
        float meanNearEndProbability,
        bool isDoubleTalkContext)
    {
        if (!slot.Banks.TryGetValue(primaryBankKind, out SpeakerPrototypeBank? primaryBank)
            || !primaryBank.IsUsable
            || !slot.BankStats.TryGetValue(primaryBankKind, out SpeakerAsNormCohort.BankStats? primaryStats)
            || !primaryStats.IsValid)
        {
            return SpeakerWindowScore.Invalid;
        }

        ResolveSecondaryBank(slot, purpose, out SpeakerPrototypeBank? secBank, out SpeakerAsNormCohort.BankStats? secStats);
        return SpeakerScorer.ScoreAcrossBanks(
            embedding,
            in testStats,
            primaryBank,
            primaryStats,
            secBank,
            secStats,
            _asNormCohort,
            baseThreshold,
            effectiveMatchThreshold,
            indeterminateMargin,
            _policy.Scoring,
            competitors,
            speechSeconds,
            meanNearEndProbability,
            isDoubleTalkContext);
    }

    private bool HasAnyUsableBank(SpeakerPurposeBank primaryBankKind)
    {
        for (int i = 0; i < _enrolledSlots.Length; i++)
        {
            EnrolledUserSlot slot = _enrolledSlots[i];
            if (slot.Banks.TryGetValue(primaryBankKind, out SpeakerPrototypeBank? bank)
                && bank.IsUsable
                && slot.BankStats.TryGetValue(primaryBankKind, out SpeakerAsNormCohort.BankStats? stats)
                && stats.IsValid)
            {
                return true;
            }
        }

        return false;
    }

    private static bool IsBetterCandidate(in SpeakerWindowScore candidate, in SpeakerWindowScore currentBest)
    {
        if (currentBest.IsEchoDominated && !candidate.IsEchoDominated)
            return true;
        if (!currentBest.IsEchoDominated && candidate.IsEchoDominated)
            return false;
        return candidate.Reported > currentBest.Reported;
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

    private static void ResolveSecondaryBank(
        EnrolledUserSlot slot,
        SpeakerVerificationPurpose purpose,
        out SpeakerPrototypeBank? secondaryBank,
        out SpeakerAsNormCohort.BankStats? secondaryStats)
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
            && slot.Banks.TryGetValue(kind, out SpeakerPrototypeBank? bank)
            && bank.IsUsable
            && slot.BankStats.TryGetValue(kind, out SpeakerAsNormCohort.BankStats? stats)
            && stats.IsValid)
        {
            secondaryBank = bank;
            secondaryStats = stats;
        }
    }

    private static float ComputeEffectiveMatchThreshold(
        float baseThreshold,
        float speechSeconds,
        bool hasRecentSpeakerPrior,
        bool isDoubleTalkContext,
        bool hasActiveCompetitors,
        SpeakerDecisionPolicy.ScoringPolicy scoring)
    {
        if (!hasRecentSpeakerPrior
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

    private static float[] CreateNormalizedConditioningEmbedding(float[]? source)
    {
        if (source is not { Length: > 0 })
            return [];
        var copy = new float[source.Length];
        source.CopyTo(copy, 0);
        return SpeakerEmbeddingMath.TryNormalizeInPlace(copy) ? copy : [];
    }

    private sealed record EnrolledUserSlot(
        AssistantUserProfile User,
        IReadOnlyDictionary<SpeakerPurposeBank, SpeakerPrototypeBank> Banks,
        IReadOnlyDictionary<SpeakerPurposeBank, SpeakerAsNormCohort.BankStats> BankStats,
        float[] ConditioningEmbedding);

    private readonly record struct MultiUserScoreResult(
        bool HasTop1,
        EnrolledUserSlot? Top1Slot,
        string? Top1UserId,
        SpeakerWindowScore Top1Score,
        bool HasRunnerUp,
        string? RunnerUpUserId,
        float RunnerUpScore,
        float MarginZ);
}