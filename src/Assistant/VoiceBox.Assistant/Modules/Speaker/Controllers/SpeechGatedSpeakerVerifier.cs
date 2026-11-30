using Microsoft.Extensions.Logging;
using System.Diagnostics;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.Speaker.Buffering;
using VoiceBox.Assistant.Modules.Speaker.Contracts;
using VoiceBox.Assistant.Modules.Speaker.Diagnostics;
using VoiceBox.Assistant.Modules.Speaker.Evidence;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;
using VoiceBox.Assistant.Modules.Speaker.State;
using VoiceBox.Core.Services.SpeakerService;

namespace VoiceBox.Assistant.Modules.Speaker.Controllers;

/// <summary>
/// Online owner verifier imperative shell. Owns lifecycle, identity-frame ingress, online TTS
/// competitor tracking, waiter coordination, and fixed-stage query orchestration (read evidence ->
/// pure decision policy -> bounded schedule/re-read -> prior update &amp; diagnostics). Never blocks
/// on model execution.
/// </summary>
internal sealed class SpeechGatedSpeakerVerifier : ISpeakerEvidenceProvider, IDisposable
{
    private const int MaxAlreadyKnownRereadAttempts = 3;

    private readonly SpeakerVerificationPolicy _policy;
    private readonly ILogger _logger;
    private readonly SpeakerAudioTimelineBuffer _timeline;
    private readonly SpeakerEvidenceCache _cache;
    private readonly SpeakerInferenceScheduler _scheduler;
    private readonly SpeakerSpeechPrefetchGate _prefetch;
    private readonly SpeakerVerificationDiagnostics _diagnostics;
    private readonly RecentOwnerMatchState _recentOwnerMatch;
    private readonly SpeakerCompetitorBank _competitors;
    private readonly SpeakerCompetitorTracker _competitorTracker;
    private readonly SpeakerEvidenceReader _reader;
    private readonly SpeakerDecisionPolicy _decisionPolicy;
    private long _nextCandidateId;
    private long _lastTrimStart = long.MinValue;
    private long _lastTrimEpoch;
    private volatile bool _playbackActive;
    private int _disposed;

    public SpeechGatedSpeakerVerifier(
        ISpeakerService speaker,
        SpeakerVerificationPolicy policy,
        OwnerSpeakerProfileVariant variant,
        ILogger logger,
        SpeakerCohort? cohort = null)
    {
        ArgumentNullException.ThrowIfNull(speaker);
        _policy = policy ?? throw new ArgumentNullException(nameof(policy));
        ArgumentNullException.ThrowIfNull(variant);
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
        _diagnostics = new SpeakerVerificationDiagnostics(logger);
        Dictionary<SpeakerPurposeBank, SpeakerPrototypeBank> banks = variant.Banks
            .Where(static pair => pair.Value.IsUsable)
            .ToDictionary(static pair => pair.Key, static pair => pair.Value);
        Dictionary<SpeakerPurposeBank, SpeakerBankCohortStats> bankCohortStats = banks.ToDictionary(
            static pair => pair.Key,
            pair => cohort is { IsUsable: true } ? cohort.PrecomputeBankStats(pair.Value) : SpeakerBankCohortStats.Empty);
        _timeline = new SpeakerAudioTimelineBuffer(checked((int)Math.Max(policy.RetentionSamples, policy.WindowSamples * 2L)), policy.SampleRate, _diagnostics);
        _cache = new SpeakerEvidenceCache();
        var quality = new SpeakerWindowQualityEvaluator(policy.MinFrameRms, policy.SampleRate);
        var windows = new SpeakerEvidenceWindowSelector(policy);
        _competitors = new SpeakerCompetitorBank(policy.Scoring.MaxCompetitorPrototypes);
        _competitorTracker = new SpeakerCompetitorTracker(
            policy.SampleRate,
            policy.WindowSamples,
            policy.Scoring.RenderActiveRms,
            policy.Scoring.MaxCompetitorPrototypes);
        _scheduler = new SpeakerInferenceScheduler(
            speaker,
            _timeline,
            _cache,
            quality,
            banks,
            policy,
            _competitors,
            cohort,
            bankCohortStats,
            policy.InferenceQueueCapacity,
            logger,
            _diagnostics);
        _prefetch = new SpeakerSpeechPrefetchGate(_timeline, windows, quality, _scheduler, policy.PrefetchMaxWindows, hangoverSamples: policy.HopSamples * 2);
        _recentOwnerMatch = new RecentOwnerMatchState();
        _reader = new SpeakerEvidenceReader(
            policy,
            banks,
            _timeline,
            _cache,
            windows,
            _scheduler,
            _recentOwnerMatch,
            _competitors,
            cohort,
            bankCohortStats,
            _diagnostics,
            new WakeupSpeechWindowSelectionStrategy(),
            new RecentSpeechWindowSelectionStrategy());
        _decisionPolicy = new SpeakerDecisionPolicy();
    }

    public Task EvidenceChanged => _cache.UpdateSignal;

    public SpeakerVerificationPolicy Policy => _policy;

    public SpeakerEvidenceCache Cache => _cache;

    public SpeakerInferenceScheduler Scheduler => _scheduler;

    public SpeakerSpeechPrefetchGate Prefetch => _prefetch;

    public SpeakerVerificationDiagnostics Diagnostics => _diagnostics;

    public SpeakerCompetitorBank Competitors => _competitors;

    public void Start()
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        _timeline.Clear();
        _cache.Clear();
        _prefetch.Reset();
        _recentOwnerMatch.ResetForStart();
        _competitors.Reset();
        _competitorTracker.Reset();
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
    }

    /// <summary>Identity frame from the duplex dispatch thread: copy, track render competitor, trim, run energy gate.</summary>
    public void OnSpeakerCapture(in SpeakerCaptureFrame frame)
    {
        if (Volatile.Read(ref _disposed) != 0 || !_scheduler.IsStarted)
            return;

        if (!_timeline.Append(in frame))
            return;

        if (!frame.RenderAudio.IsEmpty)
            _competitorTracker.ObserveRender(frame.SourceRange.StreamEpoch, frame.RenderAudio.Span, frame.RenderRms, _playbackActive, _scheduler);

        if (_timeline.TryGetBounds(out long epoch, out _, out long retainedStart, out _))
        {
            if (epoch != _lastTrimEpoch)
                _recentOwnerMatch.ObserveStreamEpoch(epoch);
            if (epoch != _lastTrimEpoch || _lastTrimStart == long.MinValue || retainedStart - _lastTrimStart >= _policy.HopSamples)
            {
                _lastTrimEpoch = epoch;
                _lastTrimStart = retainedStart;
                _cache.Trim(epoch, retainedStart);
            }
        }

        _prefetch.Observe(in frame);
        _cache.NotifyAudioAvailable();
    }

    /// <summary>Records per-hop DTD near-end/echo quality onto the identity timeline without allocating.</summary>
    public void ObserveNearEndQuality(in SpeakerNearEndFrameQuality quality)
    {
        if (Volatile.Read(ref _disposed) != 0 || !_scheduler.IsStarted)
            return;
        _timeline.RecordNearEndQuality(in quality);
    }

    public SpeakerCandidateId NewCandidateId() => new(Interlocked.Increment(ref _nextCandidateId));

    public TimeSpan GetInferenceTimeout(SpeakerVerificationPurpose purpose) => _policy.Get(purpose).InferenceTimeout;

    public void Cancel(SpeakerCandidateId candidateId)
    {
        _scheduler.Cancel(candidateId);
        _diagnostics.Forget(candidateId);
    }

    public void SetPlaybackActive(bool active)
    {
        _playbackActive = active;
        _prefetch.PrefetchPriority = active && _policy.Get(SpeakerVerificationPurpose.BargeInCommand).Enabled
            ? SpeakerInferencePriority.BargeInPrefetch
            : SpeakerInferencePriority.WakeupPrefetch;
    }

    public SpeakerVerificationResult Evaluate(in SpeakerEvidenceQuery query)
    {
        _diagnostics.RecordQuery();
        SpeakerVerificationResult result = EvaluateCore(in query);
        _diagnostics.RecordResult(result.Status, result.Reason);
        _diagnostics.ObserveDecision(in query, in result);
        return result;
    }

    private SpeakerVerificationResult EvaluateCore(in SpeakerEvidenceQuery query)
    {
        SpeakerPurposePolicy policy = _policy.Get(query.Purpose);
        if (!policy.Enabled || Volatile.Read(ref _disposed) != 0 || !_scheduler.IsStarted)
            return SpeakerVerificationResult.Unavailable(policy.Threshold, in query, SpeakerVerificationReason.NotReady, policy.RequiredMatches);

        SpeakerEvidenceReadSnapshot read = default;
        SpeakerEvaluationDecision decision = default;
        for (int attempt = 0; attempt < MaxAlreadyKnownRereadAttempts; attempt++)
        {
            read = _reader.Read(in query, recordCacheDiagnostics: attempt == 0);
            SpeakerCandidateProgress progress = read.Progress;
            SpeakerEvidenceSummary summary = read.Summary;
            decision = _decisionPolicy.Decide(
                in progress,
                in summary,
                read.PurposePolicy,
                read.CompletionMode,
                _policy.PrefixHighConfidenceEnabled,
                read.FailureReason);
            if (decision.Kind != SpeakerEvaluationDecisionKind.NeedsInference || decision.IsExistingCandidateJob)
                break;

            var job = new SpeakerInferenceJob(
                query.StreamEpoch,
                decision.PendingWindow.StartSample,
                decision.PendingWindow.EndSampleExclusive,
                CandidatePriority(query.Purpose),
                query.CandidateId,
                IsPrefetch: false,
                Mode: decision.RequestedMode);
            SpeakerScheduleReceipt receipt = _scheduler.TrySchedule(in job);
            if (receipt.Result == SpeakerScheduleResult.AlreadyKnown && !receipt.HasPendingWindow && attempt + 1 < MaxAlreadyKnownRereadAttempts)
                continue;

            decision = _decisionPolicy.ResolveScheduleReceipt(in progress, in summary, read.PurposePolicy, read.CompletionMode, in receipt);
            break;
        }

        return AssembleResult(in query, in read, in decision);
    }

    public async Task<SpeakerVerificationResult> WaitForDecisionAsync(
        SpeakerEvidenceQuery query,
        TimeSpan timeout,
        CancellationToken cancellationToken = default)
    {
        if (timeout < TimeSpan.Zero)
            throw new ArgumentOutOfRangeException(nameof(timeout));

        long startedAt = Stopwatch.GetTimestamp();
        while (true)
        {
            Task update = _cache.UpdateSignal;
            SpeakerVerificationResult result = Evaluate(in query);
            if (result.IsFinal)
                return result;

            TimeSpan remaining = timeout - Stopwatch.GetElapsedTime(startedAt);
            if (remaining <= TimeSpan.Zero)
                return ObserveInferenceTimeout(in query, in result);

            try
            {
                await update.WaitAsync(remaining, cancellationToken).ConfigureAwait(false);
            }
            catch (TimeoutException)
            {
                return ObserveInferenceTimeout(in query, in result);
            }
        }
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;
        _recentOwnerMatch.ResetForStop();
        _scheduler.Dispose();
    }

    private SpeakerVerificationResult AssembleResult(in SpeakerEvidenceQuery query, in SpeakerEvidenceReadSnapshot read, in SpeakerEvaluationDecision decision)
    {
        SpeakerPurposePolicy policy = read.PurposePolicy;
        SpeakerCandidateProgress progress = read.Progress;
        SpeakerEvidenceSummary summary = read.Summary;

        if (decision.Kind != SpeakerEvaluationDecisionKind.Final)
        {
            return SpeakerVerificationResult.Pending(
                policy.Threshold,
                in query,
                decision.Reason,
                summary.ObservedWindows,
                summary.MatchedWindows,
                policy.RequiredMatches,
                summary.AmbiguousWindows,
                summary.RejectedWindows,
                summary.InvalidWindows,
                progress.RequiredEvidenceEnd,
                summary.MissingWindows,
                summary.LatestEvaluatedWindowStartSample) with
            {
                Score = summary.BestScore,
                CentroidScore = summary.BestWindowScore.CentroidScore,
                BestPrototypeScore = summary.BestWindowScore.BestPrototypeScore,
                Top2MeanScore = summary.BestWindowScore.Top2MeanScore,
                PendingWindowStartSample = decision.PendingWindow.StartSample,
                PendingWindowEndSampleExclusive = decision.PendingWindow.EndSampleExclusive,
                LogLikelihoodRatio = summary.CumulativeLlr,
                CompetitorScore = summary.BestWindowScore.CompetitorScore,
                OrthogonalOwnerScore = summary.BestWindowScore.OrthogonalOwnerScore,
                CohortNormalizedScore = summary.BestWindowScore.CohortNormalizedScore,
            };
        }

        switch (decision.Status)
        {
            case SpeakerVerificationStatus.Match:
                return AssembleMatch(in query, in read, in decision);

            case SpeakerVerificationStatus.Mismatch:
                {
                    long evidenceStart = decision.SupportingRange.IsValid ? decision.SupportingRange.StartSample : query.CandidateStartSample;
                    long evidenceEnd = decision.SupportingRange.IsValid ? decision.SupportingRange.EndSampleExclusive : query.CandidateEndSampleExclusive;
                    return new SpeakerVerificationResult(
                        SpeakerVerificationStatus.Mismatch,
                        decision.Score,
                        policy.Threshold,
                        query.StreamEpoch,
                        evidenceStart,
                        evidenceEnd,
                        decision.Reason,
                        summary.ObservedWindows,
                        summary.MatchedWindows,
                        decision.RequiredMatches,
                        false,
                        summary.AmbiguousWindows,
                        summary.RejectedWindows,
                        summary.InvalidWindows,
                        false,
                        false,
                        progress.RequiredEvidenceEnd,
                        decision.ReportedScore.CentroidScore,
                        decision.ReportedScore.BestPrototypeScore,
                        decision.ReportedScore.Top2MeanScore,
                        query.CandidateId,
                        MissingWindows: summary.MissingWindows,
                        LatestEvaluatedWindowStartSample: summary.LatestEvaluatedWindowStartSample,
                        LogLikelihoodRatio: decision.ReportedScore.LogLikelihoodRatio,
                        CompetitorScore: decision.ReportedScore.CompetitorScore,
                        OrthogonalOwnerScore: decision.ReportedScore.OrthogonalOwnerScore,
                        CohortNormalizedScore: decision.ReportedScore.CohortNormalizedScore);
                }

            case SpeakerVerificationStatus.InsufficientEvidence:
                return SpeakerVerificationResult.InsufficientEvidence(
                    policy.Threshold,
                    in query,
                    decision.Reason,
                    summary.ObservedWindows,
                    summary.MatchedWindows,
                    decision.RequiredMatches,
                    summary.AmbiguousWindows,
                    summary.RejectedWindows,
                    summary.InvalidWindows,
                    progress.RequiredEvidenceEnd,
                    summary.MissingWindows,
                    decision.Score,
                    decision.ReportedScore.CentroidScore,
                    decision.ReportedScore.BestPrototypeScore,
                    decision.ReportedScore.Top2MeanScore,
                    summary.LatestEvaluatedWindowStartSample) with
                {
                    LogLikelihoodRatio = summary.CumulativeLlr,
                    CompetitorScore = decision.ReportedScore.CompetitorScore,
                    OrthogonalOwnerScore = decision.ReportedScore.OrthogonalOwnerScore,
                    CohortNormalizedScore = decision.ReportedScore.CohortNormalizedScore,
                };

            default:
                return SpeakerVerificationResult.Unavailable(
                    policy.Threshold,
                    in query,
                    decision.Reason,
                    decision.RequiredMatches,
                    summary.InvalidWindows,
                    summary.MissingWindows,
                    progress.RequiredEvidenceEnd,
                    summary.LatestEvaluatedWindowStartSample);
        }
    }

    private SpeakerVerificationResult AssembleMatch(in SpeakerEvidenceQuery query, in SpeakerEvidenceReadSnapshot read, in SpeakerEvaluationDecision decision)
    {
        SpeakerPurposePolicy policy = read.PurposePolicy;
        SpeakerCandidateProgress progress = read.Progress;
        SpeakerEvidenceSummary summary = read.Summary;
        long evidenceStart = decision.SupportingRange.IsValid ? decision.SupportingRange.StartSample : query.CandidateStartSample;
        long evidenceEnd = decision.SupportingRange.IsValid ? decision.SupportingRange.EndSampleExclusive : query.CandidateEndSampleExclusive;
        long priorEnd = decision.PriorEvidenceEnd > 0 ? decision.PriorEvidenceEnd : evidenceEnd;

        _recentOwnerMatch.TryRecordMatch(read.PriorRunGeneration, query.StreamEpoch, priorEnd);

        _logger.LogTrace(
            "本人说话人验证通过: purpose={Purpose}, candidate={CandidateId}, reason={Reason}, score={Score:F4} " +
            "(centroid={Centroid:F4}, best={Best:F4}, top2={Top2:F4}, llr={Llr:F2}, tts={Tts:F3}, ortho={Ortho:F3}, cohortZ={CohortZ:F2}), " +
            "observed={Observed}, matched={Matched}/{Required}, ambiguous={Ambiguous}, rejected={Rejected}, invalid={Invalid}, missing={Missing}, " +
            "epoch={Epoch}, evidence=[{Start},{End}).",
            query.Purpose,
            query.CandidateId,
            decision.Reason,
            decision.Score,
            decision.ReportedScore.CentroidScore,
            decision.ReportedScore.BestPrototypeScore,
            decision.ReportedScore.Top2MeanScore,
            decision.ReportedScore.LogLikelihoodRatio,
            decision.ReportedScore.CompetitorScore,
            decision.ReportedScore.OrthogonalOwnerScore,
            decision.ReportedScore.CohortNormalizedScore,
            summary.ObservedWindows,
            summary.MatchedWindows,
            decision.RequiredMatches,
            summary.AmbiguousWindows,
            summary.RejectedWindows,
            summary.InvalidWindows,
            summary.MissingWindows,
            query.StreamEpoch,
            evidenceStart,
            evidenceEnd);

        return new SpeakerVerificationResult(
            SpeakerVerificationStatus.Match,
            decision.Score,
            policy.Threshold,
            query.StreamEpoch,
            evidenceStart,
            evidenceEnd,
            decision.Reason,
            summary.ObservedWindows,
            summary.MatchedWindows,
            decision.RequiredMatches,
            decision.HighConfidenceMatch,
            summary.AmbiguousWindows,
            summary.RejectedWindows,
            summary.InvalidWindows,
            decision.UsedStrongUpstreamEvidence,
            decision.UsedRecentOwnerPrior,
            progress.RequiredEvidenceEnd,
            decision.ReportedScore.CentroidScore,
            decision.ReportedScore.BestPrototypeScore,
            decision.ReportedScore.Top2MeanScore,
            query.CandidateId,
            MissingWindows: summary.MissingWindows,
            LatestEvaluatedWindowStartSample: summary.LatestEvaluatedWindowStartSample,
            LogLikelihoodRatio: decision.ReportedScore.LogLikelihoodRatio,
            CompetitorScore: decision.ReportedScore.CompetitorScore,
            OrthogonalOwnerScore: decision.ReportedScore.OrthogonalOwnerScore,
            CohortNormalizedScore: decision.ReportedScore.CohortNormalizedScore);
    }

    private SpeakerVerificationResult ObserveInferenceTimeout(in SpeakerEvidenceQuery query, in SpeakerVerificationResult pending)
    {
        SpeakerVerificationResult result = pending.WithInferenceTimeout();
        _diagnostics.RecordResult(result.Status, result.Reason);
        _diagnostics.ObserveDecision(in query, in result);
        return result;
    }

    private static SpeakerInferencePriority CandidatePriority(SpeakerVerificationPurpose purpose)
        => purpose switch
        {
            SpeakerVerificationPurpose.BargeInCommand => SpeakerInferencePriority.BargeInCommandCandidate,
            SpeakerVerificationPurpose.Wakeup => SpeakerInferencePriority.WakeupCandidate,
            _ => SpeakerInferencePriority.SingleTalk,
        };
}
