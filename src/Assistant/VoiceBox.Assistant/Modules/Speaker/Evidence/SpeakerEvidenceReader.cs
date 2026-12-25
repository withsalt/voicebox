using System.Buffers;
using VoiceBox.Assistant.Modules.Speaker.Buffering;
using VoiceBox.Assistant.Modules.Speaker.Diagnostics;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;
using VoiceBox.Assistant.Modules.Speaker.State;

namespace VoiceBox.Assistant.Modules.Speaker.Evidence;

/// <summary>
/// Reads and validates timeline, compacted speech/near-end metrics, embedding cache, single-point
/// lazy dual-bank/competitor/session-adapted scoring, multi-window quality-weighted embedding fusion,
/// prior, and active-job facts for one evaluation pass without submitting inference or holding <c>ISpeakerService</c>.
/// </summary>
internal sealed class SpeakerEvidenceReader
{
    private const float MaxSessionAdaptationBoost = 0.04f;
    private const float MinSessionAdaptationSpeechSeconds = 0.45f;

    private readonly SpeakerVerificationPolicy _policy;
    private readonly IReadOnlyDictionary<SpeakerPurposeBank, SpeakerPrototypeBank> _banks;
    private readonly SpeakerAudioTimelineBuffer _timeline;
    private readonly SpeakerEvidenceCache _cache;
    private readonly SpeakerEvidenceWindowSelector _windows;
    private readonly SpeakerInferenceScheduler _scheduler;
    private readonly RecentOwnerMatchState _recentOwnerMatch;
    private readonly SpeakerCompetitorBank _competitors;
    private readonly SessionOwnerPrototypeBank? _sessionOwner;
    private readonly SpeakerVerificationDiagnostics _diagnostics;
    private readonly SpeakerAsNormCohort? _asNormCohort;
    private readonly IReadOnlyDictionary<SpeakerPurposeBank, SpeakerAsNormBankStats>? _asNormBankStats;
    private readonly object _fusedCohortLock = new();
    private long _fusedCohortEpoch;
    private int _fusedCohortCount;
    private long _fusedCohortMinStart;
    private long _fusedCohortMaxEnd;
    private float[]? _fusedCohortVector;
    private SpeakerAsNormStats _fusedCohortStats;

    public SpeakerEvidenceReader(
        SpeakerVerificationPolicy policy,
        IReadOnlyDictionary<SpeakerPurposeBank, SpeakerPrototypeBank> banks,
        SpeakerAudioTimelineBuffer timeline,
        SpeakerEvidenceCache cache,
        SpeakerEvidenceWindowSelector windows,
        SpeakerInferenceScheduler scheduler,
        RecentOwnerMatchState recentOwnerMatch,
        SpeakerCompetitorBank competitors,
        SpeakerVerificationDiagnostics diagnostics,
        SessionOwnerPrototypeBank? sessionOwner = null,
        SpeakerAsNormCohort? asNormCohort = null,
        IReadOnlyDictionary<SpeakerPurposeBank, SpeakerAsNormBankStats>? asNormBankStats = null)
    {
        _policy = policy ?? throw new ArgumentNullException(nameof(policy));
        _banks = banks ?? throw new ArgumentNullException(nameof(banks));
        _timeline = timeline ?? throw new ArgumentNullException(nameof(timeline));
        _cache = cache ?? throw new ArgumentNullException(nameof(cache));
        _windows = windows ?? throw new ArgumentNullException(nameof(windows));
        _scheduler = scheduler ?? throw new ArgumentNullException(nameof(scheduler));
        _recentOwnerMatch = recentOwnerMatch ?? throw new ArgumentNullException(nameof(recentOwnerMatch));
        _competitors = competitors ?? throw new ArgumentNullException(nameof(competitors));
        _diagnostics = diagnostics ?? throw new ArgumentNullException(nameof(diagnostics));
        _sessionOwner = sessionOwner;
        _asNormCohort = asNormCohort;
        _asNormBankStats = asNormBankStats;
    }

    public SpeakerEvidenceReadSnapshot Read(in SpeakerEvidenceQuery query, bool recordCacheDiagnostics)
    {
        SpeakerPurposePolicy confirmation = _policy.Confirmation;
        SpeakerPurposeCompletionMode completionMode = ResolveCompletionMode(query.Purpose);
        SpeakerPurposeBank bankKind = SpeakerVerificationPolicy.GetBank(query.Purpose);

        if (!_policy.IsEnabled(query.Purpose))
            return Failed(confirmation, completionMode, SpeakerVerificationReason.NotReady);
        if (!_banks.TryGetValue(bankKind, out SpeakerPrototypeBank? bank) || bank is null || !bank.IsUsable)
            return Failed(confirmation, completionMode, SpeakerVerificationReason.MissingPurposeBank);
        if (query.CandidateEndSampleExclusive <= query.CandidateStartSample)
            return Failed(confirmation, completionMode, SpeakerVerificationReason.CandidateRangeInvalid);
        if (query.HasFocusInterval && (query.FocusStartSample < query.CandidateStartSample || query.FocusEndSampleExclusive > query.CandidateEndSampleExclusive))
            return Failed(confirmation, completionMode, SpeakerVerificationReason.CandidateRangeInvalid);
        if (!_timeline.TryGetBounds(out long epoch, out long segmentStart, out long retainedStart, out long retainedEnd))
            return Failed(confirmation, completionMode, SpeakerVerificationReason.NotReady);

        RecentOwnerMatchSnapshot prior = _recentOwnerMatch.CaptureSnapshot(epoch);
        if (query.StreamEpoch != epoch)
            return Failed(confirmation, completionMode, SpeakerVerificationReason.StreamEpochMismatch);
        if (query.CandidateStartSample < retainedStart)
            return Failed(confirmation, completionMode, SpeakerVerificationReason.AudioExpired);
        if (query.CandidateStartSample < segmentStart)
            return Failed(confirmation, completionMode, SpeakerVerificationReason.TimelineGap);

        long availableEnd = Math.Min(query.CandidateEndSampleExclusive, retainedEnd);
        bool ringCaughtUp = retainedEnd >= query.CandidateEndSampleExclusive;
        bool candidateExhausted = query.InputComplete && ringCaughtUp;
        bool useNearEndMask = query.Purpose == SpeakerVerificationPurpose.BargeInCommand;
        SpeakerInferenceMode rawWindowMode = useNearEndMask && _timeline.HasLinearAecStream(query.StreamEpoch)
            ? SpeakerInferenceMode.RawLinearAec
            : SpeakerInferenceMode.RawWindow;
        bool hasRecentOwnerPrior = prior.AppliesTo(in query, confirmation);
        SpeakerPrototypeBank? secondaryBank = ResolveSecondaryBank(query.Purpose);

        SpeakerCompactedSpeechMetrics speechMetrics = default;
        if (availableEnd > query.CandidateStartSample &&
            !_timeline.TryMeasureCompactedSpeech(
                query.StreamEpoch,
                query.CandidateStartSample,
                availableEnd,
                _policy.MinFrameRms,
                useNearEndMask,
                _policy.Scoring.NearEndMaskMinProbability,
                _policy.Scoring.RenderActiveRms,
                out speechMetrics,
                out SpeakerTimelineFailure speechFailure))
        {
            return Failed(confirmation, completionMode, SpeakerInferenceScheduler.MapTimelineFailure(speechFailure));
        }

        int speechSamples = speechMetrics.CompactedSpeechSamples;
        SpeakerWindowGeometry geometry = _windows.ComputeGeometry(
            in query,
            confirmation.WindowCount,
            segmentStart,
            retainedEnd,
            useFocusForRequiredEvidenceEnd: query.Purpose == SpeakerVerificationPurpose.Wakeup);
        int slotCapacity = Math.Max(1, confirmation.WindowCount);
        SpeakerEvidenceWindowSelector.SelectedWindow[] rentedSelected = ArrayPool<SpeakerEvidenceWindowSelector.SelectedWindow>.Shared.Rent(slotCapacity);
        SpeakerEvidenceSummary summary;
        int selectedCount;
        float[]? bestCleanOwnerEmbedding;
        SpeakerAsNormShadowSummary shadowAsNorm;
        try
        {
            Span<SpeakerEvidenceWindowSelector.SelectedWindow> selectedWindows = rentedSelected.AsSpan(0, slotCapacity);
            selectedCount = _windows.SelectWindows(
                in query,
                confirmation.WindowCount,
                in geometry,
                _timeline,
                _cache,
                selectedWindows,
                out int skippedIneligible,
                out long latestEvaluatedWindowStart,
                rawWindowMode);

            SpeakerCompetitorSnapshot competitors = _competitors.Snapshot;
            summary = SummarizeEvidence(
                in query,
                confirmation,
                bankKind,
                bank,
                secondaryBank,
                competitors,
                completionMode,
                selectedWindows.Slice(0, selectedCount),
                skippedIneligible,
                latestEvaluatedWindowStart,
                availableEnd,
                candidateExhausted,
                useNearEndMask,
                rawWindowMode,
                hasRecentOwnerPrior,
                in speechMetrics,
                recordCacheDiagnostics,
                out bestCleanOwnerEmbedding,
                out shadowAsNorm);
        }
        finally
        {
            ArrayPool<SpeakerEvidenceWindowSelector.SelectedWindow>.Shared.Return(rentedSelected, clearArray: true);
        }
        _scheduler.TryGetPendingWindow(query.CandidateId, out SpeakerSampleRange activeCandidateJob);

        int fullCoverageSpeech = checked((int)Math.Min(
            _policy.Scoring.MaxEvaluationWindowSamples,
            _policy.WindowSamples + (long)Math.Max(0, confirmation.RequiredMatches - 1) * _policy.HopSamples));
        var progress = new SpeakerCandidateProgress(
            query.InputComplete,
            ringCaughtUp,
            speechSamples,
            speechSamples >= confirmation.MinimumSpeechSamples,
            selectedCount,
            confirmation.WindowCount,
            geometry.RequiredEvidenceEnd,
            query.HasFocusInterval,
            query.StrongUpstreamEvidence,
            hasRecentOwnerPrior,
            activeCandidateJob,
            fullCoverageSpeech);
        return new SpeakerEvidenceReadSnapshot(
            confirmation,
            completionMode,
            SpeakerVerificationReason.None,
            prior.RunGeneration,
            progress,
            summary,
            bestCleanOwnerEmbedding,
            shadowAsNorm,
            rawWindowMode);
    }

    internal static SpeakerPurposeCompletionMode ResolveCompletionMode(SpeakerVerificationPurpose purpose)
        => purpose switch
        {
            SpeakerVerificationPurpose.Wakeup => SpeakerPurposeCompletionMode.FixedCandidate,
            SpeakerVerificationPurpose.BargeInCommand => SpeakerPurposeCompletionMode.SlidingRealtime,
            SpeakerVerificationPurpose.SingleTalk => SpeakerPurposeCompletionMode.SlidingDeferred,
            _ => throw new ArgumentOutOfRangeException(nameof(purpose), purpose, null),
        };

    private SpeakerPrototypeBank? ResolveSecondaryBank(SpeakerVerificationPurpose purpose)
    {
        SpeakerPurposeBank? secondaryKind = purpose switch
        {
            SpeakerVerificationPurpose.BargeInCommand => SpeakerPurposeBank.CleanNearEnd,
            SpeakerVerificationPurpose.Wakeup => SpeakerPurposeBank.WakeupPhrase,
            _ => null,
        };
        if (secondaryKind is { } kind && _banks.TryGetValue(kind, out SpeakerPrototypeBank? secondary) && secondary.IsUsable)
            return secondary;
        return null;
    }

    private SpeakerEvidenceSummary SummarizeEvidence(
        in SpeakerEvidenceQuery query,
        SpeakerPurposePolicy policy,
        SpeakerPurposeBank bankKind,
        SpeakerPrototypeBank bank,
        SpeakerPrototypeBank? secondaryBank,
        SpeakerCompetitorSnapshot competitors,
        SpeakerPurposeCompletionMode completionMode,
        ReadOnlySpan<SpeakerEvidenceWindowSelector.SelectedWindow> selectedWindows,
        int skippedIneligible,
        long latestEvaluatedWindowStart,
        long availableEnd,
        bool candidateExhausted,
        bool useNearEndMask,
        SpeakerInferenceMode rawWindowMode,
        bool hasRecentOwnerPrior,
        in SpeakerCompactedSpeechMetrics speechMetrics,
        bool recordCacheDiagnostics,
        out float[]? bestCleanOwnerEmbedding,
        out SpeakerAsNormShadowSummary shadowAsNorm)
    {
        bestCleanOwnerEmbedding = null;
        shadowAsNorm = SpeakerAsNormShadowSummary.Empty;
        float bestCleanOwnerScore = float.NegativeInfinity;
        SpeakerAsNormBankStats? shadowBankStats = query.Purpose == SpeakerVerificationPurpose.SingleTalk
            && _asNormCohort is not null
            && _asNormBankStats is not null
            && _asNormBankStats.TryGetValue(bankKind, out SpeakerAsNormBankStats? resolvedBankStats)
            && resolvedBankStats.IsValid
            ? resolvedBankStats
            : null;
        bool hasShadowScore = false;
        SpeakerAsNormWindowScore bestShadowScore = default;
        bool shadowEarlyCleared = false;
        bool shadowFinalCleared = false;
        bool shadowEchoBlocked = false;

        int matched = 0, rejected = 0, ambiguous = 0, missing = 0, ineligible = skippedIneligible, failed = 0;
        bool hasBestScore = false;
        SpeakerWindowScore bestWindowScore = default;
        bool hasLatestScored = false;
        bool latestScoredMatched = false;
        bool latestScoredHighConfidence = false;
        bool latestScoredEchoDominated = false;
        bool hasEchoDominated = false;
        SpeakerSampleRange latestScoredRange = SpeakerSampleRange.Empty;
        SpeakerWindowScore latestScoredScore = default;
        SpeakerSampleRange firstMatchedRange = SpeakerSampleRange.Empty;
        SpeakerSampleRange latestMatchedRange = SpeakerSampleRange.Empty;
        SpeakerSampleRange firstRejectedRange = SpeakerSampleRange.Empty;
        SpeakerSampleRange latestRejectedRange = SpeakerSampleRange.Empty;
        SpeakerSampleRange nextMissingWindow = SpeakerSampleRange.Empty;
        SpeakerVerificationReason latestFailure = SpeakerVerificationReason.None;

        float[]?[]? rentedFusedEmbeddings = selectedWindows.Length >= 2 ? ArrayPool<float[]?>.Shared.Rent(selectedWindows.Length) : null;
        Span<float> fusedWeights = stackalloc float[Math.Max(1, selectedWindows.Length)];
        int fusedCount = 0;
        double fusedNearEndSum = 0;
        int fusedNearEndCount = 0;
        bool fusedDoubleTalk = bankKind == SpeakerPurposeBank.DoubleTalkNearEnd;
        long fusedMinStart = long.MaxValue;
        long fusedMaxEnd = long.MinValue;
        float overlapRatio = Math.Clamp(_policy.HopSamples / (float)Math.Max(1, _policy.WindowSamples), 0.2f, 1f);
        float windowLlrSum = 0f;
        int scoredWindowOrdinal = 0;

        bool hasFusedScore = false;
        SpeakerWindowScore fusedScore = default;
        bool fusedIsMatch = false;
        bool fusedIsHighConfidence = false;
        try
        {
            for (int i = 0; i < selectedWindows.Length; i++)
            {
                SpeakerEvidenceWindowSelector.SelectedWindow selected = selectedWindows[i];
                SpeakerSampleRange range = selected.Range;
                if (!selected.HasCachedEvidence || selected.CachedEvidence is not { } evidence)
                {
                    if (recordCacheDiagnostics)
                        _diagnostics.RecordCacheMiss();
                    missing++;
                    if (!nextMissingWindow.IsValid)
                        nextMissingWindow = range;
                    continue;
                }

                if (recordCacheDiagnostics)
                    _diagnostics.RecordCacheHit();

                switch (evidence.Kind)
                {
                    case SpeakerWindowEvidenceKind.Scored
                        when TryScoreEvidence(
                            evidence,
                            bankKind,
                            bank,
                            secondaryBank,
                            policy,
                            competitors,
                            hasRecentOwnerPrior,
                            out SpeakerWindowScore score,
                            out float effectiveMatchThreshold,
                            out float speechSeconds):
                        hasLatestScored = true;
                        latestScoredRange = range;
                        latestScoredScore = score;
                        latestScoredMatched = false;
                        latestScoredHighConfidence = false;
                        latestScoredEchoDominated = score.IsEchoDominated;
                        if (score.IsEchoDominated)
                            hasEchoDominated = true;
                        if (shadowBankStats is not null && evidence.Embedding is { Length: > 0 } rawEmb && evidence.CohortStats is { IsValid: true } cachedCohortStats)
                        {
                            SpeakerAsNormWindowScore shadowWin = SpeakerAsNormScorer.Score(
                                rawEmb,
                                bank,
                                shadowBankStats,
                                in cachedCohortStats,
                                score.IsEchoDominated,
                                _policy.Scoring.AsNormMinStd);
                            ObserveShadowWindow(
                                in shadowWin,
                                isLateCheckpoint: candidateExhausted,
                                ref hasShadowScore,
                                ref bestShadowScore,
                                ref shadowEarlyCleared,
                                ref shadowFinalCleared,
                                ref shadowEchoBlocked);
                        }
                        if (!hasBestScore || score.Reported > bestWindowScore.Reported)
                        {
                            hasBestScore = true;
                            bestWindowScore = score;
                        }

                        if (evidence.Embedding is { Length: > 0 } cleanCand &&
                            score.IsHighConfidence(policy.Threshold, policy.HighConfidenceThreshold) &&
                            Math.Max(score.CentroidScore, score.Top2MeanScore) >= policy.HighConfidenceThreshold &&
                            !score.IsEchoDominated &&
                            evidence.CompactedStats.RenderActiveRatio < 0.05f &&
                            speechSeconds >= MinSessionAdaptationSpeechSeconds &&
                            score.Reported > bestCleanOwnerScore)
                        {
                            bestCleanOwnerScore = score.Reported;
                            bestCleanOwnerEmbedding = cleanCand;
                        }

                        windowLlrSum += scoredWindowOrdinal == 0 ? score.LogLikelihoodRatio : overlapRatio * score.LogLikelihoodRatio;
                        scoredWindowOrdinal++;

                        if (rentedFusedEmbeddings is not null && evidence.Embedding is { Length: > 0 } emb)
                        {
                            rentedFusedEmbeddings[fusedCount] = emb;
                            fusedWeights[fusedCount] = Math.Max(0.1f, score.QualityWeight);
                            fusedCount++;
                            fusedMinStart = Math.Min(fusedMinStart, range.StartSample);
                            fusedMaxEnd = Math.Max(fusedMaxEnd, range.EndSampleExclusive);
                            if (evidence.CompactedStats.HasNearEndProbability)
                            {
                                fusedNearEndSum += evidence.CompactedStats.MeanNearEndProbability;
                                fusedNearEndCount++;
                            }
                            if (evidence.CompactedStats.RenderActiveRatio > 0.1f)
                                fusedDoubleTalk = true;
                        }

                        if (score.IsMatch(effectiveMatchThreshold))
                        {
                            matched++;
                            if (!firstMatchedRange.IsValid)
                                firstMatchedRange = range;
                            latestMatchedRange = range;
                            latestScoredMatched = true;
                            latestScoredHighConfidence = score.IsHighConfidence(policy.Threshold, policy.HighConfidenceThreshold);
                        }
                        else if (score.IsRejected(effectiveMatchThreshold, policy.IndeterminateScoreMargin))
                        {
                            rejected++;
                            if (!firstRejectedRange.IsValid)
                                firstRejectedRange = range;
                            latestRejectedRange = range;
                        }
                        else
                        {
                            ambiguous++;
                        }
                        break;

                    case SpeakerWindowEvidenceKind.Scored:
                        failed++;
                        latestFailure = SpeakerVerificationReason.InvalidEmbedding;
                        break;

                    case SpeakerWindowEvidenceKind.Ineligible:
                        ineligible++;
                        break;

                    default:
                        failed++;
                        latestFailure = evidence.Reason;
                        break;
                }
            }

            // Quality-weighted embedding fusion across >= 2 distinct scored windows (zero ONNX & zero heap cost).
            if (rentedFusedEmbeddings is not null && fusedCount >= 2 && rentedFusedEmbeddings[0] is { Length: > 0 } firstEmb)
            {
                int dim = firstEmb.Length;
                float[]? rentedFusedBuf = dim > 512 ? ArrayPool<float>.Shared.Rent(dim) : null;
                Span<float> fused = rentedFusedBuf is not null ? rentedFusedBuf.AsSpan(0, dim) : stackalloc float[dim];
                try
                {
                    if (SpeakerEmbeddingMath.TryWeightedNormalizedMean(rentedFusedEmbeddings.AsSpan(0, fusedCount)!, fusedWeights.Slice(0, fusedCount), fused))
                    {
                        long spanSamples = Math.Max(_policy.WindowSamples, fusedMaxEnd - fusedMinStart);
                        long coveredSamples = Math.Min(_policy.Scoring.MaxEvaluationWindowSamples, spanSamples);
                        float fusedDurationSec = coveredSamples / (float)_policy.SampleRate;
                        float fusedNearEnd = fusedNearEndCount > 0 ? (float)(fusedNearEndSum / fusedNearEndCount) : float.NaN;
                        float fusedMatchThreshold = ComputeEffectiveMatchThreshold(policy.Threshold, fusedDurationSec, hasRecentOwnerPrior, _policy.Scoring);
                        fusedScore = ScoreEmbeddingAcrossBanks(
                            query.StreamEpoch,
                            fused,
                            bank,
                            secondaryBank,
                            policy.Threshold,
                            fusedMatchThreshold,
                            policy.IndeterminateScoreMargin,
                            competitors,
                            fusedDurationSec,
                            fusedNearEnd,
                            fusedDoubleTalk);
                        hasFusedScore = fusedScore.IsFinite;
                        if (hasFusedScore)
                        {
                            fusedIsMatch = fusedScore.IsMatch(fusedMatchThreshold);
                            fusedIsHighConfidence = fusedScore.IsHighConfidence(policy.Threshold, policy.HighConfidenceThreshold);
                            if (fusedScore.IsEchoDominated)
                                hasEchoDominated = true;
                            if (shadowBankStats is not null && TryGetOrComputeFusedCohortStats(
                                query.StreamEpoch,
                                fusedCount,
                                fusedMinStart,
                                fusedMaxEnd,
                                fused,
                                out SpeakerAsNormStats fusedStats))
                            {
                                // Fused embeddings compute fresh cohort statistics once and reuse them across repeated Evaluate() polls.
                                SpeakerAsNormWindowScore shadowFused = SpeakerAsNormScorer.Score(
                                    fused,
                                    bank,
                                    shadowBankStats,
                                    in fusedStats,
                                    fusedScore.IsEchoDominated,
                                    _policy.Scoring.AsNormMinStd);
                                ObserveShadowWindow(
                                    in shadowFused,
                                    isLateCheckpoint: true,
                                    ref hasShadowScore,
                                    ref bestShadowScore,
                                    ref shadowEarlyCleared,
                                    ref shadowFinalCleared,
                                    ref shadowEchoBlocked);
                            }
                            if (!hasBestScore || fusedScore.Reported > bestWindowScore.Reported)
                            {
                                hasBestScore = true;
                                bestWindowScore = fusedScore;
                            }
                        }
                    }
                }
                finally
                {
                    if (rentedFusedBuf is not null)
                        ArrayPool<float>.Shared.Return(rentedFusedBuf);
                }
            }
        }
        finally
        {
            if (rentedFusedEmbeddings is not null)
                ArrayPool<float[]?>.Shared.Return(rentedFusedEmbeddings, clearArray: true);
        }

        // Compacted growing-window / short-utterance / echo-masked observation.
        SpeakerCompactedObservation compacted = ReadCompactedObservation(
            in query,
            policy,
            bankKind,
            bank,
            secondaryBank,
            competitors,
            completionMode,
            selectedWindows.Length,
            matched,
            rejected,
            ambiguous,
            ineligible,
            latestScoredHighConfidence,
            hasFusedScore && fusedIsMatch,
            availableEnd,
            candidateExhausted,
            useNearEndMask,
            rawWindowMode,
            hasRecentOwnerPrior,
            in speechMetrics,
            ref bestCleanOwnerScore,
            ref bestCleanOwnerEmbedding,
            shadowBankStats,
            ref hasShadowScore,
            ref bestShadowScore,
            ref shadowEarlyCleared,
            ref shadowFinalCleared,
            ref shadowEchoBlocked);

        if (compacted.State == SpeakerCompactedObservationState.Scored)
        {
            if (compacted.Score.IsEchoDominated)
                hasEchoDominated = true;
            if (!hasBestScore || compacted.Score.Reported > bestWindowScore.Reported)
            {
                hasBestScore = true;
                bestWindowScore = compacted.Score;
            }
        }

        if (hasShadowScore)
        {
            bool blocked = shadowEchoBlocked || hasEchoDominated;
            shadowAsNorm = new SpeakerAsNormShadowSummary(
                HasScore: true,
                bestShadowScore.ConsensusZ,
                bestShadowScore.CentroidZ,
                bestShadowScore.BestPrototypeZ,
                bestShadowScore.Top2MeanZ,
                shadowEarlyCleared && !blocked,
                shadowFinalCleared && !blocked,
                blocked,
                WouldMatch: !blocked && (shadowEarlyCleared || shadowFinalCleared),
                bestShadowScore.CohortVersion);
        }

        if (compacted.State is SpeakerCompactedObservationState.Scored or SpeakerCompactedObservationState.Ineligible or SpeakerCompactedObservationState.Failed)
        {
            long compactedAnchorStart = Math.Max(compacted.Range.StartSample, compacted.Range.EndSampleExclusive - _policy.WindowSamples);
            if (compactedAnchorStart > latestEvaluatedWindowStart)
                latestEvaluatedWindowStart = compactedAnchorStart;
        }

        float cumulativeLlr = compacted.State == SpeakerCompactedObservationState.Scored
            ? compacted.Score.LogLikelihoodRatio
            : hasFusedScore ? fusedScore.LogLikelihoodRatio : windowLlrSum;

        return new SpeakerEvidenceSummary(
            matched,
            rejected,
            ambiguous,
            missing,
            ineligible,
            failed,
            hasBestScore,
            bestWindowScore,
            hasLatestScored,
            latestScoredMatched,
            latestScoredHighConfidence,
            latestScoredRange,
            firstMatchedRange,
            latestMatchedRange,
            firstRejectedRange,
            latestRejectedRange,
            nextMissingWindow,
            latestFailure,
            latestEvaluatedWindowStart,
            compacted,
            hasFusedScore,
            fusedScore,
            fusedIsMatch,
            fusedIsHighConfidence,
            cumulativeLlr,
            hasEchoDominated,
            latestScoredEchoDominated,
            latestScoredScore,
            hasLatestScored);
    }

    private bool TryGetOrComputeFusedCohortStats(
        long streamEpoch,
        int fusedCount,
        long minStart,
        long maxEnd,
        ReadOnlySpan<float> fused,
        out SpeakerAsNormStats stats)
    {
        lock (_fusedCohortLock)
        {
            if (_fusedCohortStats.IsValid
                && _fusedCohortEpoch == streamEpoch
                && _fusedCohortCount == fusedCount
                && _fusedCohortMinStart == minStart
                && _fusedCohortMaxEnd == maxEnd
                && _fusedCohortVector is not null
                && _fusedCohortVector.AsSpan().SequenceEqual(fused))
            {
                stats = _fusedCohortStats;
                return true;
            }
        }

        if (!_asNormCohort!.TryComputeStats(fused, _policy.Scoring.AsNormTopK, _policy.Scoring.AsNormMinStd, out stats))
            return false;

        lock (_fusedCohortLock)
        {
            if (_fusedCohortVector is null || _fusedCohortVector.Length != fused.Length)
                _fusedCohortVector = new float[fused.Length];
            fused.CopyTo(_fusedCohortVector);
            _fusedCohortEpoch = streamEpoch;
            _fusedCohortCount = fusedCount;
            _fusedCohortMinStart = minStart;
            _fusedCohortMaxEnd = maxEnd;
            _fusedCohortStats = stats;
        }
        return true;
    }

    private SpeakerCompactedObservation ReadCompactedObservation(
        in SpeakerEvidenceQuery query,
        SpeakerPurposePolicy policy,
        SpeakerPurposeBank bankKind,
        SpeakerPrototypeBank bank,
        SpeakerPrototypeBank? secondaryBank,
        SpeakerCompetitorSnapshot competitors,
        SpeakerPurposeCompletionMode completionMode,
        int selectedWindowCount,
        int matched,
        int rejected,
        int ambiguous,
        int ineligible,
        bool latestScoredHighConfidence,
        bool fusedMatched,
        long availableEnd,
        bool candidateExhausted,
        bool useNearEndMask,
        SpeakerInferenceMode rawWindowMode,
        bool hasRecentOwnerPrior,
        in SpeakerCompactedSpeechMetrics speechMetrics,
        ref float bestCleanOwnerScore,
        ref float[]? bestCleanOwnerEmbedding,
        SpeakerAsNormBankStats? shadowBankStats,
        ref bool hasShadowScore,
        ref SpeakerAsNormWindowScore bestShadowScore,
        ref bool shadowEarlyCleared,
        ref bool shadowFinalCleared,
        ref bool shadowEchoBlocked)
    {
        long segmentStart = query.CandidateStartSample;
        if (availableEnd <= segmentStart)
            return SpeakerCompactedObservation.NotApplicable;

        SpeakerInferenceMode mode = useNearEndMask ? SpeakerInferenceMode.CompactedNearEnd : SpeakerInferenceMode.CompactedClean;
        int minExtractFloor = Math.Max(400, Math.Min(_policy.Scoring.MinCompactedSpeechSamples, _policy.WindowSamples));
        if (speechMetrics.CompactedSpeechSamples < minExtractFloor || speechMetrics.CompactedSpeechSamples < policy.MinimumSpeechSamples)
            return SpeakerCompactedObservation.NotApplicable;

        long segmentEnd = ComputeCompactedCheckpointEnd(segmentStart, availableEnd, policy, candidateExhausted);
        if (segmentEnd <= segmentStart)
            return SpeakerCompactedObservation.NotApplicable;

        bool hasEchoMasking = useNearEndMask && speechMetrics.EchoMaskedSamples > 0;
        var range = new SpeakerSampleRange(segmentStart, segmentEnd);
        if (_cache.TryGet(query.StreamEpoch, segmentStart, segmentEnd, out SpeakerWindowEvidence cached, mode))
        {
            return MapCompactedEvidence(
                range,
                mode,
                cached,
                bankKind,
                bank,
                secondaryBank,
                policy,
                competitors,
                hasRecentOwnerPrior,
                speechMetrics.CompactedSpeechSamples,
                hasEchoMasking,
                candidateExhausted,
                ref bestCleanOwnerScore,
                ref bestCleanOwnerEmbedding,
                shadowBankStats,
                ref hasShadowScore,
                ref bestShadowScore,
                ref shadowEarlyCleared,
                ref shadowFinalCleared,
                ref shadowEchoBlocked);
        }

        if (!hasEchoMasking
            && speechMetrics.SilenceSamples == 0
            && _cache.TryGet(query.StreamEpoch, segmentStart, segmentEnd, out SpeakerWindowEvidence rawCached, rawWindowMode))
        {
            if (selectedWindowCount == 0)
            {
                return MapCompactedEvidence(
                    range,
                    mode,
                    rawCached,
                    bankKind,
                    bank,
                    secondaryBank,
                    policy,
                    competitors,
                    hasRecentOwnerPrior,
                    speechMetrics.CompactedSpeechSamples,
                    false,
                    candidateExhausted,
                    ref bestCleanOwnerScore,
                    ref bestCleanOwnerEmbedding,
                    shadowBankStats,
                    ref hasShadowScore,
                    ref bestShadowScore,
                    ref shadowEarlyCleared,
                    ref shadowFinalCleared,
                    ref shadowEchoBlocked);
            }
            if (segmentEnd - segmentStart == _policy.WindowSamples)
                return SpeakerCompactedObservation.NotApplicable;
        }

        if (!SpeakerDecisionPolicy.ShouldRequestCompactedObservation(
            policy,
            completionMode,
            _policy.WindowSamples,
            _policy.Scoring.MaxEvaluationWindowSamples,
            selectedWindowCount,
            matched,
            rejected,
            ambiguous,
            ineligible,
            latestScoredHighConfidence,
            fusedMatched,
            availableEnd - segmentStart,
            segmentEnd - segmentStart,
            candidateExhausted,
            hasEchoMasking,
            in speechMetrics))
        {
            return SpeakerCompactedObservation.NotApplicable;
        }

        return new SpeakerCompactedObservation(
            SpeakerCompactedObservationState.Missing,
            range,
            mode,
            speechMetrics.CompactedSpeechSamples,
            default,
            IsMatch: false,
            IsHighConfidence: false,
            IsRejected: false,
            SpeakerVerificationReason.None,
            hasEchoMasking);
    }

    private long ComputeCompactedCheckpointEnd(long segmentStart, long availableEnd, SpeakerPurposePolicy policy, bool candidateExhausted)
    {
        if (candidateExhausted)
            return availableEnd;

        long span = availableEnd - segmentStart;
        long minStepSpan = Math.Min(_policy.WindowSamples, Math.Max(policy.MinimumSpeechSamples, _policy.Scoring.MinCompactedSpeechSamples));
        if (span <= minStepSpan)
            return availableEnd;

        long steps = (span - minStepSpan) / _policy.HopSamples;
        return checked(segmentStart + minStepSpan + steps * _policy.HopSamples);
    }

    private SpeakerCompactedObservation MapCompactedEvidence(
        SpeakerSampleRange range,
        SpeakerInferenceMode mode,
        SpeakerWindowEvidence evidence,
        SpeakerPurposeBank bankKind,
        SpeakerPrototypeBank bank,
        SpeakerPrototypeBank? secondaryBank,
        SpeakerPurposePolicy policy,
        SpeakerCompetitorSnapshot competitors,
        bool hasRecentOwnerPrior,
        int fallbackSpeechSamples,
        bool hasEchoMasking,
        bool candidateExhausted,
        ref float bestCleanOwnerScore,
        ref float[]? bestCleanOwnerEmbedding,
        SpeakerAsNormBankStats? shadowBankStats,
        ref bool hasShadowScore,
        ref SpeakerAsNormWindowScore bestShadowScore,
        ref bool shadowEarlyCleared,
        ref bool shadowFinalCleared,
        ref bool shadowEchoBlocked)
    {
        int speechSamples = evidence.EffectiveSpeechSamples > 0 ? evidence.EffectiveSpeechSamples : fallbackSpeechSamples;
        if (evidence.Kind == SpeakerWindowEvidenceKind.Scored)
        {
            if (TryScoreEvidence(
                evidence,
                bankKind,
                bank,
                secondaryBank,
                policy,
                competitors,
                hasRecentOwnerPrior,
                out SpeakerWindowScore score,
                out float effectiveMatchThreshold,
                out float speechSeconds))
            {
                if (shadowBankStats is not null && evidence.Embedding is { Length: > 0 } compactedEmb && evidence.CohortStats is { IsValid: true } compactedCohortStats)
                {
                    SpeakerAsNormWindowScore shadowCompacted = SpeakerAsNormScorer.Score(
                        compactedEmb,
                        bank,
                        shadowBankStats,
                        in compactedCohortStats,
                        score.IsEchoDominated,
                        _policy.Scoring.AsNormMinStd);
                    bool isLate = candidateExhausted || speechSamples > _policy.WindowSamples;
                    ObserveShadowWindow(
                        in shadowCompacted,
                        isLate,
                        ref hasShadowScore,
                        ref bestShadowScore,
                        ref shadowEarlyCleared,
                        ref shadowFinalCleared,
                        ref shadowEchoBlocked);
                }
                if (evidence.Embedding is { Length: > 0 } emb &&
                    score.IsHighConfidence(policy.Threshold, policy.HighConfidenceThreshold) &&
                    Math.Max(score.CentroidScore, score.Top2MeanScore) >= policy.HighConfidenceThreshold &&
                    !score.IsEchoDominated &&
                    evidence.CompactedStats.RenderActiveRatio < 0.05f &&
                    speechSeconds >= MinSessionAdaptationSpeechSeconds &&
                    score.Reported > bestCleanOwnerScore)
                {
                    bestCleanOwnerScore = score.Reported;
                    bestCleanOwnerEmbedding = emb;
                }

                bool isMatch = score.IsMatch(effectiveMatchThreshold);
                bool isHighConfidence = score.IsHighConfidence(policy.Threshold, policy.HighConfidenceThreshold);
                bool isRejected = !isMatch && score.IsRejected(effectiveMatchThreshold, policy.IndeterminateScoreMargin);
                return new SpeakerCompactedObservation(
                    SpeakerCompactedObservationState.Scored,
                    range,
                    mode,
                    speechSamples,
                    score,
                    isMatch,
                    isHighConfidence,
                    isRejected,
                    SpeakerVerificationReason.None,
                    hasEchoMasking);
            }

            return new SpeakerCompactedObservation(
                SpeakerCompactedObservationState.Failed,
                range,
                mode,
                speechSamples,
                default,
                false,
                false,
                false,
                SpeakerVerificationReason.InvalidEmbedding,
                hasEchoMasking);
        }

        if (evidence.Kind == SpeakerWindowEvidenceKind.Ineligible)
        {
            return new SpeakerCompactedObservation(
                SpeakerCompactedObservationState.Ineligible,
                range,
                mode,
                speechSamples,
                default,
                false,
                false,
                false,
                evidence.Reason,
                hasEchoMasking);
        }

        return new SpeakerCompactedObservation(
            SpeakerCompactedObservationState.Failed,
            range,
            mode,
            speechSamples,
            default,
            false,
            false,
            false,
            evidence.Reason,
            hasEchoMasking);
    }

    private bool TryScoreEvidence(
        SpeakerWindowEvidence evidence,
        SpeakerPurposeBank bankKind,
        SpeakerPrototypeBank primaryBank,
        SpeakerPrototypeBank? secondaryBank,
        SpeakerPurposePolicy policy,
        SpeakerCompetitorSnapshot competitors,
        bool hasRecentOwnerPrior,
        out SpeakerWindowScore score,
        out float effectiveMatchThreshold,
        out float speechSeconds)
    {
        if (evidence.Embedding is not { Length: > 0 } embedding || embedding.Length != primaryBank.Centroid.Length)
        {
            score = default;
            effectiveMatchThreshold = policy.Threshold;
            speechSeconds = 0f;
            return false;
        }

        speechSeconds = evidence.EffectiveSpeechSamples > 0
            ? evidence.EffectiveSpeechSamples / (float)_policy.SampleRate
            : Math.Max(1L, evidence.EndSampleExclusive - evidence.StartSample) / (float)_policy.SampleRate;
        bool doubleTalkContext = bankKind == SpeakerPurposeBank.DoubleTalkNearEnd || evidence.CompactedStats.RenderActiveRatio > 0.1f;
        effectiveMatchThreshold = ComputeEffectiveMatchThreshold(policy.Threshold, speechSeconds, hasRecentOwnerPrior, _policy.Scoring);
        score = ScoreEmbeddingAcrossBanks(
            evidence.StreamEpoch,
            embedding,
            primaryBank,
            secondaryBank,
            policy.Threshold,
            effectiveMatchThreshold,
            policy.IndeterminateScoreMargin,
            competitors,
            speechSeconds,
            evidence.CompactedStats.MeanNearEndProbability,
            doubleTalkContext);
        return score.IsFinite;
    }

    private SpeakerWindowScore ScoreEmbeddingAcrossBanks(
        long streamEpoch,
        ReadOnlySpan<float> embedding,
        SpeakerPrototypeBank primaryBank,
        SpeakerPrototypeBank? secondaryBank,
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
            primaryBank,
            baseThreshold,
            indeterminateMargin,
            _policy.Scoring,
            competitors,
            speechDurationSeconds,
            meanNearEndProbability,
            isDoubleTalkContext,
            effectiveMatchThreshold);

        if (secondaryBank is not null && !ReferenceEquals(secondaryBank, primaryBank) && secondaryBank.Centroid.Length == embedding.Length)
        {
            SpeakerWindowScore alt = SpeakerScoringBackend.Score(
                embedding,
                secondaryBank,
                baseThreshold,
                indeterminateMargin,
                _policy.Scoring,
                competitors,
                speechDurationSeconds,
                meanNearEndProbability,
                isDoubleTalkContext,
                effectiveMatchThreshold);
            if (alt.IsFinite && (!best.IsFinite || (best.IsEchoDominated && !alt.IsEchoDominated) || (!alt.IsEchoDominated && alt.Reported > best.Reported)))
                best = alt;
        }

        if (_policy.Scoring.EnableSessionOwnerAdaptation &&
            best.IsFinite &&
            !best.IsEchoDominated &&
            _sessionOwner?.GetTetheredCentroid(streamEpoch) is { Length: > 0 } tethered &&
            tethered.Length == embedding.Length)
        {
            float sessionCos = SpeakerEmbeddingMath.CosineSimilarity(embedding, tethered);
            float sessionGain = sessionCos - best.CentroidScore;
            if (sessionGain > 0f)
            {
                float delta = Math.Min(sessionGain, MaxSessionAdaptationBoost);
                float boostedCentroid = Math.Clamp(best.EffectiveCentroid + delta, -1f, 1f);
                float newCalibrated = Math.Clamp(Math.Max(best.EffectiveTop2, boostedCentroid), -1f, 1f);
                if (newCalibrated > best.CalibratedScore)
                {
                    float marginScale = Math.Max(indeterminateMargin, 0.05f);
                    float newLlr = (newCalibrated - effectiveMatchThreshold) / marginScale * best.QualityWeight;
                    best = best with
                    {
                        CalibratedScore = newCalibrated,
                        LogLikelihoodRatio = newLlr,
                        EffectiveCentroidScore = boostedCentroid,
                    };
                }
            }
        }

        return best;
    }

    private static float ComputeEffectiveMatchThreshold(float baseThreshold, float speechSeconds, bool hasRecentOwnerPrior, SpeakerScoringPolicy scoring)
    {
        if (!hasRecentOwnerPrior || !(scoring.ShortUtterancePriorThresholdRelaxation > 0f) || !float.IsFinite(speechSeconds))
            return baseThreshold;

        float refSec = scoring.QmfDurationReferenceSeconds;
        if (speechSeconds >= refSec)
            return baseThreshold;

        float span = Math.Max(0.1f, refSec - 0.2f);
        float shortness = Math.Clamp((refSec - speechSeconds) / span, 0f, 1f);
        float relaxation = scoring.ShortUtterancePriorThresholdRelaxation * shortness;
        return Math.Max(-1f, baseThreshold - relaxation);
    }

    private void ObserveShadowWindow(
        in SpeakerAsNormWindowScore shadow,
        bool isLateCheckpoint,
        ref bool hasShadowScore,
        ref SpeakerAsNormWindowScore bestShadowScore,
        ref bool shadowEarlyCleared,
        ref bool shadowFinalCleared,
        ref bool shadowEchoBlocked)
    {
        if (!shadow.IsValid)
            return;
        if (shadow.BlockedByEchoDominance)
            shadowEchoBlocked = true;
        if (!hasShadowScore || shadow.ConsensusZ > bestShadowScore.ConsensusZ)
        {
            hasShadowScore = true;
            bestShadowScore = shadow;
        }
        if (shadow.ClearsThreshold(_policy.Scoring.AsNormShadowEarlyThreshold))
            shadowEarlyCleared = true;
        if (isLateCheckpoint && shadow.ClearsThreshold(_policy.Scoring.AsNormShadowLateThreshold))
            shadowFinalCleared = true;
    }

    private static SpeakerEvidenceReadSnapshot Failed(SpeakerPurposePolicy policy, SpeakerPurposeCompletionMode completionMode, SpeakerVerificationReason reason)
        => new(policy, completionMode, reason, 0, default, SpeakerEvidenceSummary.Empty);
}
