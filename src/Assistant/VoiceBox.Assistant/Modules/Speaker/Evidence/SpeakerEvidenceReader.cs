using System.Buffers;
using VoiceBox.Assistant.Modules.Speaker.Buffering;
using VoiceBox.Assistant.Modules.Speaker.Diagnostics;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;
using VoiceBox.Assistant.Modules.Speaker.State;

namespace VoiceBox.Assistant.Modules.Speaker.Evidence;

/// <summary>
/// Reads and validates timeline, compacted speech/near-end metrics, embedding cache, single-point
/// lazy bank/competitor scoring, multi-window quality-weighted embedding fusion, prior, and
/// active-job facts for one evaluation pass without submitting inference or holding <c>ISpeakerService</c>.
/// </summary>
internal sealed class SpeakerEvidenceReader
{
    private readonly SpeakerVerificationPolicy _policy;
    private readonly IReadOnlyDictionary<SpeakerPurposeBank, SpeakerPrototypeBank> _banks;
    private readonly SpeakerAudioTimelineBuffer _timeline;
    private readonly SpeakerEvidenceCache _cache;
    private readonly SpeakerEvidenceWindowSelector _windows;
    private readonly SpeakerInferenceScheduler _scheduler;
    private readonly RecentOwnerMatchState _recentOwnerMatch;
    private readonly SpeakerCompetitorBank _competitors;
    private readonly SpeakerVerificationDiagnostics _diagnostics;

    public SpeakerEvidenceReader(
        SpeakerVerificationPolicy policy,
        IReadOnlyDictionary<SpeakerPurposeBank, SpeakerPrototypeBank> banks,
        SpeakerAudioTimelineBuffer timeline,
        SpeakerEvidenceCache cache,
        SpeakerEvidenceWindowSelector windows,
        SpeakerInferenceScheduler scheduler,
        RecentOwnerMatchState recentOwnerMatch,
        SpeakerCompetitorBank competitors,
        SpeakerVerificationDiagnostics diagnostics)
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
                out long latestEvaluatedWindowStart);

            SpeakerCompetitorSnapshot competitors = _competitors.Snapshot;
            summary = SummarizeEvidence(
                in query,
                confirmation,
                bankKind,
                bank,
                competitors,
                completionMode,
                selectedWindows.Slice(0, selectedCount),
                skippedIneligible,
                latestEvaluatedWindowStart,
                availableEnd,
                candidateExhausted,
                useNearEndMask,
                in speechMetrics,
                recordCacheDiagnostics);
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
            prior.AppliesTo(in query, confirmation),
            activeCandidateJob,
            fullCoverageSpeech);
        return new SpeakerEvidenceReadSnapshot(confirmation, completionMode, SpeakerVerificationReason.None, prior.RunGeneration, progress, summary);
    }

    internal static SpeakerPurposeCompletionMode ResolveCompletionMode(SpeakerVerificationPurpose purpose)
        => purpose switch
        {
            SpeakerVerificationPurpose.Wakeup => SpeakerPurposeCompletionMode.FixedCandidate,
            SpeakerVerificationPurpose.BargeInCommand => SpeakerPurposeCompletionMode.SlidingRealtime,
            SpeakerVerificationPurpose.SingleTalk => SpeakerPurposeCompletionMode.SlidingDeferred,
            _ => throw new ArgumentOutOfRangeException(nameof(purpose), purpose, null),
        };

    private SpeakerEvidenceSummary SummarizeEvidence(
        in SpeakerEvidenceQuery query,
        SpeakerPurposePolicy policy,
        SpeakerPurposeBank bankKind,
        SpeakerPrototypeBank bank,
        SpeakerCompetitorSnapshot competitors,
        SpeakerPurposeCompletionMode completionMode,
        ReadOnlySpan<SpeakerEvidenceWindowSelector.SelectedWindow> selectedWindows,
        int skippedIneligible,
        long latestEvaluatedWindowStart,
        long availableEnd,
        bool candidateExhausted,
        bool useNearEndMask,
        in SpeakerCompactedSpeechMetrics speechMetrics,
        bool recordCacheDiagnostics)
    {
        int matched = 0, rejected = 0, ambiguous = 0, missing = 0, ineligible = skippedIneligible, failed = 0;
        bool hasBestScore = false;
        SpeakerWindowScore bestWindowScore = default;
        bool hasLatestScored = false;
        bool latestScoredMatched = false;
        bool latestScoredHighConfidence = false;
        bool hasEchoDominated = false;
        SpeakerSampleRange latestScoredRange = SpeakerSampleRange.Empty;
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
                    case SpeakerWindowEvidenceKind.Scored when TryScoreEvidence(evidence, bankKind, bank, policy, competitors, out SpeakerWindowScore score):
                        hasLatestScored = true;
                        latestScoredRange = range;
                        latestScoredMatched = false;
                        latestScoredHighConfidence = false;
                        if (score.IsEchoDominated)
                            hasEchoDominated = true;
                        if (!hasBestScore || score.Reported > bestWindowScore.Reported)
                        {
                            hasBestScore = true;
                            bestWindowScore = score;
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

                        if (score.IsMatch(policy.Threshold))
                        {
                            matched++;
                            if (!firstMatchedRange.IsValid)
                                firstMatchedRange = range;
                            latestMatchedRange = range;
                            latestScoredMatched = true;
                            latestScoredHighConfidence = score.IsHighConfidence(policy.Threshold, policy.HighConfidenceThreshold);
                        }
                        else if (score.IsRejected(policy.Threshold, policy.IndeterminateScoreMargin))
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
                        fusedScore = SpeakerScoringBackend.Score(
                            fused,
                            bank,
                            policy.Threshold,
                            policy.IndeterminateScoreMargin,
                            _policy.Scoring,
                            competitors,
                            fusedDurationSec,
                            fusedNearEnd,
                            fusedDoubleTalk);
                        hasFusedScore = fusedScore.IsFinite;
                        if (hasFusedScore)
                        {
                            fusedIsMatch = fusedScore.IsMatch(policy.Threshold);
                            fusedIsHighConfidence = fusedScore.IsHighConfidence(policy.Threshold, policy.HighConfidenceThreshold);
                            if (fusedScore.IsEchoDominated)
                                hasEchoDominated = true;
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
            in speechMetrics);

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
            hasEchoDominated);
    }

    private SpeakerCompactedObservation ReadCompactedObservation(
        in SpeakerEvidenceQuery query,
        SpeakerPurposePolicy policy,
        SpeakerPurposeBank bankKind,
        SpeakerPrototypeBank bank,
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
        in SpeakerCompactedSpeechMetrics speechMetrics)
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
            return MapCompactedEvidence(range, mode, cached, bankKind, bank, policy, competitors, speechMetrics.CompactedSpeechSamples, hasEchoMasking);

        if (!hasEchoMasking
            && speechMetrics.SilenceSamples == 0
            && _cache.TryGet(query.StreamEpoch, segmentStart, segmentEnd, out SpeakerWindowEvidence rawCached, SpeakerInferenceMode.RawWindow))
        {
            if (selectedWindowCount == 0)
                return MapCompactedEvidence(range, mode, rawCached, bankKind, bank, policy, competitors, speechMetrics.CompactedSpeechSamples, false);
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
        SpeakerPurposePolicy policy,
        SpeakerCompetitorSnapshot competitors,
        int fallbackSpeechSamples,
        bool hasEchoMasking)
    {
        int speechSamples = evidence.EffectiveSpeechSamples > 0 ? evidence.EffectiveSpeechSamples : fallbackSpeechSamples;
        return evidence.Kind switch
        {
            SpeakerWindowEvidenceKind.Scored when TryScoreEvidence(evidence, bankKind, bank, policy, competitors, out SpeakerWindowScore score)
                => new SpeakerCompactedObservation(
                    SpeakerCompactedObservationState.Scored,
                    range,
                    mode,
                    speechSamples,
                    score,
                    score.IsMatch(policy.Threshold),
                    score.IsHighConfidence(policy.Threshold, policy.HighConfidenceThreshold),
                    score.IsRejected(policy.Threshold, policy.IndeterminateScoreMargin),
                    SpeakerVerificationReason.None,
                    hasEchoMasking),
            SpeakerWindowEvidenceKind.Scored
                => new SpeakerCompactedObservation(SpeakerCompactedObservationState.Failed, range, mode, speechSamples, default, false, false, false, SpeakerVerificationReason.InvalidEmbedding, hasEchoMasking),
            SpeakerWindowEvidenceKind.Ineligible
                => new SpeakerCompactedObservation(SpeakerCompactedObservationState.Ineligible, range, mode, speechSamples, default, false, false, false, evidence.Reason, hasEchoMasking),
            _ => new SpeakerCompactedObservation(SpeakerCompactedObservationState.Failed, range, mode, speechSamples, default, false, false, false, evidence.Reason, hasEchoMasking),
        };
    }

    private bool TryScoreEvidence(
        SpeakerWindowEvidence evidence,
        SpeakerPurposeBank bankKind,
        SpeakerPrototypeBank bank,
        SpeakerPurposePolicy policy,
        SpeakerCompetitorSnapshot competitors,
        out SpeakerWindowScore score)
    {
        if (evidence.Embedding is not { Length: > 0 } embedding || embedding.Length != bank.Centroid.Length)
        {
            score = default;
            return false;
        }

        float speechSeconds = evidence.EffectiveSpeechSamples > 0
            ? evidence.EffectiveSpeechSamples / (float)_policy.SampleRate
            : Math.Max(1L, evidence.EndSampleExclusive - evidence.StartSample) / (float)_policy.SampleRate;
        bool doubleTalkContext = bankKind == SpeakerPurposeBank.DoubleTalkNearEnd || evidence.CompactedStats.RenderActiveRatio > 0.1f;
        score = SpeakerScoringBackend.Score(
            embedding,
            bank,
            policy.Threshold,
            policy.IndeterminateScoreMargin,
            _policy.Scoring,
            competitors,
            speechSeconds,
            evidence.CompactedStats.MeanNearEndProbability,
            doubleTalkContext);
        return score.IsFinite;
    }

    private static SpeakerEvidenceReadSnapshot Failed(SpeakerPurposePolicy policy, SpeakerPurposeCompletionMode completionMode, SpeakerVerificationReason reason)
        => new(policy, completionMode, reason, 0, default, SpeakerEvidenceSummary.Empty);
}
