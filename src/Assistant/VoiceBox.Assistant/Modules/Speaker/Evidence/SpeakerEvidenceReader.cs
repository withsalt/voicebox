using System.Buffers;
using VoiceBox.Assistant.Modules.Speaker.Buffering;
using VoiceBox.Assistant.Modules.Speaker.Contracts;
using VoiceBox.Assistant.Modules.Speaker.Diagnostics;
using VoiceBox.Assistant.Modules.Speaker.Enrollment;
using VoiceBox.Assistant.Modules.Speaker.Extensions;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;
using VoiceBox.Assistant.Modules.Speaker.State;

namespace VoiceBox.Assistant.Modules.Speaker.Evidence;

/// <summary>
/// Reads and validates timeline, compacted speech/near-end metrics, cache, live TTS competitor
/// re-scoring, multi-window quality-weighted embedding fusion, prior, active-job, and prefix facts
/// for one evaluation pass without submitting any inference work or holding <c>ISpeakerService</c>.
/// </summary>
internal sealed class SpeakerEvidenceReader
{
    private const int StackWindowDescriptorLimit = 64;

    private readonly SpeakerVerificationPolicy _policy;
    private readonly IReadOnlyDictionary<SpeakerPurposeBank, SpeakerPrototypeBank> _banks;
    private readonly SpeakerAudioTimelineBuffer _timeline;
    private readonly SpeakerEvidenceCache _cache;
    private readonly SpeakerEvidenceWindowSelector _windows;
    private readonly SpeakerInferenceScheduler _scheduler;
    private readonly RecentOwnerMatchState _recentOwnerMatch;
    private readonly SpeakerCompetitorBank _competitors;
    private readonly SpeakerCohort? _cohort;
    private readonly IReadOnlyDictionary<SpeakerPurposeBank, SpeakerBankCohortStats> _bankCohortStats;
    private readonly SpeakerVerificationDiagnostics _diagnostics;
    private readonly ISpeakerWindowSelectionStrategy _wakeupStrategy;
    private readonly ISpeakerWindowSelectionStrategy _recentStrategy;

    public SpeakerEvidenceReader(
        SpeakerVerificationPolicy policy,
        IReadOnlyDictionary<SpeakerPurposeBank, SpeakerPrototypeBank> banks,
        SpeakerAudioTimelineBuffer timeline,
        SpeakerEvidenceCache cache,
        SpeakerEvidenceWindowSelector windows,
        SpeakerInferenceScheduler scheduler,
        RecentOwnerMatchState recentOwnerMatch,
        SpeakerCompetitorBank competitors,
        SpeakerCohort? cohort,
        IReadOnlyDictionary<SpeakerPurposeBank, SpeakerBankCohortStats> bankCohortStats,
        SpeakerVerificationDiagnostics diagnostics,
        ISpeakerWindowSelectionStrategy wakeupStrategy,
        ISpeakerWindowSelectionStrategy recentStrategy)
    {
        _policy = policy ?? throw new ArgumentNullException(nameof(policy));
        _banks = banks ?? throw new ArgumentNullException(nameof(banks));
        _timeline = timeline ?? throw new ArgumentNullException(nameof(timeline));
        _cache = cache ?? throw new ArgumentNullException(nameof(cache));
        _windows = windows ?? throw new ArgumentNullException(nameof(windows));
        _scheduler = scheduler ?? throw new ArgumentNullException(nameof(scheduler));
        _recentOwnerMatch = recentOwnerMatch ?? throw new ArgumentNullException(nameof(recentOwnerMatch));
        _competitors = competitors ?? throw new ArgumentNullException(nameof(competitors));
        _cohort = cohort;
        _bankCohortStats = bankCohortStats ?? throw new ArgumentNullException(nameof(bankCohortStats));
        _diagnostics = diagnostics ?? throw new ArgumentNullException(nameof(diagnostics));
        _wakeupStrategy = wakeupStrategy ?? throw new ArgumentNullException(nameof(wakeupStrategy));
        _recentStrategy = recentStrategy ?? throw new ArgumentNullException(nameof(recentStrategy));
    }

    public SpeakerEvidenceReadSnapshot Read(in SpeakerEvidenceQuery query, bool recordCacheDiagnostics)
    {
        SpeakerPurposePolicy purposePolicy = _policy.Get(query.Purpose);
        SpeakerPurposeCompletionMode completionMode = ResolveCompletionMode(query.Purpose);
        ISpeakerWindowSelectionStrategy strategy = ResolveStrategy(query.Purpose);

        if (!purposePolicy.Enabled)
            return Failed(purposePolicy, completionMode, SpeakerVerificationReason.NotReady);
        if (!_banks.TryGetValue(query.Purpose.Bank(), out SpeakerPrototypeBank? bank) || bank is null)
            return Failed(purposePolicy, completionMode, SpeakerVerificationReason.MissingPurposeBank);
        if (query.CandidateEndSampleExclusive <= query.CandidateStartSample)
            return Failed(purposePolicy, completionMode, SpeakerVerificationReason.CandidateRangeInvalid);
        if (query.HasFocusInterval && (query.FocusStartSample < query.CandidateStartSample || query.FocusEndSampleExclusive > query.CandidateEndSampleExclusive))
            return Failed(purposePolicy, completionMode, SpeakerVerificationReason.CandidateRangeInvalid);

        if (!_timeline.TryGetBounds(out long epoch, out long segmentStart, out long retainedStart, out long retainedEnd))
            return Failed(purposePolicy, completionMode, SpeakerVerificationReason.NotReady);

        RecentOwnerMatchSnapshot prior = _recentOwnerMatch.CaptureSnapshot(epoch);
        if (query.StreamEpoch != epoch)
            return Failed(purposePolicy, completionMode, SpeakerVerificationReason.StreamEpochMismatch);
        if (query.CandidateStartSample < retainedStart)
            return Failed(purposePolicy, completionMode, SpeakerVerificationReason.AudioExpired);
        if (query.CandidateStartSample < segmentStart)
            return Failed(purposePolicy, completionMode, SpeakerVerificationReason.TimelineGap);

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
            return Failed(purposePolicy, completionMode, SpeakerInferenceScheduler.MapTimelineFailure(speechFailure));
        }

        int speechSamples = speechMetrics.CompactedSpeechSamples;
        SpeakerWindowGeometry geometry = _windows.ComputeGeometry(
            in query,
            purposePolicy.WindowCount,
            segmentStart,
            retainedEnd,
            strategy.UsesFocusForRequiredEvidenceEnd);
        Span<SpeakerSampleRange> selectedWindows = stackalloc SpeakerSampleRange[Math.Max(1, purposePolicy.WindowCount)];
        int selectedCount = SelectWindows(
            in query,
            purposePolicy,
            strategy,
            in geometry,
            selectedWindows,
            out int skippedIneligible,
            out long latestEvaluatedWindowStart);

        SpeakerPurposeBank bankKind = query.Purpose.Bank();
        SpeakerCompetitorSnapshot competitors = _competitors.Snapshot;
        _bankCohortStats.TryGetValue(bankKind, out SpeakerBankCohortStats cohortStats);
        SpeakerEvidenceSummary summary = SummarizeEvidence(
            in query,
            purposePolicy,
            bankKind,
            bank,
            competitors,
            in cohortStats,
            completionMode,
            selectedWindows.Slice(0, selectedCount),
            skippedIneligible,
            latestEvaluatedWindowStart,
            availableEnd,
            candidateExhausted,
            useNearEndMask,
            in speechMetrics,
            recordCacheDiagnostics);
        _scheduler.TryGetPendingWindow(query.CandidateId, out SpeakerSampleRange activeCandidateJob);

        int fullCoverageSpeech = checked((int)Math.Min(
            _policy.Scoring.MaxEvaluationWindowSamples,
            _policy.WindowSamples + (long)Math.Max(0, purposePolicy.RequiredMatches - 1) * _policy.HopSamples));
        var progress = new SpeakerCandidateProgress(
            query.InputComplete,
            ringCaughtUp,
            speechSamples,
            speechSamples >= purposePolicy.MinimumSpeechSamples,
            selectedCount,
            purposePolicy.WindowCount,
            geometry.RequiredEvidenceEnd,
            query.HasFocusInterval,
            query.StrongUpstreamEvidence,
            prior.AppliesTo(in query, purposePolicy),
            activeCandidateJob,
            fullCoverageSpeech);
        return new SpeakerEvidenceReadSnapshot(purposePolicy, completionMode, SpeakerVerificationReason.None, prior.RunGeneration, progress, summary);
    }

    private int SelectWindows(
        in SpeakerEvidenceQuery query,
        SpeakerPurposePolicy purposePolicy,
        ISpeakerWindowSelectionStrategy strategy,
        in SpeakerWindowGeometry geometry,
        Span<SpeakerSampleRange> destination,
        out int skippedIneligible,
        out long latestEvaluatedWindowStart)
    {
        skippedIneligible = 0;
        latestEvaluatedWindowStart = -1;
        int totalComplete = geometry.RetainedCandidateWindowCount;
        if (totalComplete <= 0)
            return 0;

        SpeakerWindowDescriptor[]? rented = null;
        Span<SpeakerWindowDescriptor> descriptors = totalComplete <= StackWindowDescriptorLimit
            ? stackalloc SpeakerWindowDescriptor[totalComplete]
            : (rented = ArrayPool<SpeakerWindowDescriptor>.Shared.Rent(totalComplete)).AsSpan(0, totalComplete);
        try
        {
            PopulateDescriptors(in query, in geometry, strategy.RequiresSpeechCoverage, descriptors, out latestEvaluatedWindowStart);
            var request = new SpeakerWindowSelectionRequest(
                query.CandidateStartSample,
                query.CandidateEndSampleExclusive,
                query.HasFocusInterval,
                query.FocusStartSample,
                query.FocusEndSampleExclusive,
                purposePolicy.WindowCount);
            int selectedCount = strategy.SelectWindows(in request, descriptors, destination);
            if (!strategy.RequiresSpeechCoverage)
                skippedIneligible = CountSkippedRecentIneligible(descriptors, destination.Slice(0, selectedCount), purposePolicy.WindowCount);
            return selectedCount;
        }
        finally
        {
            if (rented is not null)
                ArrayPool<SpeakerWindowDescriptor>.Shared.Return(rented);
        }
    }

    private static int CountSkippedRecentIneligible(
        ReadOnlySpan<SpeakerWindowDescriptor> descriptors,
        ReadOnlySpan<SpeakerSampleRange> selected,
        int targetWindowCount)
    {
        bool scannedAll = selected.Length < targetWindowCount || selected.IsEmpty;
        long oldestSelectedStart = scannedAll ? long.MinValue : selected[0].StartSample;
        int skipped = 0;
        for (int i = descriptors.Length - 1; i >= 0; i--)
        {
            ref readonly SpeakerWindowDescriptor descriptor = ref descriptors[i];
            if (!scannedAll && descriptor.StartSample <= oldestSelectedStart)
                break;
            if (descriptor.IsKnownIneligible)
                skipped++;
        }

        return skipped;
    }

    private void PopulateDescriptors(
        in SpeakerEvidenceQuery query,
        in SpeakerWindowGeometry geometry,
        bool computeSpeechCoverage,
        Span<SpeakerWindowDescriptor> descriptors,
        out long latestEvaluatedWindowStart)
    {
        latestEvaluatedWindowStart = -1;
        int windowSamples = _policy.WindowSamples;
        int hopSamples = _policy.HopSamples;
        for (int i = 0; i < descriptors.Length; i++)
        {
            long start = checked(geometry.EarliestWindowStart + (long)i * hopSamples);
            long end = checked(start + windowSamples);
            bool cachedHit = _cache.TryGet(query.StreamEpoch, start, end, out SpeakerWindowEvidence cached);
            if (cachedHit)
                latestEvaluatedWindowStart = start;
            bool knownIneligible = cachedHit && cached.Kind == SpeakerWindowEvidenceKind.Ineligible;
            if (!computeSpeechCoverage)
            {
                descriptors[i] = new SpeakerWindowDescriptor(start, end, 0, knownIneligible, false);
                continue;
            }

            if (cachedHit)
            {
                descriptors[i] = new SpeakerWindowDescriptor(start, end, cached.Quality.SpeechRatio, knownIneligible, true);
                continue;
            }

            if (_timeline.TryCountSpeechSamples(query.StreamEpoch, start, end, _policy.MinFrameRms, out int windowSpeech, out _))
                descriptors[i] = new SpeakerWindowDescriptor(start, end, windowSpeech / (double)(end - start), false, true);
            else
                descriptors[i] = new SpeakerWindowDescriptor(start, end, -1, false, false);
        }
    }

    private SpeakerEvidenceSummary SummarizeEvidence(
        in SpeakerEvidenceQuery query,
        SpeakerPurposePolicy policy,
        SpeakerPurposeBank bankKind,
        SpeakerPrototypeBank bank,
        SpeakerCompetitorSnapshot competitors,
        in SpeakerBankCohortStats cohortStats,
        SpeakerPurposeCompletionMode completionMode,
        ReadOnlySpan<SpeakerSampleRange> selectedWindows,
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

        float[]?[]? fusedEmbeddings = selectedWindows.Length >= 2 ? new float[selectedWindows.Length][] : null;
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

        for (int i = 0; i < selectedWindows.Length; i++)
        {
            SpeakerSampleRange range = selectedWindows[i];
            if (!_cache.TryGet(query.StreamEpoch, range.StartSample, range.EndSampleExclusive, out SpeakerWindowEvidence evidence))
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
                case SpeakerWindowEvidenceKind.Scored when TryResolveScore(evidence, bankKind, bank, policy, competitors, in cohortStats, out SpeakerWindowScore score):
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

                    if (fusedEmbeddings is not null && evidence.Embedding is { Length: > 0 } emb)
                    {
                        fusedEmbeddings[fusedCount] = emb;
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

                    if (SpeakerProfileMatcher.IsMatch(in score, policy.Threshold))
                    {
                        matched++;
                        if (!firstMatchedRange.IsValid)
                            firstMatchedRange = range;
                        latestMatchedRange = range;
                        latestScoredMatched = true;
                        latestScoredHighConfidence = SpeakerProfileMatcher.IsHighConfidence(in score, policy.Threshold, policy.HighConfidenceThreshold);
                    }
                    else if (SpeakerProfileMatcher.IsRejected(in score, policy.Threshold, policy.IndeterminateScoreMargin))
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
                    latestFailure = SpeakerVerificationReason.MissingPurposeBank;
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

        // Quality-weighted embedding fusion across >= 2 distinct scored windows (zero ONNX cost).
        bool hasFusedScore = false;
        SpeakerWindowScore fusedScore = default;
        bool fusedIsMatch = false;
        bool fusedIsHighConfidence = false;
        bool fusedIsRejected = false;
        if (fusedEmbeddings is not null && fusedCount >= 2)
        {
            float[] fused = SpeakerEmbeddingMath.WeightedNormalizedMean(fusedEmbeddings.AsSpan(0, fusedCount)!, fusedWeights.Slice(0, fusedCount));
            if (fused.Length > 0)
            {
                long coveredSamples = Math.Min(_policy.Scoring.MaxEvaluationWindowSamples, Math.Max(_policy.WindowSamples, fusedMaxEnd - fusedMinStart));
                float fusedDurationSec = coveredSamples / (float)_policy.SampleRate;
                float fusedNearEnd = fusedNearEndCount > 0 ? (float)(fusedNearEndSum / fusedNearEndCount) : float.NaN;
                fusedScore = SpeakerScoringBackend.Score(
                    fused,
                    bank,
                    policy.Threshold,
                    policy.IndeterminateScoreMargin,
                    _policy.Scoring,
                    competitors,
                    _cohort,
                    in cohortStats,
                    fusedDurationSec,
                    fusedNearEnd,
                    fusedDoubleTalk);
                hasFusedScore = fusedScore.IsFinite;
                if (hasFusedScore)
                {
                    fusedIsMatch = SpeakerProfileMatcher.IsMatch(in fusedScore, policy.Threshold);
                    fusedIsHighConfidence = SpeakerProfileMatcher.IsHighConfidence(in fusedScore, policy.Threshold, policy.HighConfidenceThreshold);
                    fusedIsRejected = SpeakerProfileMatcher.IsRejected(in fusedScore, policy.Threshold, policy.IndeterminateScoreMargin);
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

        // Compacted growing-window / short-utterance / echo-masked observation.
        SpeakerCompactedObservation compacted = ReadCompactedObservation(
            in query,
            policy,
            bankKind,
            bank,
            competitors,
            in cohortStats,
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
            : hasFusedScore
                ? fusedScore.LogLikelihoodRatio
                : windowLlrSum;

        SpeakerPrefixObservation prefix = ReadPrefixObservation(in query, policy, bankKind, bank, competitors, in cohortStats, completionMode);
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
            prefix,
            latestEvaluatedWindowStart,
            compacted,
            hasFusedScore,
            fusedScore,
            fusedIsMatch,
            fusedIsHighConfidence,
            fusedIsRejected,
            cumulativeLlr,
            hasEchoDominated);
    }

    private SpeakerCompactedObservation ReadCompactedObservation(
        in SpeakerEvidenceQuery query,
        SpeakerPurposePolicy policy,
        SpeakerPurposeBank bankKind,
        SpeakerPrototypeBank bank,
        SpeakerCompetitorSnapshot competitors,
        in SpeakerBankCohortStats cohortStats,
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
        bool enoughCompactedSpeech = speechMetrics.CompactedSpeechSamples >= minExtractFloor
            && speechMetrics.CompactedSpeechSamples >= policy.MinimumSpeechSamples;
        if (!enoughCompactedSpeech)
            return SpeakerCompactedObservation.NotApplicable;

        long segmentEnd = ComputeCompactedCheckpointEnd(segmentStart, availableEnd, policy, candidateExhausted);
        if (segmentEnd <= segmentStart)
            return SpeakerCompactedObservation.NotApplicable;

        bool hasEchoMasking = useNearEndMask && speechMetrics.EchoMaskedSamples > 0;
        var range = new SpeakerSampleRange(segmentStart, segmentEnd);
        if (_cache.TryGet(query.StreamEpoch, segmentStart, segmentEnd, out SpeakerWindowEvidence cached, mode))
            return MapCompactedEvidence(range, mode, cached, bankKind, bank, policy, competitors, in cohortStats, speechMetrics.CompactedSpeechSamples, hasEchoMasking);

        // Zero-cost cache reuse: when no echo masking or silence stripping occurred and the exact
        // range is already cached as RawWindow (e.g. via Prefix or standard window), reuse it.
        if (!hasEchoMasking
            && speechMetrics.SilenceSamples == 0
            && _cache.TryGet(query.StreamEpoch, segmentStart, segmentEnd, out SpeakerWindowEvidence rawCached, SpeakerInferenceMode.RawWindow))
        {
            if (selectedWindowCount == 0)
                return MapCompactedEvidence(range, mode, rawCached, bankKind, bank, policy, competitors, in cohortStats, speechMetrics.CompactedSpeechSamples, false);
            if (segmentEnd - segmentStart == _policy.WindowSamples)
                return SpeakerCompactedObservation.NotApplicable;
        }

        // Determine whether compacted evaluation is warranted:
        // 1. Short utterance (< 1 complete standard window) with sufficient compacted speech.
        // 2. Double-talk with DTD echo-masked frames (glimpse compaction strips echo frames).
        // 3. Silence-diluted candidate where raw windows failed quality gate or were diluted by silence.
        // 4. Longer growing utterance (>= 2x WindowSamples speech, up to MaxEvaluationWindowSamples)
        //    so the model pools full-utterance temporal context when 500ms windows stay inconclusive.
        bool isShortUtterance = selectedWindowCount == 0;
        bool hasSilenceDilution = speechMetrics.SilenceSamples > 0
            && (ineligible > 0 || (candidateExhausted && matched == 0) || (matched == 0 && speechMetrics.SilenceSamples * 4L >= availableEnd - segmentStart));
        int growingMinSpeech = Math.Min(_policy.Scoring.MaxEvaluationWindowSamples, _policy.WindowSamples * 2);
        bool isGrowingUtterance = speechMetrics.CompactedSpeechSamples >= growingMinSpeech
            && (segmentEnd - segmentStart) >= growingMinSpeech
            && (candidateExhausted || matched > 0 || ambiguous > 0 || selectedWindowCount >= policy.WindowCount);

        // If a candidate already matched decisively on cached standard windows, do not schedule extra work.
        // Early raw-window rejection suppresses compaction only when neither echo masking nor silence
        // dilution could explain the raw rejections.
        bool alreadyDecisivelyMatched = (latestScoredHighConfidence && rejected == 0) || matched >= policy.RequiredMatches || (fusedMatched && rejected == 0);
        if (alreadyDecisivelyMatched)
            return SpeakerCompactedObservation.NotApplicable;

        bool alreadyClearlyRejected = rejected >= policy.RequiredMatches
            && matched == 0
            && !hasEchoMasking
            && !hasSilenceDilution
            && (completionMode != SpeakerPurposeCompletionMode.SlidingDeferred || candidateExhausted);
        if (alreadyClearlyRejected)
            return SpeakerCompactedObservation.NotApplicable;

        if (!isShortUtterance && !hasEchoMasking && !hasSilenceDilution && !isGrowingUtterance)
            return SpeakerCompactedObservation.NotApplicable;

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
        in SpeakerBankCohortStats cohortStats,
        int fallbackSpeechSamples,
        bool hasEchoMasking)
    {
        int speechSamples = evidence.EffectiveSpeechSamples > 0 ? evidence.EffectiveSpeechSamples : fallbackSpeechSamples;
        switch (evidence.Kind)
        {
            case SpeakerWindowEvidenceKind.Scored when TryResolveScore(evidence, bankKind, bank, policy, competitors, in cohortStats, out SpeakerWindowScore score):
                return new SpeakerCompactedObservation(
                    SpeakerCompactedObservationState.Scored,
                    range,
                    mode,
                    speechSamples,
                    score,
                    SpeakerProfileMatcher.IsMatch(in score, policy.Threshold),
                    SpeakerProfileMatcher.IsHighConfidence(in score, policy.Threshold, policy.HighConfidenceThreshold),
                    SpeakerProfileMatcher.IsRejected(in score, policy.Threshold, policy.IndeterminateScoreMargin),
                    SpeakerVerificationReason.None,
                    hasEchoMasking);

            case SpeakerWindowEvidenceKind.Scored:
                return new SpeakerCompactedObservation(
                    SpeakerCompactedObservationState.Failed,
                    range,
                    mode,
                    speechSamples,
                    default,
                    false,
                    false,
                    false,
                    SpeakerVerificationReason.MissingPurposeBank,
                    hasEchoMasking);

            case SpeakerWindowEvidenceKind.Ineligible:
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

            default:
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
    }

    private bool TryResolveScore(
        SpeakerWindowEvidence evidence,
        SpeakerPurposeBank bankKind,
        SpeakerPrototypeBank bank,
        SpeakerPurposePolicy policy,
        SpeakerCompetitorSnapshot competitors,
        in SpeakerBankCohortStats cohortStats,
        out SpeakerWindowScore score)
    {
        if (evidence.Embedding is { Length: > 0 } embedding)
        {
            if (evidence.CompetitorGeneration == competitors.Generation && evidence.TryGetScore(bankKind, out score))
                return true;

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
                _cohort,
                in cohortStats,
                speechSeconds,
                evidence.CompactedStats.MeanNearEndProbability,
                doubleTalkContext);
            return true;
        }

        return evidence.TryGetScore(bankKind, out score);
    }

    private SpeakerPrefixObservation ReadPrefixObservation(
        in SpeakerEvidenceQuery query,
        SpeakerPurposePolicy policy,
        SpeakerPurposeBank bankKind,
        SpeakerPrototypeBank bank,
        SpeakerCompetitorSnapshot competitors,
        in SpeakerBankCohortStats cohortStats,
        SpeakerPurposeCompletionMode completionMode)
    {
        if (!_policy.PrefixHighConfidenceEnabled || completionMode == SpeakerPurposeCompletionMode.SlidingDeferred)
            return SpeakerPrefixObservation.NotApplicable;

        long speechStart = query.HasFocusInterval ? query.FocusStartSample : query.CandidateStartSample;
        long prefixEnd = checked(speechStart + _policy.PrefixHighConfidenceSamples);
        if (prefixEnd > query.CandidateEndSampleExclusive)
            return SpeakerPrefixObservation.NotApplicable;

        var range = new SpeakerSampleRange(speechStart, prefixEnd);
        SpeakerTimelineFailure timelineFailure = _timeline.Classify(query.StreamEpoch, speechStart, prefixEnd);
        if (timelineFailure == SpeakerTimelineFailure.NotYetAvailable)
            return new SpeakerPrefixObservation(SpeakerPrefixObservationState.WaitingForAudio, range, default, false, SpeakerVerificationReason.WaitingForEvidence);
        if (timelineFailure != SpeakerTimelineFailure.None)
            return new SpeakerPrefixObservation(SpeakerPrefixObservationState.Unavailable, range, default, false, SpeakerInferenceScheduler.MapTimelineFailure(timelineFailure));

        if (!_cache.TryGet(query.StreamEpoch, speechStart, prefixEnd, out SpeakerWindowEvidence evidence))
            return new SpeakerPrefixObservation(SpeakerPrefixObservationState.Missing, range, default, false, SpeakerVerificationReason.None);

        switch (evidence.Kind)
        {
            case SpeakerWindowEvidenceKind.Scored when TryResolveScore(evidence, bankKind, bank, policy, competitors, in cohortStats, out SpeakerWindowScore score):
                bool highConfidence = SpeakerProfileMatcher.IsHighConfidence(in score, policy.Threshold, policy.HighConfidenceThreshold);
                return new SpeakerPrefixObservation(SpeakerPrefixObservationState.Scored, range, score, highConfidence, SpeakerVerificationReason.None);

            case SpeakerWindowEvidenceKind.Scored:
                return new SpeakerPrefixObservation(SpeakerPrefixObservationState.Failed, range, default, false, SpeakerVerificationReason.MissingPurposeBank);

            case SpeakerWindowEvidenceKind.Ineligible:
                return new SpeakerPrefixObservation(SpeakerPrefixObservationState.Ineligible, range, default, false, evidence.Reason);

            default:
                return new SpeakerPrefixObservation(SpeakerPrefixObservationState.Failed, range, default, false, evidence.Reason);
        }
    }

    private ISpeakerWindowSelectionStrategy ResolveStrategy(SpeakerVerificationPurpose purpose)
        => purpose == SpeakerVerificationPurpose.Wakeup ? _wakeupStrategy : _recentStrategy;

    internal static SpeakerPurposeCompletionMode ResolveCompletionMode(SpeakerVerificationPurpose purpose)
        => purpose switch
        {
            SpeakerVerificationPurpose.Wakeup => SpeakerPurposeCompletionMode.FixedCandidate,
            SpeakerVerificationPurpose.BargeInCommand => SpeakerPurposeCompletionMode.SlidingRealtime,
            SpeakerVerificationPurpose.SingleTalk => SpeakerPurposeCompletionMode.SlidingDeferred,
            _ => throw new ArgumentOutOfRangeException(nameof(purpose), purpose, null),
        };

    private static SpeakerEvidenceReadSnapshot Failed(SpeakerPurposePolicy policy, SpeakerPurposeCompletionMode completionMode, SpeakerVerificationReason reason)
        => new(policy, completionMode, reason, 0, default, default);
}
