using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Core.Services.SpeakerService;

namespace VoiceBox.Assistant.Modules.Speaker.Policies;

/// <summary>
/// Narrow public verification entry point for independent enrollment confirmation (pure AS-Norm,
/// fail-closed on missing or mismatched cohort). Reuses the exact online
/// <see cref="SpeakerScoringBackend"/> and <see cref="SpeakerDecisionPolicy"/> with zeroed
/// recent-owner prior, session adaptation, and strong-upstream shortcuts so enrollment confirmation
/// stays faithful to cold-start online verification without exposing internal runtime types.
/// </summary>
public static class SpeakerConfirmationEvaluator
{
    public static void ValidateCohort(ISpeakerService speaker, VoiceAssistantSpeakerOptions options)
    {
        ArgumentNullException.ThrowIfNull(speaker);
        ArgumentNullException.ThrowIfNull(options);
        SpeakerScoringOptions scoring = options.Scoring ?? new SpeakerScoringOptions();
        _ = SpeakerAsNormCohort.LoadRequired(speaker, scoring.AsNormCohortPath);
    }

    public static void ValidateBanksForCohort(
        ISpeakerService speaker,
        IReadOnlyDictionary<SpeakerPurposeBank, SpeakerPrototypeBank> banks,
        VoiceAssistantSpeakerOptions options)
    {
        ArgumentNullException.ThrowIfNull(speaker);
        ArgumentNullException.ThrowIfNull(banks);
        ArgumentNullException.ThrowIfNull(options);

        SpeakerScoringOptions scoring = options.Scoring ?? new SpeakerScoringOptions();
        SpeakerAsNormCohort cohort = SpeakerAsNormCohort.LoadRequired(speaker, scoring.AsNormCohortPath);
        _ = cohort.ComputeRequiredBankStats(banks, scoring.AsNormTopK, scoring.AsNormMinStd);
    }

    public static bool EvaluateWindow(
        ISpeakerService speaker,
        SpeakerPrototypeBank bank,
        ReadOnlySpan<float> embedding,
        VoiceAssistantSpeakerOptions options,
        out float reported)
    {
        ArgumentNullException.ThrowIfNull(speaker);
        ArgumentNullException.ThrowIfNull(bank);
        ArgumentNullException.ThrowIfNull(options);
        if (!bank.IsUsable)
            throw new InvalidOperationException("Speaker prototype bank needs at least two prototypes and a centroid.");

        var purposes = new SpeakerPurposeSet(Wakeup: false, BargeInCommand: false, SingleTalk: true);
        SpeakerVerificationPolicy policy = SpeakerVerificationPolicy.Create(speaker, options, speaker.SampleRate, audioChannels: 1, purposes);
        SpeakerAsNormCohort cohort = SpeakerAsNormCohort.LoadRequired(speaker, policy.Scoring.AsNormCohortPath);
        if (!cohort.TryComputeBankStats(bank, policy.Scoring.AsNormTopK, policy.Scoring.AsNormMinStd, out SpeakerAsNormBankStats? bankStats)
            || bankStats is null)
        {
            throw new InvalidOperationException($"Failed to compute AS-Norm cohort statistics for enrollment bank against cohort '{cohort.CohortId}'.");
        }

        if (embedding.Length != bank.Centroid.Length
            || !SpeakerEmbeddingMath.IsFiniteNonZero(embedding)
            || !cohort.TryComputeStats(embedding, policy.Scoring.AsNormTopK, policy.Scoring.AsNormMinStd, out SpeakerAsNormStats testStats))
        {
            reported = float.NaN;
            return false;
        }

        SpeakerWindowScore score = SpeakerScoringBackend.Score(
            embedding,
            in testStats,
            bank,
            bankStats,
            cohort,
            policy.Confirmation.Threshold,
            policy.Confirmation.IndeterminateScoreMargin,
            policy.Scoring,
            competitors: null,
            speechDurationSeconds: 0.5f,
            meanNearEndProbability: float.NaN,
            isDoubleTalkContext: false);
        if (!score.IsFinite)
        {
            reported = float.NaN;
            return false;
        }

        reported = score.Reported;
        return score.IsMatch(policy.Confirmation.Threshold);
    }

    public static SpeakerConfirmationEvaluation EvaluateEmbeddings(
        ISpeakerService speaker,
        SpeakerPrototypeBank bank,
        IReadOnlyList<float[]> windowEmbeddings,
        VoiceAssistantSpeakerOptions options,
        bool isDoubleTalkContext = false)
    {
        ArgumentNullException.ThrowIfNull(speaker);
        ArgumentNullException.ThrowIfNull(bank);
        ArgumentNullException.ThrowIfNull(windowEmbeddings);
        ArgumentNullException.ThrowIfNull(options);
        if (!bank.IsUsable)
            throw new InvalidOperationException("Speaker prototype bank needs at least two prototypes and a centroid.");

        var purposes = new SpeakerPurposeSet(Wakeup: false, BargeInCommand: isDoubleTalkContext, SingleTalk: !isDoubleTalkContext);
        SpeakerVerificationPolicy policy = SpeakerVerificationPolicy.Create(speaker, options, speaker.SampleRate, audioChannels: 1, purposes);
        SpeakerPurposePolicy confirm = policy.Confirmation;
        SpeakerAsNormCohort cohort = SpeakerAsNormCohort.LoadRequired(speaker, policy.Scoring.AsNormCohortPath);
        if (!cohort.TryComputeBankStats(bank, policy.Scoring.AsNormTopK, policy.Scoring.AsNormMinStd, out SpeakerAsNormBankStats? bankStats)
            || bankStats is null)
        {
            throw new InvalidOperationException($"Failed to compute AS-Norm cohort statistics for enrollment bank against cohort '{cohort.CohortId}'.");
        }

        int matched = 0;
        int observed = 0;
        float bestScore = float.NegativeInfinity;
        float windowDurationSec = policy.WindowSamples / (float)policy.SampleRate;
        for (int i = 0; i < windowEmbeddings.Count; i++)
        {
            float[] emb = windowEmbeddings[i];
            if (emb is null
                || emb.Length != bank.Centroid.Length
                || !SpeakerEmbeddingMath.IsFiniteNonZero(emb)
                || !cohort.TryComputeStats(emb, policy.Scoring.AsNormTopK, policy.Scoring.AsNormMinStd, out SpeakerAsNormStats testStats))
            {
                continue;
            }

            SpeakerWindowScore score = SpeakerScoringBackend.Score(
                emb,
                in testStats,
                bank,
                bankStats,
                cohort,
                confirm.Threshold,
                confirm.IndeterminateScoreMargin,
                policy.Scoring,
                competitors: null,
                windowDurationSec,
                float.NaN,
                isDoubleTalkContext);
            if (!score.IsFinite)
                continue;

            observed++;
            if (score.Reported > bestScore)
                bestScore = score.Reported;
            if (score.IsMatch(confirm.Threshold))
                matched++;
        }

        int requiredMatches = observed > 0 ? Math.Min(observed, Math.Max(1, confirm.RequiredMatches)) : confirm.RequiredMatches;
        bool passed = observed > 0 && matched >= requiredMatches;
        return new SpeakerConfirmationEvaluation(
            passed,
            float.IsFinite(bestScore) ? bestScore : float.NaN,
            confirm.Threshold,
            observed,
            matched,
            requiredMatches,
            passed ? nameof(SpeakerVerificationReason.MajorityMatch) : nameof(SpeakerVerificationReason.MajorityMismatch));
    }

    public static SpeakerConfirmationEvaluation Evaluate(
        ISpeakerService speaker,
        SpeakerPrototypeBank bank,
        IReadOnlyList<float[]> speechRuns,
        VoiceAssistantSpeakerOptions options,
        bool isDoubleTalkContext = false,
        SpeakerPrototypeBank? secondaryBank = null)
    {
        ArgumentNullException.ThrowIfNull(speaker);
        ArgumentNullException.ThrowIfNull(bank);
        ArgumentNullException.ThrowIfNull(speechRuns);
        ArgumentNullException.ThrowIfNull(options);
        if (!bank.IsUsable)
            throw new InvalidOperationException("Speaker prototype bank needs at least two prototypes and a centroid.");

        var purposes = new SpeakerPurposeSet(Wakeup: false, BargeInCommand: isDoubleTalkContext, SingleTalk: !isDoubleTalkContext);
        SpeakerVerificationPolicy policy = SpeakerVerificationPolicy.Create(speaker, options, speaker.SampleRate, audioChannels: 1, purposes);
        SpeakerPurposePolicy confirm = policy.Confirmation;
        SpeakerAsNormCohort cohort = SpeakerAsNormCohort.LoadRequired(speaker, policy.Scoring.AsNormCohortPath);
        if (!cohort.TryComputeBankStats(bank, policy.Scoring.AsNormTopK, policy.Scoring.AsNormMinStd, out SpeakerAsNormBankStats? primaryBankStats)
            || primaryBankStats is null)
        {
            throw new InvalidOperationException($"Failed to compute AS-Norm cohort statistics for enrollment bank against cohort '{cohort.CohortId}'.");
        }

        SpeakerAsNormBankStats? secondaryBankStats = null;
        if (secondaryBank is not null && !ReferenceEquals(secondaryBank, bank) && secondaryBank.IsUsable)
        {
            if (!cohort.TryComputeBankStats(secondaryBank, policy.Scoring.AsNormTopK, policy.Scoring.AsNormMinStd, out secondaryBankStats)
                || secondaryBankStats is null)
            {
                throw new InvalidOperationException($"Failed to compute AS-Norm cohort statistics for secondary bank against cohort '{cohort.CohortId}'.");
            }
        }

        var qualityEvaluator = new SpeakerWindowQualityEvaluator(policy.MinFrameRms, policy.SampleRate);

        int windowSamples = policy.WindowSamples;
        int hopSamples = policy.HopSamples;
        int totalSpeechSamples = 0;
        var scoredEmbeddings = new List<float[]>();
        var scoredWeights = new List<float>();
        var scoredRanges = new List<SpeakerSampleRange>();

        int matched = 0, rejected = 0, ambiguous = 0, ineligible = 0, failed = 0;
        bool hasBestScore = false;
        SpeakerWindowScore bestWindowScore = default;
        bool hasLatestScored = false;
        bool latestScoredMatched = false;
        bool latestScoredHighConfidence = false;
        SpeakerSampleRange latestScoredRange = SpeakerSampleRange.Empty;
        SpeakerWindowScore latestScoredScore = default;
        SpeakerSampleRange firstMatchedRange = SpeakerSampleRange.Empty;
        SpeakerSampleRange latestMatchedRange = SpeakerSampleRange.Empty;
        SpeakerSampleRange firstRejectedRange = SpeakerSampleRange.Empty;
        SpeakerSampleRange latestRejectedRange = SpeakerSampleRange.Empty;
        SpeakerVerificationReason latestFailure = SpeakerVerificationReason.None;
        float overlapRatio = Math.Clamp(hopSamples / (float)Math.Max(1, windowSamples), 0.2f, 1f);
        float windowLlrSum = 0f;
        int scoredOrdinal = 0;

        long cursorSample = 0;
        float[]? longestEligibleRun = null;
        long longestRunStart = 0;
        for (int r = 0; r < speechRuns.Count; r++)
        {
            float[] run = speechRuns[r];
            if (run is null || run.Length == 0)
                continue;

            SpeakerWindowQuality runQuality = qualityEvaluator.Evaluate(run);
            if (runQuality.AllFinite)
            {
                totalSpeechSamples += runQuality.SpeechSamples;
                if (runQuality.SpeechSamples >= policy.Scoring.MinCompactedSpeechSamples
                    && (longestEligibleRun is null || run.Length > longestEligibleRun.Length))
                {
                    longestEligibleRun = run;
                    longestRunStart = cursorSample;
                }
            }

            if (run.Length >= windowSamples)
            {
                for (int start = 0; start + windowSamples <= run.Length; start += hopSamples)
                {
                    ReadOnlySpan<float> slice = run.AsSpan(start, windowSamples);
                    SpeakerWindowQuality sliceQuality = qualityEvaluator.Evaluate(slice);
                    if (!qualityEvaluator.IsEligible(in sliceQuality))
                    {
                        ineligible++;
                        continue;
                    }

                    float[] embedding = speaker.ExtractEmbedding(slice);
                    if (embedding is null
                        || embedding.Length != bank.Centroid.Length
                        || !SpeakerEmbeddingMath.TryNormalizeInPlace(embedding)
                        || !cohort.TryComputeStats(embedding, policy.Scoring.AsNormTopK, policy.Scoring.AsNormMinStd, out SpeakerAsNormStats testStats))
                    {
                        failed++;
                        latestFailure = SpeakerVerificationReason.InvalidEmbedding;
                        continue;
                    }

                    var range = new SpeakerSampleRange(cursorSample + start, cursorSample + start + windowSamples);
                    float durationSec = sliceQuality.SpeechSamples / (float)policy.SampleRate;
                    SpeakerWindowScore score = ScoreAcrossBanks(
                        embedding,
                        in testStats,
                        bank,
                        primaryBankStats,
                        secondaryBank,
                        secondaryBankStats,
                        cohort,
                        confirm,
                        policy.Scoring,
                        durationSec,
                        isDoubleTalkContext);
                    if (!score.IsFinite)
                    {
                        failed++;
                        latestFailure = SpeakerVerificationReason.InvalidEmbedding;
                        continue;
                    }

                    hasLatestScored = true;
                    latestScoredRange = range;
                    latestScoredScore = score;
                    latestScoredMatched = false;
                    latestScoredHighConfidence = false;
                    if (!hasBestScore || score.Reported > bestWindowScore.Reported)
                    {
                        hasBestScore = true;
                        bestWindowScore = score;
                    }

                    windowLlrSum += scoredOrdinal == 0 ? score.LogLikelihoodRatio : overlapRatio * score.LogLikelihoodRatio;
                    scoredOrdinal++;
                    scoredEmbeddings.Add(embedding);
                    scoredWeights.Add(Math.Max(0.1f, score.QualityWeight));
                    scoredRanges.Add(range);

                    if (score.IsMatch(confirm.Threshold))
                    {
                        matched++;
                        if (!firstMatchedRange.IsValid)
                            firstMatchedRange = range;
                        latestMatchedRange = range;
                        latestScoredMatched = true;
                        latestScoredHighConfidence = score.IsHighConfidence(confirm.Threshold, confirm.HighConfidenceThreshold);
                    }
                    else if (score.IsRejected(confirm.Threshold, confirm.IndeterminateScoreMargin))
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
                }
            }

            cursorSample += run.Length + windowSamples;
        }

        bool hasFusedScore = false;
        SpeakerWindowScore fusedScore = default;
        bool fusedIsMatch = false;
        bool fusedIsHighConfidence = false;
        if (scoredEmbeddings.Count >= 2)
        {
            var fused = new float[bank.Centroid.Length];
            if (SpeakerEmbeddingMath.TryWeightedNormalizedMean(scoredEmbeddings.ToArray(), scoredWeights.ToArray(), fused)
                && cohort.TryComputeStats(fused, policy.Scoring.AsNormTopK, policy.Scoring.AsNormMinStd, out SpeakerAsNormStats fusedStats))
            {
                float fusedDurationSec = Math.Min(policy.Scoring.MaxEvaluationWindowSamples, totalSpeechSamples) / (float)policy.SampleRate;
                fusedScore = ScoreAcrossBanks(
                    fused,
                    in fusedStats,
                    bank,
                    primaryBankStats,
                    secondaryBank,
                    secondaryBankStats,
                    cohort,
                    confirm,
                    policy.Scoring,
                    fusedDurationSec,
                    isDoubleTalkContext);
                hasFusedScore = fusedScore.IsFinite;
                if (hasFusedScore)
                {
                    fusedIsMatch = fusedScore.IsMatch(confirm.Threshold);
                    fusedIsHighConfidence = fusedScore.IsHighConfidence(confirm.Threshold, confirm.HighConfidenceThreshold);
                    if (!hasBestScore || fusedScore.Reported > bestWindowScore.Reported)
                    {
                        hasBestScore = true;
                        bestWindowScore = fusedScore;
                    }
                }
            }
        }

        SpeakerCompactedObservation compacted = SpeakerCompactedObservation.NotApplicable;
        if (longestEligibleRun is not null)
        {
            int compactedLen = Math.Min(longestEligibleRun.Length, policy.Scoring.MaxEvaluationWindowSamples);
            ReadOnlySpan<float> compactedSlice = longestEligibleRun.AsSpan(0, compactedLen);
            SpeakerWindowQuality compactedQuality = qualityEvaluator.Evaluate(compactedSlice);
            if (qualityEvaluator.IsEligible(in compactedQuality))
            {
                float[] compactedEmb = speaker.ExtractEmbedding(compactedSlice);
                if (compactedEmb is not null
                    && compactedEmb.Length == bank.Centroid.Length
                    && SpeakerEmbeddingMath.TryNormalizeInPlace(compactedEmb)
                    && cohort.TryComputeStats(compactedEmb, policy.Scoring.AsNormTopK, policy.Scoring.AsNormMinStd, out SpeakerAsNormStats compactedStats))
                {
                    float compactedSec = compactedQuality.SpeechSamples / (float)policy.SampleRate;
                    SpeakerWindowScore compactedScore = ScoreAcrossBanks(
                        compactedEmb,
                        in compactedStats,
                        bank,
                        primaryBankStats,
                        secondaryBank,
                        secondaryBankStats,
                        cohort,
                        confirm,
                        policy.Scoring,
                        compactedSec,
                        isDoubleTalkContext);
                    if (compactedScore.IsFinite)
                    {
                        bool isFullWindow = compactedQuality.SpeechSamples >= windowSamples;
                        bool isMatch = compactedScore.IsMatch(confirm.Threshold);
                        bool isHc = isFullWindow && compactedScore.IsHighConfidence(confirm.Threshold, confirm.HighConfidenceThreshold);
                        bool isRej = !isMatch && compactedScore.IsRejected(confirm.Threshold, confirm.IndeterminateScoreMargin);
                        var compactedRange = new SpeakerSampleRange(longestRunStart, longestRunStart + compactedLen);
                        compacted = new SpeakerCompactedObservation(
                            SpeakerCompactedObservationState.Scored,
                            compactedRange,
                            isDoubleTalkContext ? SpeakerInferenceMode.CompactedNearEnd : SpeakerInferenceMode.CompactedClean,
                            compactedQuality.SpeechSamples,
                            compactedScore,
                            isMatch,
                            isHc,
                            isRej,
                            SpeakerVerificationReason.None,
                            HasEchoMasking: false,
                            IsFullWindow: isFullWindow);
                        if (!hasBestScore || compactedScore.Reported > bestWindowScore.Reported)
                        {
                            hasBestScore = true;
                            bestWindowScore = compactedScore;
                        }
                    }
                }
            }
        }

        float cumulativeLlr = compacted.State == SpeakerCompactedObservationState.Scored
            ? compacted.Score.LogLikelihoodRatio
            : hasFusedScore ? fusedScore.LogLikelihoodRatio : windowLlrSum;
        long latestEvalStart = scoredRanges.Count > 0 ? scoredRanges[^1].StartSample : 0;

        var summary = new SpeakerEvidenceSummary(
            matched,
            rejected,
            ambiguous,
            MissingWindows: 0,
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
            NextMissingWindow: SpeakerSampleRange.Empty,
            latestFailure,
            latestEvalStart,
            compacted,
            hasFusedScore,
            fusedScore,
            fusedIsMatch,
            fusedIsHighConfidence,
            cumulativeLlr,
            HasEchoDominatedEvidence: false,
            LatestScoredEchoDominated: false,
            LatestScoredScore: latestScoredScore,
            HasLatestScoredScore: hasLatestScored);

        int fullCoverageSpeech = checked((int)Math.Min(
            policy.Scoring.MaxEvaluationWindowSamples,
            windowSamples + (long)Math.Max(0, confirm.RequiredMatches - 1) * hopSamples));
        var progress = new SpeakerCandidateProgress(
            InputComplete: true,
            RingCaughtUp: true,
            SpeechSamples: totalSpeechSamples,
            SpeechSufficient: totalSpeechSamples >= confirm.MinimumSpeechSamples,
            SelectedWindowCount: scoredEmbeddings.Count,
            TargetWindowCount: confirm.WindowCount,
            RequiredEvidenceEnd: cursorSample,
            HasFocusInterval: false,
            StrongUpstreamEvidence: false,
            HasRecentOwnerPrior: false,
            ActiveCandidateJob: SpeakerSampleRange.Empty,
            FullCoverageSpeechSamples: fullCoverageSpeech);

        SpeakerEvaluationDecision decision = SpeakerDecisionPolicy.Decide(in progress, in summary, confirm, SpeakerPurposeCompletionMode.FixedCandidate);
        float reportedScore = decision.HasReportedScore ? decision.Score : (hasBestScore ? bestWindowScore.Reported : float.NaN);
        return new SpeakerConfirmationEvaluation(
            decision.Status == SpeakerVerificationStatus.Match,
            reportedScore,
            confirm.Threshold,
            summary.ObservedWindows,
            summary.MatchedWindows,
            decision.RequiredMatches,
            decision.Reason.ToString());
    }

    private static SpeakerWindowScore ScoreAcrossBanks(
        ReadOnlySpan<float> embedding,
        in SpeakerAsNormStats testStats,
        SpeakerPrototypeBank primaryBank,
        SpeakerAsNormBankStats primaryBankStats,
        SpeakerPrototypeBank? secondaryBank,
        SpeakerAsNormBankStats? secondaryBankStats,
        SpeakerAsNormCohort cohort,
        SpeakerPurposePolicy confirm,
        SpeakerScoringPolicy scoring,
        float durationSec,
        bool isDoubleTalkContext)
    {
        SpeakerWindowScore best = SpeakerScoringBackend.Score(
            embedding,
            in testStats,
            primaryBank,
            primaryBankStats,
            cohort,
            confirm.Threshold,
            confirm.IndeterminateScoreMargin,
            scoring,
            competitors: null,
            durationSec,
            float.NaN,
            isDoubleTalkContext);

        if (secondaryBank is not null
            && secondaryBankStats is { IsValid: true }
            && !ReferenceEquals(secondaryBank, primaryBank)
            && secondaryBank.IsUsable
            && secondaryBank.Centroid.Length == embedding.Length)
        {
            SpeakerWindowScore alt = SpeakerScoringBackend.Score(
                embedding,
                in testStats,
                secondaryBank,
                secondaryBankStats,
                cohort,
                confirm.Threshold,
                confirm.IndeterminateScoreMargin,
                scoring,
                competitors: null,
                durationSec,
                float.NaN,
                isDoubleTalkContext);
            if (alt.IsFinite && (!best.IsFinite || alt.Reported > best.Reported))
                best = alt;
        }

        return best;
    }
}
