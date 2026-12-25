using VoiceBox.Assistant.Modules.Speaker.Models;

namespace VoiceBox.Assistant.Modules.Speaker.Policies;

/// <summary>
/// Pure static functional core for speaker verification decisions and lossless
/// <see cref="SpeakerVerificationResult"/> assembly. Combines compacted growing-window evaluation,
/// quality-weighted multi-window embedding fusion, echo-dominance rejection, and continuous SPRT LLR
/// acceptance/rejection with zero mutable state or runtime dependencies.
/// </summary>
internal static class SpeakerDecisionPolicy
{
    public static SpeakerEvaluationDecision Decide(
        in SpeakerCandidateProgress progress,
        in SpeakerEvidenceSummary summary,
        SpeakerPurposePolicy policy,
        SpeakerPurposeCompletionMode completionMode,
        SpeakerVerificationReason readFailure = SpeakerVerificationReason.None)
    {
        ArgumentNullException.ThrowIfNull(policy);

        if (readFailure != SpeakerVerificationReason.None)
            return SpeakerEvaluationDecision.Unavailable(readFailure, policy.RequiredMatches);

        bool speechSufficientOrFocus = progress.SpeechSufficient || progress.HasFocusInterval;
        bool hasCompactedScored = summary.Compacted.State == SpeakerCompactedObservationState.Scored;
        int fullCoverageSpeech = progress.FullCoverageSpeechSamples > 0 ? progress.FullCoverageSpeechSamples : policy.MinimumSpeechSamples;

        bool canRecoverLeadingEchoHc = completionMode == SpeakerPurposeCompletionMode.SlidingRealtime
            && summary.HasEchoDominatedEvidence
            && summary.RejectedWindows <= 1
            && !summary.LatestScoredEchoDominated
            && !(hasCompactedScored && summary.Compacted.Score.IsEchoDominated)
            && (summary.LatestScoredHighConfidence || (hasCompactedScored && summary.Compacted.IsHighConfidence));
        if (((summary.RejectedWindows == 0 && !summary.HasEchoDominatedEvidence) || canRecoverLeadingEchoHc) && speechSufficientOrFocus &&
            TrySelectPositiveSource(
                in summary,
                hasCompactedScored,
                requireHighConfidence: true,
                allowSubWindowCompacted: false,
                out SpeakerSampleRange hcRange,
                out long hcPriorEnd,
                out SpeakerWindowScore hcScore))
        {
            return SpeakerEvaluationDecision.Match(SpeakerVerificationReason.HighConfidenceMatch, requiredMatches: 1, hcRange, hcPriorEnd, hcScore, highConfidence: true);
        }

        bool strongUpstream = policy.AllowStrongUpstreamOneVote && progress.StrongUpstreamEvidence;
        bool recentOwnerPrior = progress.HasRecentOwnerPrior;
        bool allowSubWindowOneVote = progress.CandidateExhausted || strongUpstream;
        if (summary.RejectedWindows == 0 && !summary.HasEchoDominatedEvidence && (strongUpstream || recentOwnerPrior) && speechSufficientOrFocus &&
            TrySelectPositiveSource(
                in summary,
                hasCompactedScored,
                requireHighConfidence: false,
                allowSubWindowOneVote,
                out SpeakerSampleRange pRange,
                out long pPriorEnd,
                out SpeakerWindowScore pScore))
        {
            return SpeakerEvaluationDecision.Match(
                strongUpstream ? SpeakerVerificationReason.StrongUpstreamMatch : SpeakerVerificationReason.RecentOwnerPriorMatch,
                requiredMatches: 1,
                pRange,
                pPriorEnd,
                pScore,
                usedStrongUpstream: strongUpstream,
                usedRecentOwnerPrior: !strongUpstream && recentOwnerPrior);
        }

        if ((strongUpstream || recentOwnerPrior)
            && speechSufficientOrFocus
            && hasCompactedScored
            && (summary.Compacted.IsFullWindow || allowSubWindowOneVote)
            && summary.Compacted.HasEchoMasking
            && summary.Compacted.IsMatch
            && !summary.Compacted.Score.IsEchoDominated)
        {
            return SpeakerEvaluationDecision.Match(
                strongUpstream ? SpeakerVerificationReason.StrongUpstreamMatch : SpeakerVerificationReason.RecentOwnerPriorMatch,
                requiredMatches: 1,
                summary.Compacted.Range,
                summary.Compacted.Range.EndSampleExclusive,
                summary.Compacted.Score,
                usedStrongUpstream: strongUpstream,
                usedRecentOwnerPrior: !strongUpstream && recentOwnerPrior);
        }

        bool majorityEchoSafe = !summary.HasEchoDominatedEvidence
            || (summary.LatestScoredMatched && !summary.LatestScoredEchoDominated && !(hasCompactedScored && summary.Compacted.Score.IsEchoDominated));
        if (summary.MatchedWindows >= policy.RequiredMatches && progress.SpeechSufficient && majorityEchoSafe)
        {
            SpeakerSampleRange supporting = CombineRange(summary.FirstMatchedRange, summary.LatestMatchedRange, summary.LatestScoredRange);
            long priorEnd = summary.LatestMatchedRange.IsValid ? summary.LatestMatchedRange.EndSampleExclusive : supporting.EndSampleExclusive;
            return SpeakerEvaluationDecision.Match(SpeakerVerificationReason.MajorityMatch, policy.RequiredMatches, supporting, priorEnd, summary.BestWindowScore);
        }

        if (hasCompactedScored && summary.Compacted.IsMatch && speechSufficientOrFocus && !summary.Compacted.Score.IsEchoDominated)
        {
            float earlyLlrTarget = summary.Compacted.HasEchoMasking || progress.HasFocusInterval ? 1.0f : 1.35f;
            bool sufficientCompactedEvidence = progress.CandidateExhausted
                || summary.Compacted.CompactedSpeechSamples >= fullCoverageSpeech
                || summary.MatchedWindows >= policy.RequiredMatches
                || (summary.Compacted.IsFullWindow && summary.Compacted.Score.LogLikelihoodRatio >= earlyLlrTarget);
            if (sufficientCompactedEvidence)
                return SpeakerEvaluationDecision.Match(SpeakerVerificationReason.CompactedUtteranceMatch, requiredMatches: 1, summary.Compacted.Range, summary.Compacted.Range.EndSampleExclusive, summary.Compacted.Score);
        }

        if (summary.HasFusedScore
            && summary.FusedIsMatch
            && summary.ObservedWindows >= policy.RequiredMatches
            && summary.RejectedWindows == 0
            && !summary.HasEchoDominatedEvidence
            && progress.SpeechSufficient
            && summary.CumulativeLlr >= 0f)
        {
            SpeakerSampleRange supporting = CombineRange(summary.FirstMatchedRange, summary.LatestMatchedRange, summary.LatestScoredRange);
            return SpeakerEvaluationDecision.Match(SpeakerVerificationReason.AggregatedMatch, policy.RequiredMatches, supporting, supporting.EndSampleExclusive, summary.FusedScore);
        }

        if (CanRejectBeforeExhausted(completionMode) || progress.CandidateExhausted)
        {
            if (hasCompactedScored && summary.Compacted.Score.IsEchoDominated && summary.MatchedWindows == 0)
                return SpeakerEvaluationDecision.Mismatch(SpeakerVerificationReason.EchoDominatedMismatch, requiredMatches: 1, summary.Compacted.Range, summary.Compacted.Score);

            if (summary.RejectedWindows >= policy.RequiredMatches
                && summary.MatchedWindows == 0
                && (progress.CandidateExhausted || progress.SpeechSufficient)
                && summary.Compacted.State != SpeakerCompactedObservationState.Missing
                && !(hasCompactedScored && summary.Compacted.IsMatch))
            {
                SpeakerSampleRange supporting = CombineRange(summary.FirstRejectedRange, summary.LatestRejectedRange, summary.LatestScoredRange);
                return SpeakerEvaluationDecision.Mismatch(
                    summary.HasEchoDominatedEvidence ? SpeakerVerificationReason.EchoDominatedMismatch : SpeakerVerificationReason.MajorityMismatch,
                    policy.RequiredMatches,
                    supporting,
                    summary.BestWindowScore);
            }

            if (hasCompactedScored
                && summary.Compacted.IsRejected
                && summary.MatchedWindows == 0
                && progress.SpeechSufficient
                && (summary.Compacted.HasEchoMasking || summary.MissingWindows == 0)
                && (progress.CandidateExhausted || summary.Compacted.CompactedSpeechSamples >= fullCoverageSpeech))
            {
                return SpeakerEvaluationDecision.Mismatch(
                    summary.Compacted.Score.IsEchoDominated ? SpeakerVerificationReason.EchoDominatedMismatch : SpeakerVerificationReason.MajorityMismatch,
                    requiredMatches: 1,
                    summary.Compacted.Range,
                    summary.Compacted.Score);
            }
        }

        if (progress.ActiveCandidateJob.IsValid)
            return SpeakerEvaluationDecision.WaitForExistingInference(progress.ActiveCandidateJob);

        if (summary.Compacted.State == SpeakerCompactedObservationState.Missing && summary.Compacted.HasEchoMasking && summary.Compacted.Range.IsValid)
            return SpeakerEvaluationDecision.ScheduleInference(summary.Compacted.Range, summary.Compacted.Mode);

        if (summary.NextMissingWindow.IsValid)
            return SpeakerEvaluationDecision.ScheduleInference(summary.NextMissingWindow, SpeakerInferenceMode.RawWindow);

        if (summary.Compacted.State == SpeakerCompactedObservationState.Missing && summary.Compacted.Range.IsValid)
            return SpeakerEvaluationDecision.ScheduleInference(summary.Compacted.Range, summary.Compacted.Mode);

        if (!progress.GeometryComplete && !progress.CandidateExhausted)
            return SpeakerEvaluationDecision.WaitForAudio(progress.SpeechSufficient ? SpeakerVerificationReason.WaitingForEvidence : SpeakerVerificationReason.CollectingCandidate);

        if (!progress.SpeechSufficient && !progress.CandidateExhausted)
            return SpeakerEvaluationDecision.WaitForAudio(SpeakerVerificationReason.CollectingCandidate);

        if (progress.GeometryComplete && !progress.CandidateExhausted && KeepsSlidingWhileOpen(completionMode))
            return SpeakerEvaluationDecision.WaitForAudio(SpeakerVerificationReason.WaitingForEvidence);

        if (summary.ObservedWindows == 0 && !hasCompactedScored && (summary.FailedWindows > 0 || summary.Compacted.State == SpeakerCompactedObservationState.Failed))
        {
            SpeakerVerificationReason failure = summary.Compacted.State == SpeakerCompactedObservationState.Failed ? summary.Compacted.FailureReason : summary.LatestFailureReason;
            return SpeakerEvaluationDecision.Unavailable(failure == SpeakerVerificationReason.None ? SpeakerVerificationReason.ProviderError : failure, policy.RequiredMatches);
        }

        if (hasCompactedScored
            && summary.Compacted.IsRejected
            && summary.MatchedWindows == 0
            && (summary.Compacted.Score.IsEchoDominated || progress.SpeechSufficient))
        {
            return SpeakerEvaluationDecision.Mismatch(
                summary.Compacted.Score.IsEchoDominated ? SpeakerVerificationReason.EchoDominatedMismatch : SpeakerVerificationReason.MajorityMismatch,
                requiredMatches: 1,
                summary.Compacted.Range,
                summary.Compacted.Score);
        }

        if (summary.RejectedWindows > summary.MatchedWindows && summary.RejectedWindows > 0)
        {
            SpeakerSampleRange supporting = CombineRange(summary.FirstRejectedRange, summary.LatestRejectedRange, summary.LatestScoredRange);
            return SpeakerEvaluationDecision.Mismatch(
                summary.HasEchoDominatedEvidence ? SpeakerVerificationReason.EchoDominatedMismatch : SpeakerVerificationReason.MajorityMismatch,
                policy.RequiredMatches,
                supporting,
                summary.BestWindowScore);
        }

        return SpeakerEvaluationDecision.InsufficientEvidence(
            progress.SpeechSufficient ? SpeakerVerificationReason.AmbiguousEvidence : SpeakerVerificationReason.InsufficientSpeech,
            policy.RequiredMatches,
            summary.HasBestScore,
            summary.BestWindowScore);
    }

    public static SpeakerEvaluationDecision ResolveScheduleReceipt(
        in SpeakerCandidateProgress progress,
        in SpeakerEvidenceSummary summary,
        SpeakerPurposePolicy policy,
        SpeakerPurposeCompletionMode completionMode,
        in SpeakerScheduleReceipt receipt)
    {
        ArgumentNullException.ThrowIfNull(policy);

        return receipt.Result switch
        {
            SpeakerScheduleResult.Queued => SpeakerEvaluationDecision.WaitForExistingInference(receipt.PendingWindow),
            SpeakerScheduleResult.AlreadyKnown when receipt.HasPendingWindow => SpeakerEvaluationDecision.WaitForExistingInference(receipt.PendingWindow),
            SpeakerScheduleResult.CandidateBusy => SpeakerEvaluationDecision.WaitForExistingInference(receipt.PendingWindow),
            SpeakerScheduleResult.Stopped => SpeakerEvaluationDecision.Unavailable(SpeakerVerificationReason.RuntimeStopping, policy.RequiredMatches),
            SpeakerScheduleResult.Overloaded => MapOverload(in progress, in summary, policy, completionMode),
            _ => SpeakerEvaluationDecision.WaitForExistingInference(SpeakerSampleRange.Empty),
        };
    }

    /// <summary>
    /// Lossless assembly from a decision + read snapshot into the final <see cref="SpeakerVerificationResult"/>,
    /// preserving all diagnostic, pending-window, confidence, prior, LLR, competitor, and orthogonal fields.
    /// </summary>
    public static SpeakerVerificationResult BuildResult(
        in SpeakerEvidenceQuery query,
        in SpeakerEvidenceReadSnapshot read,
        in SpeakerEvaluationDecision decision,
        out long priorEvidenceEnd)
    {
        priorEvidenceEnd = 0;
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
                CompetitorScore = summary.HasBestScore ? summary.BestWindowScore.CompetitorScore : float.NaN,
                OrthogonalOwnerScore = summary.HasBestScore ? summary.BestWindowScore.OrthogonalOwnerScore : float.NaN,
                RawCosineScore = summary.HasBestScore ? summary.BestWindowScore.RawCosineScore : float.NaN,
            };
        }

        switch (decision.Status)
        {
            case SpeakerVerificationStatus.Match:
            case SpeakerVerificationStatus.Mismatch:
                bool isMatch = decision.Status == SpeakerVerificationStatus.Match;
                long evidenceStart = decision.SupportingRange.IsValid ? decision.SupportingRange.StartSample : query.CandidateStartSample;
                long evidenceEnd = decision.SupportingRange.IsValid ? decision.SupportingRange.EndSampleExclusive : query.CandidateEndSampleExclusive;
                if (isMatch)
                    priorEvidenceEnd = decision.PriorEvidenceEnd > 0 ? decision.PriorEvidenceEnd : evidenceEnd;

                return new SpeakerVerificationResult(
                    decision.Status,
                    decision.Score,
                    policy.Threshold,
                    query.StreamEpoch,
                    evidenceStart,
                    evidenceEnd,
                    decision.Reason,
                    summary.ObservedWindows,
                    summary.MatchedWindows,
                    decision.RequiredMatches,
                    isMatch && decision.HighConfidenceMatch,
                    summary.AmbiguousWindows,
                    summary.RejectedWindows,
                    summary.InvalidWindows,
                    isMatch && decision.UsedStrongUpstreamEvidence,
                    isMatch && decision.UsedRecentOwnerPrior,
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
                    RawCosineScore: decision.ReportedScore.RawCosineScore);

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
                    CompetitorScore = decision.HasReportedScore ? decision.ReportedScore.CompetitorScore : float.NaN,
                    OrthogonalOwnerScore = decision.HasReportedScore ? decision.ReportedScore.OrthogonalOwnerScore : float.NaN,
                    RawCosineScore = decision.HasReportedScore ? decision.ReportedScore.RawCosineScore : float.NaN,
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

    public static bool ShouldRequestCompactedObservation(
        SpeakerPurposePolicy policy,
        SpeakerPurposeCompletionMode completionMode,
        int windowSamples,
        int maxEvaluationWindowSamples,
        int selectedWindowCount,
        int matched,
        int rejected,
        int ambiguous,
        int ineligible,
        bool latestScoredHighConfidence,
        bool fusedMatched,
        long availableSpan,
        long segmentSpan,
        bool candidateExhausted,
        bool hasEchoMasking,
        in SpeakerCompactedSpeechMetrics speechMetrics)
    {
        bool alreadyDecisivelyMatched = (latestScoredHighConfidence && rejected == 0) || matched >= policy.RequiredMatches || (fusedMatched && rejected == 0);
        if (alreadyDecisivelyMatched)
            return false;

        bool isShortUtterance = selectedWindowCount == 0;
        bool hasSilenceDilution = speechMetrics.SilenceSamples > 0
            && (ineligible > 0 || (candidateExhausted && matched == 0) || (matched == 0 && speechMetrics.SilenceSamples * 4L >= availableSpan));
        int growingMinSpeech = Math.Min(maxEvaluationWindowSamples, windowSamples * 2);
        bool isGrowingUtterance = speechMetrics.CompactedSpeechSamples >= growingMinSpeech
            && segmentSpan >= growingMinSpeech
            && (candidateExhausted || matched > 0 || ambiguous > 0 || selectedWindowCount >= policy.WindowCount);

        bool alreadyClearlyRejected = rejected >= policy.RequiredMatches
            && matched == 0
            && !hasEchoMasking
            && !hasSilenceDilution
            && (completionMode != SpeakerPurposeCompletionMode.SlidingDeferred || candidateExhausted);
        if (alreadyClearlyRejected)
            return false;

        return isShortUtterance || hasEchoMasking || hasSilenceDilution || isGrowingUtterance;
    }

    private static bool TrySelectPositiveSource(
        in SpeakerEvidenceSummary summary,
        bool hasCompactedScored,
        bool requireHighConfidence,
        bool allowSubWindowCompacted,
        out SpeakerSampleRange supportingRange,
        out long priorEvidenceEnd,
        out SpeakerWindowScore score)
    {
        if (requireHighConfidence ? summary.LatestScoredHighConfidence : summary.LatestScoredMatched)
        {
            supportingRange = summary.LatestScoredRange;
            priorEvidenceEnd = summary.LatestMatchedRange.IsValid ? summary.LatestMatchedRange.EndSampleExclusive : summary.LatestScoredRange.EndSampleExclusive;
            score = summary.HasLatestScoredScore ? summary.LatestScoredScore : summary.BestWindowScore;
            return true;
        }

        if (hasCompactedScored
            && (summary.Compacted.IsFullWindow || allowSubWindowCompacted)
            && (requireHighConfidence ? summary.Compacted.IsHighConfidence : summary.Compacted.IsMatch))
        {
            supportingRange = summary.Compacted.Range;
            priorEvidenceEnd = summary.Compacted.Range.EndSampleExclusive;
            score = summary.Compacted.Score;
            return true;
        }

        if (summary.HasFusedScore && (requireHighConfidence ? summary.FusedIsHighConfidence : summary.FusedIsMatch))
        {
            supportingRange = CombineRange(summary.FirstMatchedRange, summary.LatestMatchedRange, summary.LatestScoredRange);
            priorEvidenceEnd = supportingRange.EndSampleExclusive;
            score = summary.FusedScore;
            return true;
        }

        supportingRange = SpeakerSampleRange.Empty;
        priorEvidenceEnd = 0;
        score = default;
        return false;
    }

    private static SpeakerEvaluationDecision MapOverload(
        in SpeakerCandidateProgress progress,
        in SpeakerEvidenceSummary summary,
        SpeakerPurposePolicy policy,
        SpeakerPurposeCompletionMode completionMode)
    {
        if (summary.ObservedWindows == 0 && summary.Compacted.State != SpeakerCompactedObservationState.Scored)
        {
            if (!progress.InputComplete && DefersOverloadWhileInputOpen(completionMode))
                return SpeakerEvaluationDecision.WaitForExistingInference(SpeakerSampleRange.Empty);

            return SpeakerEvaluationDecision.Unavailable(SpeakerVerificationReason.InferenceOverload, policy.RequiredMatches);
        }

        return SpeakerEvaluationDecision.WaitForExistingInference(SpeakerSampleRange.Empty);
    }

    private static SpeakerSampleRange CombineRange(SpeakerSampleRange first, SpeakerSampleRange last, SpeakerSampleRange fallback)
    {
        if (first.IsValid && last.IsValid && last.EndSampleExclusive > first.StartSample)
            return new SpeakerSampleRange(first.StartSample, last.EndSampleExclusive);
        return last.IsValid ? last : fallback;
    }

    private static bool CanRejectBeforeExhausted(SpeakerPurposeCompletionMode mode) => mode != SpeakerPurposeCompletionMode.SlidingDeferred;

    private static bool KeepsSlidingWhileOpen(SpeakerPurposeCompletionMode mode) => mode != SpeakerPurposeCompletionMode.FixedCandidate;

    private static bool DefersOverloadWhileInputOpen(SpeakerPurposeCompletionMode mode) => mode == SpeakerPurposeCompletionMode.SlidingDeferred;
}
