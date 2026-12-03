using VoiceBox.Assistant.Modules.Speaker.Models;

namespace VoiceBox.Assistant.Modules.Speaker.Policies;

/// <summary>
/// Pure functional core for speaker verification decisions, combining compacted growing-window
/// evaluation, quality-weighted multi-window embedding fusion, echo-dominance rejection, and
/// continuous SPRT LLR acceptance/rejection. Holds zero runtime infrastructure or mutable state.
/// </summary>
internal sealed class SpeakerDecisionPolicy
{
    public SpeakerEvaluationDecision Decide(
        in SpeakerCandidateProgress progress,
        in SpeakerEvidenceSummary summary,
        SpeakerPurposePolicy policy,
        SpeakerPurposeCompletionMode completionMode,
        SpeakerVerificationReason readFailure = SpeakerVerificationReason.None)
    {
        ArgumentNullException.ThrowIfNull(policy);

        // 1. Basic unavailability or timeline/range failure.
        if (readFailure != SpeakerVerificationReason.None)
            return SpeakerEvaluationDecision.Unavailable(readFailure, policy.RequiredMatches);

        bool speechSufficientOrFocus = progress.SpeechSufficient || progress.HasFocusInterval;
        bool hasCompactedScored = summary.Compacted.State == SpeakerCompactedObservationState.Scored;
        int fullCoverageSpeech = progress.FullCoverageSpeechSamples > 0 ? progress.FullCoverageSpeechSamples : policy.MinimumSpeechSamples;

        // 2. High-confidence fast acceptance (SPRT upper fast boundary) with zero rejected votes and no echo dominance.
        if (summary.RejectedWindows == 0 && !summary.HasEchoDominatedEvidence && speechSufficientOrFocus &&
            TrySelectPositiveSource(in summary, hasCompactedScored, requireHighConfidence: true, out SpeakerSampleRange hcRange, out long hcPriorEnd, out SpeakerWindowScore hcScore))
        {
            return SpeakerEvaluationDecision.Match(SpeakerVerificationReason.HighConfidenceMatch, requiredMatches: 1, hcRange, hcPriorEnd, hcScore, highConfidence: true);
        }

        // 3. Strong upstream evidence or recent owner prior + positive current match.
        bool strongUpstream = policy.AllowStrongUpstreamOneVote && progress.StrongUpstreamEvidence;
        bool recentOwnerPrior = progress.HasRecentOwnerPrior;
        if (summary.RejectedWindows == 0 && !summary.HasEchoDominatedEvidence && (strongUpstream || recentOwnerPrior) && speechSufficientOrFocus &&
            TrySelectPositiveSource(in summary, hasCompactedScored, requireHighConfidence: false, out SpeakerSampleRange pRange, out long pPriorEnd, out SpeakerWindowScore pScore))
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

        // 4. Multi-window majority, compacted growing/short utterance match, or quality-weighted fused SPRT match.
        if (summary.MatchedWindows >= policy.RequiredMatches && progress.SpeechSufficient && !summary.HasEchoDominatedEvidence)
        {
            SpeakerSampleRange supporting = CombineRange(summary.FirstMatchedRange, summary.LatestMatchedRange, summary.LatestScoredRange);
            long priorEnd = summary.LatestMatchedRange.IsValid ? summary.LatestMatchedRange.EndSampleExclusive : supporting.EndSampleExclusive;
            return SpeakerEvaluationDecision.Match(SpeakerVerificationReason.MajorityMatch, policy.RequiredMatches, supporting, priorEnd, summary.BestWindowScore);
        }

        if (hasCompactedScored && summary.Compacted.IsMatch && speechSufficientOrFocus && !summary.Compacted.Score.IsEchoDominated)
        {
            bool sufficientCompactedEvidence = progress.CandidateExhausted
                || summary.Compacted.CompactedSpeechSamples >= fullCoverageSpeech
                || summary.MatchedWindows >= policy.RequiredMatches
                || summary.Compacted.Score.LogLikelihoodRatio >= 1.5f;
            if (sufficientCompactedEvidence)
            {
                return SpeakerEvaluationDecision.Match(
                    SpeakerVerificationReason.CompactedUtteranceMatch,
                    requiredMatches: 1,
                    summary.Compacted.Range,
                    summary.Compacted.Range.EndSampleExclusive,
                    summary.Compacted.Score);
            }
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
            return SpeakerEvaluationDecision.Match(
                SpeakerVerificationReason.AggregatedMatch,
                policy.RequiredMatches,
                supporting,
                supporting.EndSampleExclusive,
                summary.FusedScore);
        }

        // 5. Early rejection: echo-dominated mismatch, compacted mismatch, or majority mismatch.
        if (CanRejectBeforeExhausted(completionMode) || progress.CandidateExhausted)
        {
            if (hasCompactedScored && summary.Compacted.Score.IsEchoDominated && summary.MatchedWindows == 0)
            {
                return SpeakerEvaluationDecision.Mismatch(
                    SpeakerVerificationReason.EchoDominatedMismatch,
                    requiredMatches: 1,
                    summary.Compacted.Range,
                    summary.Compacted.Score);
            }

            if (summary.RejectedWindows >= policy.RequiredMatches
                && summary.MatchedWindows == 0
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

        // 6. Inference need: keep existing in-flight candidate job, else echo-masked CompactedNearEnd,
        // else earliest missing standard window, else clean Compacted.
        if (progress.ActiveCandidateJob.IsValid)
            return SpeakerEvaluationDecision.WaitForExistingInference(progress.ActiveCandidateJob);

        if (summary.Compacted.State == SpeakerCompactedObservationState.Missing && summary.Compacted.HasEchoMasking && summary.Compacted.Range.IsValid)
            return SpeakerEvaluationDecision.ScheduleInference(summary.Compacted.Range, summary.Compacted.Mode);

        if (summary.NextMissingWindow.IsValid)
            return SpeakerEvaluationDecision.ScheduleInference(summary.NextMissingWindow, SpeakerInferenceMode.RawWindow);

        if (summary.Compacted.State == SpeakerCompactedObservationState.Missing && summary.Compacted.Range.IsValid)
            return SpeakerEvaluationDecision.ScheduleInference(summary.Compacted.Range, summary.Compacted.Mode);

        // 7. Continue collecting / waiting for audio according to purpose completion semantics.
        if (!progress.GeometryComplete && !progress.CandidateExhausted)
            return SpeakerEvaluationDecision.WaitForAudio(progress.SpeechSufficient ? SpeakerVerificationReason.WaitingForEvidence : SpeakerVerificationReason.CollectingCandidate);

        if (!progress.SpeechSufficient && !progress.CandidateExhausted)
            return SpeakerEvaluationDecision.WaitForAudio(SpeakerVerificationReason.CollectingCandidate);

        if (progress.GeometryComplete && !progress.CandidateExhausted && KeepsSlidingWhileOpen(completionMode))
            return SpeakerEvaluationDecision.WaitForAudio(SpeakerVerificationReason.WaitingForEvidence);

        // 8. Terminal without match.
        if (summary.ObservedWindows == 0 && !hasCompactedScored && (summary.FailedWindows > 0 || summary.Compacted.State == SpeakerCompactedObservationState.Failed))
        {
            SpeakerVerificationReason failure = summary.Compacted.State == SpeakerCompactedObservationState.Failed
                ? summary.Compacted.FailureReason
                : summary.LatestFailureReason;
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

    /// <summary>Decides whether compacted speech evaluation is warranted for the current evidence state.</summary>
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

    /// <summary>Pure mapping of a scheduler receipt after requesting a new inference job.</summary>
    public SpeakerEvaluationDecision ResolveScheduleReceipt(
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

    private static bool TrySelectPositiveSource(
        in SpeakerEvidenceSummary summary,
        bool hasCompactedScored,
        bool requireHighConfidence,
        out SpeakerSampleRange supportingRange,
        out long priorEvidenceEnd,
        out SpeakerWindowScore score)
    {
        if (requireHighConfidence ? summary.LatestScoredHighConfidence : summary.LatestScoredMatched)
        {
            supportingRange = summary.LatestScoredRange;
            priorEvidenceEnd = summary.LatestMatchedRange.IsValid ? summary.LatestMatchedRange.EndSampleExclusive : summary.LatestScoredRange.EndSampleExclusive;
            score = summary.BestWindowScore;
            return true;
        }

        if (hasCompactedScored && (requireHighConfidence ? summary.Compacted.IsHighConfidence : summary.Compacted.IsMatch))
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
