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
        bool prefixHighConfidenceEnabled,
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
        if (summary.RejectedWindows == 0 && !summary.HasEchoDominatedEvidence && speechSufficientOrFocus)
        {
            if (summary.LatestScoredHighConfidence)
            {
                long priorEnd = summary.LatestMatchedRange.IsValid
                    ? summary.LatestMatchedRange.EndSampleExclusive
                    : summary.LatestScoredRange.EndSampleExclusive;
                return SpeakerEvaluationDecision.Match(
                    SpeakerVerificationReason.HighConfidenceMatch,
                    requiredMatches: 1,
                    supportingRange: summary.LatestScoredRange,
                    priorEvidenceEnd: priorEnd,
                    score: summary.BestWindowScore,
                    highConfidence: true);
            }

            if (hasCompactedScored && summary.Compacted.IsHighConfidence)
            {
                return SpeakerEvaluationDecision.Match(
                    SpeakerVerificationReason.HighConfidenceMatch,
                    requiredMatches: 1,
                    supportingRange: summary.Compacted.Range,
                    priorEvidenceEnd: summary.Compacted.Range.EndSampleExclusive,
                    score: summary.Compacted.Score,
                    highConfidence: true);
            }

            if (summary.HasFusedScore && summary.FusedIsHighConfidence)
            {
                SpeakerSampleRange supporting = CombineRange(summary.FirstMatchedRange, summary.LatestMatchedRange, summary.LatestScoredRange);
                return SpeakerEvaluationDecision.Match(
                    SpeakerVerificationReason.HighConfidenceMatch,
                    requiredMatches: 1,
                    supportingRange: supporting,
                    priorEvidenceEnd: supporting.EndSampleExclusive,
                    score: summary.FusedScore,
                    highConfidence: true);
            }
        }

        // 3. Strong upstream evidence or recent owner prior + positive current match.
        bool strongUpstream = policy.AllowStrongUpstreamOneVote && progress.StrongUpstreamEvidence;
        bool recentOwnerPrior = progress.HasRecentOwnerPrior;
        if (summary.RejectedWindows == 0 && !summary.HasEchoDominatedEvidence && (strongUpstream || recentOwnerPrior) && speechSufficientOrFocus)
        {
            if (summary.LatestScoredMatched)
            {
                long priorEnd = summary.LatestMatchedRange.IsValid
                    ? summary.LatestMatchedRange.EndSampleExclusive
                    : summary.LatestScoredRange.EndSampleExclusive;
                return SpeakerEvaluationDecision.Match(
                    strongUpstream ? SpeakerVerificationReason.StrongUpstreamMatch : SpeakerVerificationReason.RecentOwnerPriorMatch,
                    requiredMatches: 1,
                    supportingRange: summary.LatestScoredRange,
                    priorEvidenceEnd: priorEnd,
                    score: summary.BestWindowScore,
                    usedStrongUpstream: strongUpstream,
                    usedRecentOwnerPrior: !strongUpstream && recentOwnerPrior);
            }

            if (hasCompactedScored && summary.Compacted.IsMatch)
            {
                return SpeakerEvaluationDecision.Match(
                    strongUpstream ? SpeakerVerificationReason.StrongUpstreamMatch : SpeakerVerificationReason.RecentOwnerPriorMatch,
                    requiredMatches: 1,
                    supportingRange: summary.Compacted.Range,
                    priorEvidenceEnd: summary.Compacted.Range.EndSampleExclusive,
                    score: summary.Compacted.Score,
                    usedStrongUpstream: strongUpstream,
                    usedRecentOwnerPrior: !strongUpstream && recentOwnerPrior);
            }

            if (summary.HasFusedScore && summary.FusedIsMatch)
            {
                SpeakerSampleRange supporting = CombineRange(summary.FirstMatchedRange, summary.LatestMatchedRange, summary.LatestScoredRange);
                return SpeakerEvaluationDecision.Match(
                    strongUpstream ? SpeakerVerificationReason.StrongUpstreamMatch : SpeakerVerificationReason.RecentOwnerPriorMatch,
                    requiredMatches: 1,
                    supportingRange: supporting,
                    priorEvidenceEnd: supporting.EndSampleExclusive,
                    score: summary.FusedScore,
                    usedStrongUpstream: strongUpstream,
                    usedRecentOwnerPrior: !strongUpstream && recentOwnerPrior);
            }
        }

        // 4. Multi-window majority, compacted growing/short utterance match, or quality-weighted fused SPRT match.
        if (summary.MatchedWindows >= policy.RequiredMatches && progress.SpeechSufficient && !summary.HasEchoDominatedEvidence)
        {
            SpeakerSampleRange supporting = CombineRange(summary.FirstMatchedRange, summary.LatestMatchedRange, summary.LatestScoredRange);
            long priorEnd = summary.LatestMatchedRange.IsValid ? summary.LatestMatchedRange.EndSampleExclusive : supporting.EndSampleExclusive;
            return SpeakerEvaluationDecision.Match(
                SpeakerVerificationReason.MajorityMatch,
                requiredMatches: policy.RequiredMatches,
                supportingRange: supporting,
                priorEvidenceEnd: priorEnd,
                score: summary.BestWindowScore);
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
                    supportingRange: summary.Compacted.Range,
                    priorEvidenceEnd: summary.Compacted.Range.EndSampleExclusive,
                    score: summary.Compacted.Score);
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
                requiredMatches: policy.RequiredMatches,
                supportingRange: supporting,
                priorEvidenceEnd: supporting.EndSampleExclusive,
                score: summary.FusedScore);
        }

        // 5. Prefix high confidence when allowed and no rejected votes or echo dominance exist.
        bool prefixAllowed = prefixHighConfidenceEnabled && AllowsPrefix(completionMode);
        if (prefixAllowed
            && summary.RejectedWindows == 0
            && !summary.HasEchoDominatedEvidence
            && summary.Prefix.State == SpeakerPrefixObservationState.Scored
            && summary.Prefix.IsHighConfidence)
        {
            return SpeakerEvaluationDecision.Match(
                SpeakerVerificationReason.PrefixHighConfidenceMatch,
                requiredMatches: 1,
                supportingRange: summary.Prefix.Range,
                priorEvidenceEnd: summary.Prefix.Range.EndSampleExclusive,
                score: summary.Prefix.Score,
                highConfidence: true);
        }

        // 6. Early rejection: echo-dominated mismatch, compacted mismatch, or majority mismatch.
        if (CanRejectBeforeExhausted(completionMode) || progress.CandidateExhausted)
        {
            if (hasCompactedScored && summary.Compacted.Score.IsEchoDominated && summary.MatchedWindows == 0)
            {
                return SpeakerEvaluationDecision.Mismatch(
                    SpeakerVerificationReason.EchoDominatedMismatch,
                    requiredMatches: 1,
                    supportingRange: summary.Compacted.Range,
                    score: summary.Compacted.Score);
            }

            if (summary.RejectedWindows >= policy.RequiredMatches
                && summary.MatchedWindows == 0
                && summary.Compacted.State != SpeakerCompactedObservationState.Missing
                && !(hasCompactedScored && summary.Compacted.IsMatch))
            {
                SpeakerSampleRange supporting = CombineRange(summary.FirstRejectedRange, summary.LatestRejectedRange, summary.LatestScoredRange);
                return SpeakerEvaluationDecision.Mismatch(
                    summary.HasEchoDominatedEvidence ? SpeakerVerificationReason.EchoDominatedMismatch : SpeakerVerificationReason.MajorityMismatch,
                    requiredMatches: policy.RequiredMatches,
                    supportingRange: supporting,
                    score: summary.BestWindowScore);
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
                    supportingRange: summary.Compacted.Range,
                    score: summary.Compacted.Score);
            }
        }

        // 7. Inference need: keep existing in-flight candidate job, else Prefix, else echo-masked
        // CompactedNearEnd (prioritized before raw windows to avoid scoring echo-contaminated audio),
        // else earliest missing standard window, else clean Compacted (short, silence-diluted, or growing).
        if (progress.ActiveCandidateJob.IsValid)
            return SpeakerEvaluationDecision.WaitForExistingInference(progress.ActiveCandidateJob);

        if (prefixAllowed && summary.RejectedWindows == 0 && summary.Prefix.State == SpeakerPrefixObservationState.Missing && summary.Prefix.Range.IsValid)
            return SpeakerEvaluationDecision.ScheduleInference(summary.Prefix.Range, isPrefixJob: true);

        if (summary.Compacted.State == SpeakerCompactedObservationState.Missing && summary.Compacted.HasEchoMasking && summary.Compacted.Range.IsValid)
        {
            return SpeakerEvaluationDecision.ScheduleInference(summary.Compacted.Range, isPrefixJob: false, mode: summary.Compacted.Mode);
        }

        if (summary.NextMissingWindow.IsValid)
            return SpeakerEvaluationDecision.ScheduleInference(summary.NextMissingWindow, isPrefixJob: false, mode: SpeakerInferenceMode.RawWindow);

        if (summary.Compacted.State == SpeakerCompactedObservationState.Missing && summary.Compacted.Range.IsValid)
            return SpeakerEvaluationDecision.ScheduleInference(summary.Compacted.Range, isPrefixJob: false, mode: summary.Compacted.Mode);

        // 8. Continue collecting / waiting for audio according to purpose completion semantics.
        if (!progress.GeometryComplete && !progress.CandidateExhausted)
        {
            return SpeakerEvaluationDecision.WaitForAudio(
                progress.SpeechSufficient ? SpeakerVerificationReason.WaitingForEvidence : SpeakerVerificationReason.CollectingCandidate);
        }

        if (!progress.SpeechSufficient && !progress.CandidateExhausted)
            return SpeakerEvaluationDecision.WaitForAudio(SpeakerVerificationReason.CollectingCandidate);

        if (progress.GeometryComplete && !progress.CandidateExhausted && KeepsSlidingWhileOpen(completionMode))
            return SpeakerEvaluationDecision.WaitForAudio(SpeakerVerificationReason.WaitingForEvidence);

        // 9. Terminal without match.
        if (summary.ObservedWindows == 0 && !hasCompactedScored && (summary.FailedWindows > 0 || summary.Compacted.State == SpeakerCompactedObservationState.Failed))
        {
            SpeakerVerificationReason failure = summary.Compacted.State == SpeakerCompactedObservationState.Failed
                ? summary.Compacted.FailureReason
                : summary.LatestFailureReason;
            return SpeakerEvaluationDecision.Unavailable(
                failure == SpeakerVerificationReason.None ? SpeakerVerificationReason.ProviderError : failure,
                policy.RequiredMatches);
        }

        if (summary.ObservedWindows == 0 &&
            !hasCompactedScored &&
            progress.SelectedWindowCount == 0 &&
            prefixAllowed &&
            summary.Prefix.State == SpeakerPrefixObservationState.Failed)
        {
            return SpeakerEvaluationDecision.Unavailable(
                summary.Prefix.FailureReason == SpeakerVerificationReason.None ? SpeakerVerificationReason.ProviderError : summary.Prefix.FailureReason,
                policy.RequiredMatches);
        }

        if (hasCompactedScored
            && summary.Compacted.IsRejected
            && summary.MatchedWindows == 0
            && (summary.Compacted.Score.IsEchoDominated || progress.SpeechSufficient))
        {
            return SpeakerEvaluationDecision.Mismatch(
                summary.Compacted.Score.IsEchoDominated ? SpeakerVerificationReason.EchoDominatedMismatch : SpeakerVerificationReason.MajorityMismatch,
                requiredMatches: 1,
                supportingRange: summary.Compacted.Range,
                score: summary.Compacted.Score);
        }

        if (summary.RejectedWindows > summary.MatchedWindows && summary.RejectedWindows > 0)
        {
            SpeakerSampleRange supporting = CombineRange(summary.FirstRejectedRange, summary.LatestRejectedRange, summary.LatestScoredRange);
            return SpeakerEvaluationDecision.Mismatch(
                summary.HasEchoDominatedEvidence ? SpeakerVerificationReason.EchoDominatedMismatch : SpeakerVerificationReason.MajorityMismatch,
                requiredMatches: policy.RequiredMatches,
                supportingRange: supporting,
                score: summary.BestWindowScore);
        }

        return SpeakerEvaluationDecision.InsufficientEvidence(
            progress.SpeechSufficient ? SpeakerVerificationReason.AmbiguousEvidence : SpeakerVerificationReason.InsufficientSpeech,
            policy.RequiredMatches,
            summary.HasBestScore,
            summary.BestWindowScore);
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
        if (last.IsValid)
            return last;
        return fallback;
    }

    private static bool CanRejectBeforeExhausted(SpeakerPurposeCompletionMode mode) => mode != SpeakerPurposeCompletionMode.SlidingDeferred;

    private static bool KeepsSlidingWhileOpen(SpeakerPurposeCompletionMode mode) => mode != SpeakerPurposeCompletionMode.FixedCandidate;

    private static bool AllowsPrefix(SpeakerPurposeCompletionMode mode) => mode != SpeakerPurposeCompletionMode.SlidingDeferred;

    private static bool DefersOverloadWhileInputOpen(SpeakerPurposeCompletionMode mode) => mode == SpeakerPurposeCompletionMode.SlidingDeferred;
}
