using VoiceBox.Assistant.Modules.Speaker.Models;

namespace VoiceBox.Assistant.Modules.Speaker.Policies;

/// <summary>
/// Pure functional core for speaker verification decisions. Holds no references to loggers,
/// schedulers, speaker services, audio timelines, or mutable caches.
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

        // 2. Latest scored window high confidence, zero rejected votes, and sufficient speech or focus.
        if (summary.LatestScoredHighConfidence && summary.RejectedWindows == 0 && speechSufficientOrFocus)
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

        // 3. Latest scored window normal match, zero rejected votes, and strong upstream or recent owner prior.
        bool strongUpstream = policy.AllowStrongUpstreamOneVote && progress.StrongUpstreamEvidence;
        bool recentOwnerPrior = progress.HasRecentOwnerPrior;
        if (summary.LatestScoredMatched && summary.RejectedWindows == 0 && (strongUpstream || recentOwnerPrior) && speechSufficientOrFocus)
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

        // 4. Normal matched votes reach RequiredMatches with sufficient speech (rejected votes allowed).
        if (summary.MatchedWindows >= policy.RequiredMatches && progress.SpeechSufficient)
        {
            SpeakerSampleRange supporting = CombineRange(summary.FirstMatchedRange, summary.LatestMatchedRange, summary.LatestScoredRange);
            long priorEnd = summary.LatestMatchedRange.IsValid
                ? summary.LatestMatchedRange.EndSampleExclusive
                : supporting.EndSampleExclusive;
            return SpeakerEvaluationDecision.Match(
                SpeakerVerificationReason.MajorityMatch,
                requiredMatches: policy.RequiredMatches,
                supportingRange: supporting,
                priorEvidenceEnd: priorEnd,
                score: summary.BestWindowScore);
        }

        // 5. Prefix high confidence when allowed and no rejected votes exist.
        bool prefixAllowed = prefixHighConfidenceEnabled && AllowsPrefix(completionMode);
        if (prefixAllowed && summary.RejectedWindows == 0 && summary.Prefix.State == SpeakerPrefixObservationState.Scored && summary.Prefix.IsHighConfidence)
        {
            return SpeakerEvaluationDecision.Match(
                SpeakerVerificationReason.PrefixHighConfidenceMatch,
                requiredMatches: 1,
                supportingRange: summary.Prefix.Range,
                priorEvidenceEnd: summary.Prefix.Range.EndSampleExclusive,
                score: summary.Prefix.Score,
                highConfidence: true);
        }

        // 6. Early majority rejection when allowed by purpose or candidate exhaustion.
        if ((CanRejectBeforeExhausted(completionMode) || progress.CandidateExhausted) &&
            summary.RejectedWindows >= policy.RequiredMatches &&
            summary.MatchedWindows == 0)
        {
            SpeakerSampleRange supporting = CombineRange(summary.FirstRejectedRange, summary.LatestRejectedRange, summary.LatestScoredRange);
            return SpeakerEvaluationDecision.Mismatch(
                SpeakerVerificationReason.MajorityMismatch,
                requiredMatches: policy.RequiredMatches,
                supportingRange: supporting,
                score: summary.BestWindowScore);
        }

        // 7. Inference need: keep existing in-flight candidate job, else request Prefix, else earliest missing window.
        if (progress.ActiveCandidateJob.IsValid)
            return SpeakerEvaluationDecision.WaitForExistingInference(progress.ActiveCandidateJob);

        if (prefixAllowed && summary.RejectedWindows == 0 && summary.Prefix.State == SpeakerPrefixObservationState.Missing && summary.Prefix.Range.IsValid)
            return SpeakerEvaluationDecision.ScheduleInference(summary.Prefix.Range, isPrefixJob: true);

        if (summary.NextMissingWindow.IsValid)
            return SpeakerEvaluationDecision.ScheduleInference(summary.NextMissingWindow, isPrefixJob: false);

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
        if (summary.ObservedWindows == 0 && summary.FailedWindows > 0)
        {
            return SpeakerEvaluationDecision.Unavailable(
                summary.LatestFailureReason == SpeakerVerificationReason.None ? SpeakerVerificationReason.ProviderError : summary.LatestFailureReason,
                policy.RequiredMatches);
        }

        if (summary.ObservedWindows == 0 &&
            progress.SelectedWindowCount == 0 &&
            prefixAllowed &&
            summary.Prefix.State == SpeakerPrefixObservationState.Failed)
        {
            return SpeakerEvaluationDecision.Unavailable(
                summary.Prefix.FailureReason == SpeakerVerificationReason.None ? SpeakerVerificationReason.ProviderError : summary.Prefix.FailureReason,
                policy.RequiredMatches);
        }

        if (summary.RejectedWindows > summary.MatchedWindows && summary.RejectedWindows > 0)
        {
            SpeakerSampleRange supporting = CombineRange(summary.FirstRejectedRange, summary.LatestRejectedRange, summary.LatestScoredRange);
            return SpeakerEvaluationDecision.Mismatch(
                SpeakerVerificationReason.MajorityMismatch,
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
        if (summary.ObservedWindows == 0)
        {
            // Overload is governed by InputComplete (not CandidateExhausted): open SingleTalk
            // defers while ASR runs; completed queries and realtime purposes fail closed.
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
