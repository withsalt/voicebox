using VoiceBox.Assistant.Modules.Speaker.Models;

namespace VoiceBox.Assistant.Modules.Speaker.Policies;

/// <summary>
/// Layer 4 of the native streaming speaker engine: pure stateless progressive decision policy.
/// Implements Path A (300–400ms high-confidence early exit with quality gate, raw cosine floor,
/// and duration-adaptive Z threshold), Path B (≥500ms confirmation with fail-closed ≥600ms
/// 0%-overlap H1/H2 consistency), Path C (strong KWS / recent-owner-prior short-evidence
/// acceleration), and Path D (barge-in early rejection, single-talk deferred rejection, and
/// final short-command resolution).
/// </summary>
internal static class ProgressiveDecisionPolicy
{
    public static StreamingDecision Decide(in StreamingDecisionInput input, SpeakerPurposePolicy policy, SpeakerScoringPolicy scoring)
    {
        ArgumentNullException.ThrowIfNull(policy);
        ArgumentNullException.ThrowIfNull(scoring);

        if (input.FailureReason != SpeakerVerificationReason.None)
            return StreamingDecision.Unavailable(input.FailureReason);

        SpeakerWindowScore full = input.FullScore;
        SpeakerWindowScore h1 = input.Half1Score;
        SpeakerWindowScore h2 = input.Half2Score;

        float effBase = Math.Max(policy.Threshold, input.EffectiveMatchThreshold);
        float effHc = Math.Max(policy.HighConfidenceThreshold, effBase);
        float halfFloor = input.EffectiveMatchThreshold - policy.HalfSplitFloorMarginZ;
        bool bothHalvesFinite = input.HasHalfSplit && h1.IsFinite && h2.IsFinite;
        bool halvesClean = bothHalvesFinite
            && !h1.IsEchoDominated
            && !h2.IsEchoDominated
            && Math.Min(h1.Reported, h2.Reported) >= halfFloor;
        bool bargeInSecondHalfRescue = input.HasHalfSplit
            && input.Purpose == SpeakerVerificationPurpose.BargeInCommand
            && h2.IsFinite
            && !h2.IsEchoDominated
            && h2.IsHighConfidence(effBase, effHc);
        bool enforceHalfSplit = input.Purpose != SpeakerVerificationPurpose.Wakeup
            && input.EffectiveSpeechSamples >= policy.HalfSplitMinSpeechSamples;
        bool halfSplitPassed = !enforceHalfSplit || halvesClean || bargeInSecondHalfRescue;
        bool qualityFinite = float.IsFinite(input.MeanQualityQ);

        // Path A: 300–400ms duration-adaptive high-confidence early exit.
        if (input.HasFullScore
            && !full.IsEchoDominated
            && input.EffectiveSpeechSamples >= policy.EarlyExitMinSpeechSamples
            && input.EffectiveSpeechSamples < policy.MinimumSpeechSamples)
        {
            float frac = ShortnessFraction(input.EffectiveSpeechSamples, policy.EarlyExitMinSpeechSamples, policy.MinimumSpeechSamples);
            float earlyHcThreshold = Math.Max(effHc, policy.HighConfidenceThreshold + policy.EarlyExitShortDurationMarginZ * frac);
            bool qualityOk = qualityFinite && input.MeanQualityQ >= policy.EarlyExitMinQualityQ;
            bool rawCosOk = float.IsFinite(full.RawCosineScore) && full.RawCosineScore >= policy.EarlyExitMinRawCosine;
            if (qualityOk && rawCosOk && full.IsHighConfidence(effBase, earlyHcThreshold))
                return StreamingDecision.Match(SpeakerVerificationReason.HighConfidenceMatch, input.EvidenceRange, in full, highConfidence: true);
        }

        // Path B: Regular & high-confidence confirmation (>= MinimumSpeechSamples).
        if (input.HasFullScore && !full.IsEchoDominated && input.EffectiveSpeechSamples >= policy.MinimumSpeechSamples && halfSplitPassed)
        {
            if (full.IsHighConfidence(effBase, effHc))
                return StreamingDecision.Match(SpeakerVerificationReason.HighConfidenceMatch, input.EvidenceRange, in full, highConfidence: true);
            if (full.IsMatch(input.EffectiveMatchThreshold))
                return StreamingDecision.Match(SpeakerVerificationReason.MajorityMatch, input.EvidenceRange, in full);
        }

        // Path C: Strong upstream (KWS) or recent-owner-prior acceleration strictly on short evidence (< MinimumSpeechSamples).
        bool strongUpstream = policy.AllowStrongUpstreamOneVote && input.StrongUpstreamEvidence;
        bool recentPrior = input.HasRecentOwnerPrior;
        if ((strongUpstream || recentPrior)
            && input.HasFullScore
            && !full.IsEchoDominated
            && input.EffectiveSpeechSamples < policy.MinimumSpeechSamples
            && halfSplitPassed
            && qualityFinite)
        {
            if (strongUpstream
                && input.EffectiveSpeechSamples >= scoring.MinPooledSpeechSamples
                && input.MeanQualityQ >= policy.EarlyExitMinQualityQ * 0.80f
                && full.IsMatch(input.EffectiveMatchThreshold))
            {
                return StreamingDecision.Match(SpeakerVerificationReason.StrongUpstreamMatch, input.EvidenceRange, in full, usedStrongUpstream: true);
            }

            if (recentPrior
                && !strongUpstream
                && input.EffectiveSpeechSamples >= policy.EarlyExitMinSpeechSamples
                && input.MeanQualityQ >= policy.EarlyExitMinQualityQ * 0.90f
                && float.IsFinite(full.RawCosineScore)
                && full.RawCosineScore >= policy.EarlyExitMinRawCosine
                && full.IsMatch(policy.Threshold))
            {
                return StreamingDecision.Match(SpeakerVerificationReason.RecentOwnerPriorMatch, input.EvidenceRange, in full, usedRecentOwnerPrior: true);
            }
        }

        // Path D1: Streaming lane still catching up to the candidate's received PCM.
        if (!input.RingCaughtUp)
            return StreamingDecision.Pending(SpeakerVerificationReason.WaitingForInference, input.HasFullScore, in full);

        // Path D2: Input still open (barge-in may early-reject clear impostor/echo after sufficient speech; single-talk defers rejection).
        if (!input.InputComplete)
        {
            if (input.Purpose == SpeakerVerificationPurpose.BargeInCommand && input.HasFullScore)
            {
                int echoEarlyRejectMin = Math.Max(policy.MinimumSpeechSamples, policy.HalfSplitMinSpeechSamples);
                if (full.IsEchoDominated && input.EffectiveSpeechSamples >= echoEarlyRejectMin)
                    return StreamingDecision.Mismatch(SpeakerVerificationReason.EchoDominatedMismatch, input.EvidenceRange, hasScore: true, in full);
                int earlyRejectMin = Math.Max(policy.HalfSplitMinSpeechSamples, 19200);
                if (full.IsRejected(policy.Threshold, policy.IndeterminateScoreMargin) && input.EffectiveSpeechSamples >= earlyRejectMin)
                    return StreamingDecision.Mismatch(SpeakerVerificationReason.MajorityMismatch, input.EvidenceRange, hasScore: true, in full);
            }

            SpeakerVerificationReason waitReason = input.EffectiveSpeechSamples >= policy.MinimumSpeechSamples
                ? SpeakerVerificationReason.WaitingForEvidence
                : SpeakerVerificationReason.CollectingCandidate;
            return StreamingDecision.Pending(waitReason, input.HasFullScore, in full);
        }

        // Path D3: Input complete and streaming lane caught up -> final verdict.
        if (input.HasFullScore)
        {
            if (full.IsEchoDominated)
                return StreamingDecision.Mismatch(SpeakerVerificationReason.EchoDominatedMismatch, input.EvidenceRange, hasScore: true, in full);

            if (input.EffectiveSpeechSamples < policy.MinimumSpeechSamples)
            {
                bool focusShortMatch = input.HasFocusInterval
                    && input.EffectiveSpeechSamples >= scoring.MinPooledSpeechSamples
                    && full.IsMatch(input.EffectiveMatchThreshold);
                float frac = ShortnessFraction(input.EffectiveSpeechSamples, scoring.MinPooledSpeechSamples, policy.MinimumSpeechSamples);
                float shortFinalThreshold = input.EffectiveMatchThreshold + 0.70f * policy.EarlyExitShortDurationMarginZ * frac;
                float minShortQ = input.EffectiveSpeechSamples >= policy.EarlyExitMinSpeechSamples
                    ? policy.EarlyExitMinQualityQ * 0.80f
                    : policy.EarlyExitMinQualityQ * 0.75f;
                bool commandShortMatch = !input.HasFocusInterval
                    && input.EffectiveSpeechSamples >= scoring.MinPooledSpeechSamples
                    && qualityFinite
                    && input.MeanQualityQ >= minShortQ
                    && float.IsFinite(full.RawCosineScore)
                    && full.RawCosineScore >= policy.EarlyExitMinRawCosine
                    && full.IsMatch(shortFinalThreshold);
                if (focusShortMatch || commandShortMatch)
                    return StreamingDecision.Match(SpeakerVerificationReason.CompactedUtteranceMatch, input.EvidenceRange, in full);

                if (full.IsRejected(policy.Threshold, policy.IndeterminateScoreMargin))
                    return StreamingDecision.Mismatch(SpeakerVerificationReason.MajorityMismatch, input.EvidenceRange, hasScore: true, in full);

                return StreamingDecision.InsufficientEvidence(SpeakerVerificationReason.InsufficientSpeech, hasScore: true, in full);
            }

            if (full.IsRejected(policy.Threshold, policy.IndeterminateScoreMargin))
                return StreamingDecision.Mismatch(SpeakerVerificationReason.MajorityMismatch, input.EvidenceRange, hasScore: true, in full);

            if (enforceHalfSplit && !halfSplitPassed)
            {
                if (bothHalvesFinite && (h1.IsEchoDominated || h2.IsEchoDominated))
                    return StreamingDecision.Mismatch(SpeakerVerificationReason.EchoDominatedMismatch, input.EvidenceRange, hasScore: true, in full);
                float rejectFloor = policy.Threshold - policy.IndeterminateScoreMargin - policy.HalfSplitFloorMarginZ;
                if (bothHalvesFinite && Math.Min(h1.Reported, h2.Reported) < rejectFloor)
                    return StreamingDecision.Mismatch(SpeakerVerificationReason.MajorityMismatch, input.EvidenceRange, hasScore: true, in full);
                return StreamingDecision.InsufficientEvidence(SpeakerVerificationReason.AmbiguousEvidence, hasScore: true, in full);
            }

            return StreamingDecision.InsufficientEvidence(SpeakerVerificationReason.AmbiguousEvidence, hasScore: true, in full);
        }

        SpeakerWindowScore none = default;
        if (input.EchoMaskedSteps > 0 && input.TotalActiveSpeechSamples >= scoring.MinPooledSpeechSamples)
            return StreamingDecision.Mismatch(SpeakerVerificationReason.EchoDominatedMismatch, input.EvidenceRange, hasScore: false, in none);

        return StreamingDecision.InsufficientEvidence(SpeakerVerificationReason.InsufficientSpeech, hasScore: false, in none);
    }

    public static SpeakerVerificationResult BuildResult(
        in SpeakerEvidenceQuery query,
        in StreamingDecisionInput input,
        in StreamingDecision decision,
        SpeakerPurposePolicy policy,
        long requiredEndSample,
        long pendingStartSample,
        long pendingEndSample,
        out long priorEvidenceEnd)
    {
        priorEvidenceEnd = 0;
        int observed = input.HasFullScore ? 1 : 0;
        int matched = decision.Status == SpeakerVerificationStatus.Match ? 1 : 0;
        int rejected = decision.Status == SpeakerVerificationStatus.Mismatch ? 1 : 0;
        bool isAmbiguous = decision.Status == SpeakerVerificationStatus.InsufficientEvidence
            && decision.Reason == SpeakerVerificationReason.AmbiguousEvidence;
        int ambiguous = isAmbiguous ? 1 : 0;
        float score = decision.HasReportedScore ? decision.ReportedScore.Reported : 0f;
        float centroid = decision.HasReportedScore ? decision.ReportedScore.CentroidScore : 0f;
        float bestProto = decision.HasReportedScore ? decision.ReportedScore.BestPrototypeScore : 0f;
        float top2 = decision.HasReportedScore ? decision.ReportedScore.Top2MeanScore : 0f;
        float llr = decision.HasReportedScore ? decision.ReportedScore.LogLikelihoodRatio : 0f;
        float comp = decision.HasReportedScore ? decision.ReportedScore.CompetitorScore : float.NaN;
        float ortho = decision.HasReportedScore ? decision.ReportedScore.OrthogonalOwnerScore : float.NaN;
        float rawCos = decision.HasReportedScore ? decision.ReportedScore.RawCosineScore : float.NaN;

        long evStart = decision.SupportingRange.IsValid ? decision.SupportingRange.StartSample : query.CandidateStartSample;
        long evEnd = decision.SupportingRange.IsValid ? decision.SupportingRange.EndSampleExclusive : query.CandidateEndSampleExclusive;
        if (decision.Status == SpeakerVerificationStatus.Match)
            priorEvidenceEnd = evEnd;

        return new SpeakerVerificationResult(
            decision.Status,
            score,
            policy.Threshold,
            query.StreamEpoch,
            evStart,
            evEnd,
            decision.Reason,
            ObservedWindows: observed,
            MatchedWindows: matched,
            RequiredMatches: 1,
            HighConfidenceMatch: decision.Status == SpeakerVerificationStatus.Match && decision.HighConfidenceMatch,
            AmbiguousWindows: ambiguous,
            RejectedWindows: rejected,
            InvalidWindows: 0,
            UsedStrongUpstreamEvidence: decision.Status == SpeakerVerificationStatus.Match && decision.UsedStrongUpstreamEvidence,
            UsedRecentOwnerPrior: decision.Status == SpeakerVerificationStatus.Match && decision.UsedRecentOwnerPrior,
            RequiredEvidenceEndSampleExclusive: requiredEndSample,
            CentroidScore: centroid,
            BestPrototypeScore: bestProto,
            Top2MeanScore: top2,
            CandidateId: query.CandidateId,
            PendingWindowStartSample: decision.Status == SpeakerVerificationStatus.Pending ? pendingStartSample : -1,
            PendingWindowEndSampleExclusive: decision.Status == SpeakerVerificationStatus.Pending ? pendingEndSample : -1,
            MissingWindows: !input.RingCaughtUp ? 1 : 0,
            LatestEvaluatedWindowStartSample: input.EvidenceRange.IsValid ? input.EvidenceRange.StartSample : -1,
            LogLikelihoodRatio: llr,
            CompetitorScore: comp,
            OrthogonalOwnerScore: ortho,
            RawCosineScore: rawCos);
    }

    private static float ShortnessFraction(int effectiveSamples, int earlyMinSamples, int fullMinSamples)
    {
        int span = fullMinSamples - earlyMinSamples;
        return span > 0 ? Math.Clamp((fullMinSamples - effectiveSamples) / (float)span, 0f, 1f) : 0f;
    }
}
