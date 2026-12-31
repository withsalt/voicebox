using VoiceBox.Assistant.Capabilities.Speaker.Models;
using VoiceBox.Assistant.CoreDomain.Models;

namespace VoiceBox.Assistant.Capabilities.Speaker.Policies;

/// <summary>
/// 无状态渐进式声纹决策核（比特级保真）：
/// Path A（300-400ms 高置信早退）、Path B（常规/高置信确认 + 1:N 边界 + 0% 重叠 H1/H2 一致性）、
/// Path C（短语音 KWS / 近期先验加速）、Path D（等待 / 提前拒识 / 终局裁决）。
/// </summary>
internal static class SpeakerDecisionEngine
{
    public static SpeakerVerificationResult Decide(
        in SpeakerEvidenceQuery query,
        in SpeakerDecisionPolicy.DecisionInput input,
        SpeakerDecisionPolicy.PurposePolicy policy,
        SpeakerDecisionPolicy.ScoringPolicy scoring,
        long requiredEndSample,
        long pendingStartSample,
        long pendingEndSample,
        out long priorEvidenceEnd)
    {
        ArgumentNullException.ThrowIfNull(policy);
        ArgumentNullException.ThrowIfNull(scoring);
        priorEvidenceEnd = 0;

        DecideCore(
            in input,
            policy,
            scoring,
            out SpeakerVerificationStatus status,
            out SpeakerVerificationReason reason,
            out bool highConf,
            out bool usedStrong,
            out bool usedPrior,
            out bool hasScore);

        SpeakerWindowScore s = input.FullScore;
        long evStart = input.HasEvidenceRange ? input.EvidenceStartSample : query.CandidateStartSample;
        long evEnd = input.HasEvidenceRange ? input.EvidenceEndSampleExclusive : query.CandidateEndSampleExclusive;
        if (status == SpeakerVerificationStatus.Match)
            priorEvidenceEnd = evEnd;

        return new SpeakerVerificationResult(
            status,
            hasScore ? s.Reported : 0f,
            policy.Threshold,
            query.StreamEpoch,
            evStart,
            evEnd,
            reason,
            ObservedWindows: input.HasFullScore ? 1 : 0,
            MatchedWindows: status == SpeakerVerificationStatus.Match ? 1 : 0,
            RequiredMatches: 1,
            HighConfidenceMatch: status == SpeakerVerificationStatus.Match && highConf,
            AmbiguousWindows: status == SpeakerVerificationStatus.InsufficientEvidence
                && reason is SpeakerVerificationReason.AmbiguousEvidence or SpeakerVerificationReason.AmbiguousSpeakerConflict ? 1 : 0,
            RejectedWindows: status == SpeakerVerificationStatus.Mismatch ? 1 : 0,
            UsedStrongUpstreamEvidence: status == SpeakerVerificationStatus.Match && usedStrong,
            UsedRecentSpeakerPrior: status == SpeakerVerificationStatus.Match && usedPrior,
            RequiredEvidenceEndSampleExclusive: requiredEndSample,
            CentroidScore: hasScore ? s.CentroidScore : 0f,
            BestPrototypeScore: hasScore ? s.BestPrototypeScore : 0f,
            Top2MeanScore: hasScore ? s.Top2MeanScore : 0f,
            CandidateId: query.CandidateId,
            PendingWindowStartSample: status == SpeakerVerificationStatus.Pending ? pendingStartSample : -1,
            PendingWindowEndSampleExclusive: status == SpeakerVerificationStatus.Pending ? pendingEndSample : -1,
            LogLikelihoodRatio: hasScore ? s.LogLikelihoodRatio : 0f,
            CompetitorScore: hasScore ? s.CompetitorScore : float.NaN,
            OrthogonalOwnerScore: hasScore ? s.OrthogonalOwnerScore : float.NaN,
            RawCosineScore: hasScore ? s.RawCosineScore : float.NaN,
            MatchedUserId: status == SpeakerVerificationStatus.Match ? input.Top1UserId : null,
            RunnerUpUserId: input.HasRunnerUp ? input.RunnerUpUserId : null,
            RunnerUpScore: input.HasRunnerUp ? input.RunnerUpScore : float.NaN,
            MarginZ: input.HasRunnerUp ? input.MarginZ : float.NaN);
    }

    public static void DecideCore(
        in SpeakerDecisionPolicy.DecisionInput input,
        SpeakerDecisionPolicy.PurposePolicy policy,
        SpeakerDecisionPolicy.ScoringPolicy scoring,
        out SpeakerVerificationStatus status,
        out SpeakerVerificationReason reason,
        out bool highConfidence,
        out bool usedStrongUpstream,
        out bool usedRecentSpeakerPrior,
        out bool hasReportedScore)
    {
        highConfidence = false;
        usedStrongUpstream = false;
        usedRecentSpeakerPrior = false;
        hasReportedScore = input.HasFullScore;

        SpeakerWindowScore full = input.FullScore;
        SpeakerWindowScore h1 = input.Half1Score;
        SpeakerWindowScore h2 = input.Half2Score;

        float effBase = Math.Max(policy.Threshold, input.EffectiveMatchThreshold);
        float effHc = Math.Max(policy.HighConfidenceThreshold, effBase);
        float halfFloor = input.EffectiveMatchThreshold - policy.HalfSplitFloorMarginZ;
        bool marginOk = !input.HasRunnerUp || (float.IsFinite(input.MarginZ) && input.MarginZ >= policy.CompetitorMargin);
        bool highConfidenceMarginOk = !input.HasRunnerUp || (float.IsFinite(input.MarginZ) && input.MarginZ >= policy.HighConfidenceCompetitorMargin);
        bool bothHalvesFinite = input.HasHalfSplit && h1.IsFinite && h2.IsFinite;
        bool halvesSameSpeaker = string.IsNullOrEmpty(input.Top1UserId)
            || (string.Equals(input.Half1UserId, input.Top1UserId, StringComparison.Ordinal)
                && string.Equals(input.Half2UserId, input.Top1UserId, StringComparison.Ordinal));
        bool halvesClean = bothHalvesFinite
            && halvesSameSpeaker
            && !h1.IsEchoDominated
            && !h2.IsEchoDominated
            && Math.Min(h1.Reported, h2.Reported) >= halfFloor;
        bool h2SameSpeaker = string.IsNullOrEmpty(input.Top1UserId) || string.Equals(input.Half2UserId, input.Top1UserId, StringComparison.Ordinal);
        bool h2MarginOk = !input.HasRunnerUp || (float.IsFinite(input.Half2MarginZ) && input.Half2MarginZ >= policy.CompetitorMargin);
        bool bargeInSecondHalfRescue = input.HasHalfSplit
            && input.Purpose == SpeakerVerificationPurpose.BargeInCommand
            && h2SameSpeaker && h2MarginOk
            && h2.IsFinite && !h2.IsEchoDominated && h2.IsHighConfidence(effBase, effHc);
        bool enforceHalfSplit = input.Purpose != SpeakerVerificationPurpose.Wakeup && input.EffectiveSpeechSamples >= policy.HalfSplitMinSpeechSamples;
        bool halfSplitPassed = !enforceHalfSplit || halvesClean || bargeInSecondHalfRescue;
        bool qualityFinite = float.IsFinite(input.MeanQualityQ);

        // Path A: 300-400ms duration-adaptive high-confidence early exit (requires strong Top-1 vs Top-2 margin).
        if (input.HasFullScore && !full.IsEchoDominated
            && highConfidenceMarginOk
            && input.EffectiveSpeechSamples >= policy.EarlyExitMinSpeechSamples
            && input.EffectiveSpeechSamples < policy.MinimumSpeechSamples)
        {
            float frac = ShortnessFraction(input.EffectiveSpeechSamples, policy.EarlyExitMinSpeechSamples, policy.MinimumSpeechSamples);
            float earlyHcThreshold = Math.Max(effHc, policy.HighConfidenceThreshold + policy.EarlyExitShortDurationMarginZ * frac);
            bool qualityOk = qualityFinite && input.MeanQualityQ >= policy.EarlyExitMinQualityQ;
            bool rawCosOk = float.IsFinite(full.RawCosineScore) && full.RawCosineScore >= policy.EarlyExitMinRawCosine;
            if (qualityOk && rawCosOk && full.IsHighConfidence(effBase, earlyHcThreshold))
            {
                status = SpeakerVerificationStatus.Match;
                reason = SpeakerVerificationReason.HighConfidenceMatch;
                highConfidence = true;
                return;
            }
        }

        // Path B: Regular & high-confidence confirmation (>= MinimumSpeechSamples) with Top-1/Top-2 margin & H1/H2 consistency.
        if (input.HasFullScore && !full.IsEchoDominated && marginOk && input.EffectiveSpeechSamples >= policy.MinimumSpeechSamples && halfSplitPassed)
        {
            if (highConfidenceMarginOk && full.IsHighConfidence(effBase, effHc))
            {
                status = SpeakerVerificationStatus.Match;
                reason = SpeakerVerificationReason.HighConfidenceMatch;
                highConfidence = true;
                return;
            }

            if (full.IsMatch(input.EffectiveMatchThreshold))
            {
                status = SpeakerVerificationStatus.Match;
                reason = SpeakerVerificationReason.MajorityMatch;
                return;
            }
        }

        // Path C: Strong upstream (KWS) or recent-speaker-prior acceleration strictly on short evidence (< MinimumSpeechSamples).
        bool strongUpstream = policy.AllowStrongUpstreamOneVote && input.StrongUpstreamEvidence;
        if ((strongUpstream || input.HasRecentSpeakerPrior)
            && input.HasFullScore && !full.IsEchoDominated && marginOk
            && input.EffectiveSpeechSamples < policy.MinimumSpeechSamples
            && halfSplitPassed && qualityFinite)
        {
            if (strongUpstream
                && input.EffectiveSpeechSamples >= scoring.MinPooledSpeechSamples
                && input.MeanQualityQ >= policy.EarlyExitMinQualityQ * 0.80f
                && full.IsMatch(input.EffectiveMatchThreshold))
            {
                status = SpeakerVerificationStatus.Match;
                reason = SpeakerVerificationReason.StrongUpstreamMatch;
                usedStrongUpstream = true;
                return;
            }

            if (input.HasRecentSpeakerPrior && !strongUpstream
                && input.EffectiveSpeechSamples >= policy.EarlyExitMinSpeechSamples
                && input.MeanQualityQ >= policy.EarlyExitMinQualityQ * 0.90f
                && float.IsFinite(full.RawCosineScore) && full.RawCosineScore >= policy.EarlyExitMinRawCosine
                && full.IsMatch(policy.Threshold))
            {
                status = SpeakerVerificationStatus.Match;
                reason = SpeakerVerificationReason.RecentSpeakerPriorMatch;
                usedRecentSpeakerPrior = true;
                return;
            }
        }

        // Path D1: Streaming lane still catching up to the candidate's received PCM.
        if (!input.RingCaughtUp)
        {
            status = SpeakerVerificationStatus.Pending;
            reason = SpeakerVerificationReason.WaitingForInference;
            return;
        }

        // Path D2: Input still open (barge-in may early-reject clear impostor/echo; single-talk defers rejection).
        if (!input.InputComplete)
        {
            if (input.Purpose == SpeakerVerificationPurpose.BargeInCommand && input.HasFullScore)
            {
                int echoEarlyRejectMin = Math.Max(policy.MinimumSpeechSamples, policy.HalfSplitMinSpeechSamples);
                if (full.IsEchoDominated && input.EffectiveSpeechSamples >= echoEarlyRejectMin)
                {
                    status = SpeakerVerificationStatus.Mismatch;
                    reason = SpeakerVerificationReason.EchoDominatedMismatch;
                    return;
                }

                int earlyRejectMin = Math.Max(policy.HalfSplitMinSpeechSamples, policy.EarlyRejectMinSpeechSamples);
                if (full.IsRejected(policy.Threshold, policy.IndeterminateScoreMargin) && input.EffectiveSpeechSamples >= earlyRejectMin)
                {
                    status = SpeakerVerificationStatus.Mismatch;
                    reason = SpeakerVerificationReason.MajorityMismatch;
                    return;
                }
            }

            status = SpeakerVerificationStatus.Pending;
            reason = input.EffectiveSpeechSamples >= policy.MinimumSpeechSamples
                ? SpeakerVerificationReason.WaitingForEvidence
                : SpeakerVerificationReason.CollectingCandidate;
            return;
        }

        // Path D3: Input complete and streaming lane caught up -> final verdict.
        if (input.HasFullScore)
        {
            if (full.IsEchoDominated)
            {
                status = SpeakerVerificationStatus.Mismatch;
                reason = SpeakerVerificationReason.EchoDominatedMismatch;
                return;
            }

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
                    && qualityFinite && input.MeanQualityQ >= minShortQ
                    && float.IsFinite(full.RawCosineScore) && full.RawCosineScore >= policy.EarlyExitMinRawCosine
                    && full.IsMatch(shortFinalThreshold);
                if ((focusShortMatch || commandShortMatch) && marginOk)
                {
                    status = SpeakerVerificationStatus.Match;
                    reason = SpeakerVerificationReason.CompactedUtteranceMatch;
                    return;
                }

                if ((focusShortMatch || commandShortMatch) && !marginOk)
                {
                    status = SpeakerVerificationStatus.InsufficientEvidence;
                    reason = SpeakerVerificationReason.AmbiguousSpeakerConflict;
                    return;
                }

                if (full.IsRejected(policy.Threshold, policy.IndeterminateScoreMargin))
                {
                    status = SpeakerVerificationStatus.Mismatch;
                    reason = SpeakerVerificationReason.MajorityMismatch;
                    return;
                }

                status = SpeakerVerificationStatus.InsufficientEvidence;
                reason = SpeakerVerificationReason.InsufficientSpeech;
                return;
            }

            if (enforceHalfSplit && bothHalvesFinite && !halvesSameSpeaker && h1.IsMatch(policy.Threshold) && h2.IsMatch(policy.Threshold))
            {
                status = SpeakerVerificationStatus.InsufficientEvidence;
                reason = SpeakerVerificationReason.AmbiguousSpeakerConflict;
                return;
            }

            if (full.IsRejected(policy.Threshold, policy.IndeterminateScoreMargin))
            {
                status = SpeakerVerificationStatus.Mismatch;
                reason = SpeakerVerificationReason.MajorityMismatch;
                return;
            }

            if (!marginOk && full.IsMatch(input.EffectiveMatchThreshold))
            {
                status = SpeakerVerificationStatus.InsufficientEvidence;
                reason = SpeakerVerificationReason.AmbiguousSpeakerConflict;
                return;
            }

            if (enforceHalfSplit && !halfSplitPassed)
            {
                if (bothHalvesFinite && !halvesSameSpeaker)
                {
                    status = SpeakerVerificationStatus.InsufficientEvidence;
                    reason = SpeakerVerificationReason.AmbiguousSpeakerConflict;
                    return;
                }

                if (bothHalvesFinite && (h1.IsEchoDominated || h2.IsEchoDominated))
                {
                    status = SpeakerVerificationStatus.Mismatch;
                    reason = SpeakerVerificationReason.EchoDominatedMismatch;
                    return;
                }

                float rejectFloor = policy.Threshold - policy.IndeterminateScoreMargin - policy.HalfSplitFloorMarginZ;
                if (bothHalvesFinite && Math.Min(h1.Reported, h2.Reported) < rejectFloor)
                {
                    status = SpeakerVerificationStatus.Mismatch;
                    reason = SpeakerVerificationReason.MajorityMismatch;
                    return;
                }
            }

            status = SpeakerVerificationStatus.InsufficientEvidence;
            reason = SpeakerVerificationReason.AmbiguousEvidence;
            return;
        }

        hasReportedScore = false;
        if (input.EchoMaskedSteps > 0 && input.TotalActiveSpeechSamples >= scoring.MinPooledSpeechSamples)
        {
            status = SpeakerVerificationStatus.Mismatch;
            reason = SpeakerVerificationReason.EchoDominatedMismatch;
            return;
        }

        status = SpeakerVerificationStatus.InsufficientEvidence;
        reason = SpeakerVerificationReason.InsufficientSpeech;
    }

    private static float ShortnessFraction(int effectiveSamples, int earlyMinSamples, int fullMinSamples)
    {
        int span = fullMinSamples - earlyMinSamples;
        return span > 0 ? Math.Clamp((fullMinSamples - effectiveSamples) / (float)span, 0f, 1f) : 0f;
    }
}