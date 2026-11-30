using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;
using Xunit;

namespace VoiceBox.Assistant.Tests;

/// <summary>
/// Pure functional-core unit tests for <see cref="SpeakerDecisionPolicy"/>: no speaker model,
/// no worker thread, no cache, and no delays.
/// </summary>
public sealed class SpeakerDecisionPolicyTests
{
    private readonly SpeakerDecisionPolicy _policy = new();

    [Fact]
    public void Step1_ReadFailure_ReturnsUnavailableBeforeInspectingEvidence()
    {
        SpeakerPurposePolicy purpose = Purpose(SpeakerVerificationPurpose.Wakeup);
        SpeakerCandidateProgress progress = Progress(speechSufficient: true, selectedWindows: 3);
        SpeakerEvidenceSummary summary = EmptySummary() with
        {
            MatchedWindows = 2,
            LatestScoredHighConfidence = true,
            LatestScoredMatched = true,
            LatestScoredRange = new SpeakerSampleRange(0, 8000),
            LatestMatchedRange = new SpeakerSampleRange(0, 8000),
        };

        SpeakerEvaluationDecision decision = _policy.Decide(
            in progress,
            in summary,
            purpose,
            SpeakerPurposeCompletionMode.FixedCandidate,
            prefixHighConfidenceEnabled: true,
            readFailure: SpeakerVerificationReason.MissingPurposeBank);

        Assert.Equal(SpeakerEvaluationDecisionKind.Final, decision.Kind);
        Assert.Equal(SpeakerVerificationStatus.Unavailable, decision.Status);
        Assert.Equal(SpeakerVerificationReason.MissingPurposeBank, decision.Reason);
    }

    [Fact]
    public void PriorityOrder_HighConfidenceBeatsStrongUpstreamPriorMajorityAndPrefix()
    {
        SpeakerPurposePolicy purpose = Purpose(SpeakerVerificationPurpose.Wakeup, allowStrongUpstream: true);
        SpeakerCandidateProgress progress = Progress(speechSufficient: true, strongUpstream: true, recentPrior: true, selectedWindows: 2);
        var w1 = new SpeakerSampleRange(0, 8000);
        var w2 = new SpeakerSampleRange(1600, 9600);
        var score = new SpeakerWindowScore(0.92f, 0.94f, 0.93f);
        SpeakerEvidenceSummary summary = EmptySummary() with
        {
            MatchedWindows = 2,
            HasBestScore = true,
            BestWindowScore = score,
            HasLatestScoredWindow = true,
            LatestScoredMatched = true,
            LatestScoredHighConfidence = true,
            LatestScoredRange = w2,
            FirstMatchedRange = w1,
            LatestMatchedRange = w2,
            Prefix = new SpeakerPrefixObservation(SpeakerPrefixObservationState.Scored, new SpeakerSampleRange(0, 4800), score, true, SpeakerVerificationReason.None),
        };

        SpeakerEvaluationDecision decision = _policy.Decide(in progress, in summary, purpose, SpeakerPurposeCompletionMode.FixedCandidate, true);

        Assert.Equal(SpeakerVerificationStatus.Match, decision.Status);
        Assert.Equal(SpeakerVerificationReason.HighConfidenceMatch, decision.Reason);
        Assert.True(decision.HighConfidenceMatch);
        Assert.Equal(1, decision.RequiredMatches);
        Assert.Equal(w2, decision.SupportingRange);
        Assert.Equal(w2.EndSampleExclusive, decision.PriorEvidenceEnd);
    }

    [Fact]
    public void PriorityOrder_StrongUpstreamBeatsRecentOwnerPriorWhenBothPresent()
    {
        SpeakerPurposePolicy purpose = Purpose(SpeakerVerificationPurpose.Wakeup, allowStrongUpstream: true);
        SpeakerCandidateProgress progress = Progress(speechSufficient: true, strongUpstream: true, recentPrior: true, selectedWindows: 1);
        var w1 = new SpeakerSampleRange(0, 8000);
        var score = new SpeakerWindowScore(0.60f, 0.62f, 0.61f);
        SpeakerEvidenceSummary summary = EmptySummary() with
        {
            MatchedWindows = 1,
            HasBestScore = true,
            BestWindowScore = score,
            HasLatestScoredWindow = true,
            LatestScoredMatched = true,
            LatestScoredRange = w1,
            FirstMatchedRange = w1,
            LatestMatchedRange = w1,
        };

        SpeakerEvaluationDecision decision = _policy.Decide(in progress, in summary, purpose, SpeakerPurposeCompletionMode.FixedCandidate, false);

        Assert.Equal(SpeakerVerificationStatus.Match, decision.Status);
        Assert.Equal(SpeakerVerificationReason.StrongUpstreamMatch, decision.Reason);
        Assert.True(decision.UsedStrongUpstreamEvidence);
        Assert.False(decision.UsedRecentOwnerPrior);
    }

    [Fact]
    public void PriorAndStrongUpstream_NeverBypassCurrentSpeakerMatch()
    {
        SpeakerPurposePolicy purpose = Purpose(SpeakerVerificationPurpose.Wakeup, allowStrongUpstream: true);
        SpeakerCandidateProgress progress = Progress(
            inputComplete: true,
            ringCaughtUp: true,
            speechSufficient: true,
            strongUpstream: true,
            recentPrior: true,
            selectedWindows: 1);
        var w1 = new SpeakerSampleRange(0, 8000);
        SpeakerEvidenceSummary summary = EmptySummary() with
        {
            AmbiguousWindows = 1,
            HasBestScore = true,
            BestWindowScore = new SpeakerWindowScore(0.45f, 0.45f, 0.45f),
            HasLatestScoredWindow = true,
            LatestScoredMatched = false,
            LatestScoredRange = w1,
        };

        SpeakerEvaluationDecision decision = _policy.Decide(in progress, in summary, purpose, SpeakerPurposeCompletionMode.FixedCandidate, false);

        Assert.NotEqual(SpeakerVerificationStatus.Match, decision.Status);
        Assert.Equal(SpeakerVerificationStatus.InsufficientEvidence, decision.Status);
    }

    [Fact]
    public void RejectedVote_BlocksOneVoteFastPaths_ButAllowsMajorityMatch()
    {
        SpeakerPurposePolicy purpose = Purpose(SpeakerVerificationPurpose.BargeInCommand, allowStrongUpstream: true, requiredMatches: 2);
        SpeakerCandidateProgress progress = Progress(speechSufficient: true, strongUpstream: true, recentPrior: true, selectedWindows: 3);
        var w1 = new SpeakerSampleRange(0, 8000);
        var w2 = new SpeakerSampleRange(1600, 9600);
        var w3 = new SpeakerSampleRange(3200, 11200);
        var score = new SpeakerWindowScore(0.90f, 0.90f, 0.90f);

        SpeakerEvidenceSummary oneMatchOneReject = EmptySummary() with
        {
            MatchedWindows = 1,
            RejectedWindows = 1,
            HasBestScore = true,
            BestWindowScore = score,
            HasLatestScoredWindow = true,
            LatestScoredMatched = true,
            LatestScoredHighConfidence = true,
            LatestScoredRange = w2,
            FirstMatchedRange = w2,
            LatestMatchedRange = w2,
            FirstRejectedRange = w1,
            LatestRejectedRange = w1,
            Prefix = new SpeakerPrefixObservation(SpeakerPrefixObservationState.Scored, new SpeakerSampleRange(0, 4800), score, true, SpeakerVerificationReason.None),
        };

        SpeakerEvaluationDecision blocked = _policy.Decide(in progress, in oneMatchOneReject, purpose, SpeakerPurposeCompletionMode.SlidingRealtime, true);
        Assert.Equal(SpeakerEvaluationDecisionKind.WaitForAudio, blocked.Kind);

        SpeakerEvidenceSummary twoMatchesOneReject = oneMatchOneReject with
        {
            MatchedWindows = 2,
            LatestScoredRange = w3,
            LatestMatchedRange = w3,
        };
        SpeakerEvaluationDecision majority = _policy.Decide(in progress, in twoMatchesOneReject, purpose, SpeakerPurposeCompletionMode.SlidingRealtime, true);
        Assert.Equal(SpeakerVerificationStatus.Match, majority.Status);
        Assert.Equal(SpeakerVerificationReason.MajorityMatch, majority.Reason);
        Assert.Equal(new SpeakerSampleRange(w2.StartSample, w3.EndSampleExclusive), majority.SupportingRange);
    }

    [Fact]
    public void SupportingRangeAndBestScore_RemainSeparate_AndSubsequentMissingDoesNotClearLatestScored()
    {
        SpeakerPurposePolicy purpose = Purpose(SpeakerVerificationPurpose.Wakeup, allowStrongUpstream: true);
        SpeakerCandidateProgress progress = Progress(speechSufficient: false, hasFocus: true, strongUpstream: true, selectedWindows: 3);
        var w1Best = new SpeakerSampleRange(0, 8000);
        var w2Trigger = new SpeakerSampleRange(1600, 9600);
        var w3Missing = new SpeakerSampleRange(3200, 11200);
        var bestScore = new SpeakerWindowScore(0.75f, 0.77f, 0.76f);
        SpeakerEvidenceSummary summary = EmptySummary() with
        {
            MatchedWindows = 2,
            MissingWindows = 1,
            HasBestScore = true,
            BestWindowScore = bestScore,
            HasLatestScoredWindow = true,
            LatestScoredMatched = true,
            LatestScoredRange = w2Trigger,
            FirstMatchedRange = w1Best,
            LatestMatchedRange = w2Trigger,
            NextMissingWindow = w3Missing,
        };

        SpeakerEvaluationDecision decision = _policy.Decide(in progress, in summary, purpose, SpeakerPurposeCompletionMode.FixedCandidate, false);

        Assert.Equal(SpeakerVerificationStatus.Match, decision.Status);
        Assert.Equal(SpeakerVerificationReason.StrongUpstreamMatch, decision.Reason);
        Assert.Equal(bestScore, decision.ReportedScore);
        Assert.Equal(w2Trigger, decision.SupportingRange);
        Assert.Equal(w2Trigger.EndSampleExclusive, decision.PriorEvidenceEnd);
        Assert.Equal(0, summary.InvalidWindows);
        Assert.Equal(1, summary.MissingWindows);
    }

    [Theory]
    [InlineData("FixedCandidate", false, false, "Mismatch")]
    [InlineData("SlidingRealtime", false, false, "Mismatch")]
    [InlineData("SlidingDeferred", false, false, "Pending")]
    [InlineData("SlidingDeferred", true, false, "Pending")]
    [InlineData("SlidingDeferred", true, true, "Mismatch")]
    public void EarlyMajorityRejection_RespectsPurposeAndCandidateExhaustion(string modeName, bool inputComplete, bool ringCaughtUp, string expectedStatusName)
    {
        SpeakerPurposeCompletionMode mode = Enum.Parse<SpeakerPurposeCompletionMode>(modeName);
        SpeakerVerificationStatus expectedStatus = Enum.Parse<SpeakerVerificationStatus>(expectedStatusName);
        SpeakerPurposePolicy purpose = Purpose(SpeakerVerificationPurpose.SingleTalk, requiredMatches: 2);
        SpeakerCandidateProgress progress = Progress(inputComplete: inputComplete, ringCaughtUp: ringCaughtUp, speechSufficient: true, selectedWindows: 2);
        var w1 = new SpeakerSampleRange(0, 8000);
        var w2 = new SpeakerSampleRange(1600, 9600);
        SpeakerEvidenceSummary summary = EmptySummary() with
        {
            RejectedWindows = 2,
            HasBestScore = true,
            BestWindowScore = new SpeakerWindowScore(0.1f, 0.1f, 0.1f),
            HasLatestScoredWindow = true,
            LatestScoredRange = w2,
            FirstRejectedRange = w1,
            LatestRejectedRange = w2,
        };

        SpeakerEvaluationDecision decision = _policy.Decide(in progress, in summary, purpose, mode, false);
        Assert.Equal(expectedStatus, decision.Status);
    }

    [Theory]
    [InlineData("FixedCandidate", "InsufficientEvidence", "AmbiguousEvidence")]
    [InlineData("SlidingRealtime", "Pending", "WaitingForEvidence")]
    [InlineData("SlidingDeferred", "Pending", "WaitingForEvidence")]
    public void GeometryCompleteOpenCandidate_EndsOnlyForWakeupAndSlidesForRealtimeAndSingleTalk(
        string modeName,
        string expectedStatusName,
        string expectedReasonName)
    {
        SpeakerPurposeCompletionMode mode = Enum.Parse<SpeakerPurposeCompletionMode>(modeName);
        SpeakerVerificationStatus expectedStatus = Enum.Parse<SpeakerVerificationStatus>(expectedStatusName);
        SpeakerVerificationReason expectedReason = Enum.Parse<SpeakerVerificationReason>(expectedReasonName);
        SpeakerPurposePolicy purpose = Purpose(SpeakerVerificationPurpose.Wakeup, windowCount: 3);
        SpeakerCandidateProgress progress = Progress(inputComplete: false, ringCaughtUp: true, speechSufficient: true, selectedWindows: 3, targetWindows: 3);
        SpeakerEvidenceSummary summary = EmptySummary() with { AmbiguousWindows = 3 };

        SpeakerEvaluationDecision decision = _policy.Decide(in progress, in summary, purpose, mode, false);

        Assert.Equal(expectedStatus, decision.Status);
        Assert.Equal(expectedReason, decision.Reason);
    }

    [Fact]
    public void WaitForAudioReasons_DistinguishCollectingCandidateAndWaitingForEvidence()
    {
        SpeakerPurposePolicy purpose = Purpose(SpeakerVerificationPurpose.Wakeup, windowCount: 3);
        SpeakerEvidenceSummary summary = EmptySummary();

        SpeakerCandidateProgress lowSpeechIncomplete = Progress(speechSufficient: false, selectedWindows: 1, targetWindows: 3);
        SpeakerEvaluationDecision r1 = _policy.Decide(in lowSpeechIncomplete, in summary, purpose, SpeakerPurposeCompletionMode.FixedCandidate, false);
        Assert.Equal(SpeakerEvaluationDecisionKind.WaitForAudio, r1.Kind);
        Assert.Equal(SpeakerVerificationReason.CollectingCandidate, r1.Reason);

        SpeakerCandidateProgress enoughSpeechIncomplete = Progress(speechSufficient: true, selectedWindows: 1, targetWindows: 3);
        SpeakerEvaluationDecision r2 = _policy.Decide(in enoughSpeechIncomplete, in summary, purpose, SpeakerPurposeCompletionMode.FixedCandidate, false);
        Assert.Equal(SpeakerEvaluationDecisionKind.WaitForAudio, r2.Kind);
        Assert.Equal(SpeakerVerificationReason.WaitingForEvidence, r2.Reason);

        SpeakerCandidateProgress fullGeometryLowSpeech = Progress(speechSufficient: false, selectedWindows: 3, targetWindows: 3);
        SpeakerEvaluationDecision r3 = _policy.Decide(in fullGeometryLowSpeech, in summary, purpose, SpeakerPurposeCompletionMode.FixedCandidate, false);
        Assert.Equal(SpeakerEvaluationDecisionKind.WaitForAudio, r3.Kind);
        Assert.Equal(SpeakerVerificationReason.CollectingCandidate, r3.Reason);
    }

    [Fact]
    public void InferenceSelection_PrefersExistingJobThenPrefixThenEarliestMissing()
    {
        SpeakerPurposePolicy purpose = Purpose(SpeakerVerificationPurpose.BargeInCommand);
        var activeJob = new SpeakerSampleRange(0, 8000);
        var prefixRange = new SpeakerSampleRange(1600, 6400);
        var missingWindow = new SpeakerSampleRange(1600, 9600);
        SpeakerEvidenceSummary summary = EmptySummary() with
        {
            MissingWindows = 1,
            NextMissingWindow = missingWindow,
            Prefix = new SpeakerPrefixObservation(SpeakerPrefixObservationState.Missing, prefixRange, default, false, SpeakerVerificationReason.None),
        };

        SpeakerCandidateProgress withActive = Progress(activeJob: activeJob);
        SpeakerEvaluationDecision d1 = _policy.Decide(in withActive, in summary, purpose, SpeakerPurposeCompletionMode.SlidingRealtime, true);
        Assert.Equal(SpeakerEvaluationDecisionKind.NeedsInference, d1.Kind);
        Assert.True(d1.IsExistingCandidateJob);
        Assert.Equal(activeJob, d1.PendingWindow);

        SpeakerCandidateProgress noActive = Progress();
        SpeakerEvaluationDecision d2 = _policy.Decide(in noActive, in summary, purpose, SpeakerPurposeCompletionMode.SlidingRealtime, true);
        Assert.Equal(SpeakerEvaluationDecisionKind.NeedsInference, d2.Kind);
        Assert.False(d2.IsExistingCandidateJob);
        Assert.True(d2.IsPrefixJob);
        Assert.Equal(prefixRange, d2.PendingWindow);

        SpeakerEvaluationDecision singleTalk = _policy.Decide(in noActive, in summary, purpose, SpeakerPurposeCompletionMode.SlidingDeferred, true);
        Assert.Equal(SpeakerEvaluationDecisionKind.NeedsInference, singleTalk.Kind);
        Assert.False(singleTalk.IsPrefixJob);
        Assert.Equal(missingWindow, singleTalk.PendingWindow);
    }

    [Fact]
    public void ShortExhaustedCandidate_PrefixFailureReturnsUnavailable_PrefixLowScoreOrIneligibleReturnsInsufficientEvidence()
    {
        SpeakerPurposePolicy purpose = Purpose(SpeakerVerificationPurpose.Wakeup);
        SpeakerCandidateProgress exhaustedShort = Progress(inputComplete: true, ringCaughtUp: true, speechSufficient: true, selectedWindows: 0);
        var prefixRange = new SpeakerSampleRange(0, 4800);

        SpeakerEvidenceSummary failedPrefix = EmptySummary() with
        {
            Prefix = new SpeakerPrefixObservation(SpeakerPrefixObservationState.Failed, prefixRange, default, false, SpeakerVerificationReason.ProviderError),
        };
        SpeakerEvaluationDecision failed = _policy.Decide(in exhaustedShort, in failedPrefix, purpose, SpeakerPurposeCompletionMode.FixedCandidate, true);
        Assert.Equal(SpeakerVerificationStatus.Unavailable, failed.Status);
        Assert.Equal(SpeakerVerificationReason.ProviderError, failed.Reason);

        SpeakerEvidenceSummary lowScorePrefix = EmptySummary() with
        {
            Prefix = new SpeakerPrefixObservation(
                SpeakerPrefixObservationState.Scored,
                prefixRange,
                new SpeakerWindowScore(0.1f, 0.1f, 0.1f),
                IsHighConfidence: false,
                SpeakerVerificationReason.None),
        };
        SpeakerEvaluationDecision lowScore = _policy.Decide(in exhaustedShort, in lowScorePrefix, purpose, SpeakerPurposeCompletionMode.FixedCandidate, true);
        Assert.Equal(SpeakerVerificationStatus.InsufficientEvidence, lowScore.Status);
        Assert.Equal(SpeakerVerificationReason.AmbiguousEvidence, lowScore.Reason);

        SpeakerEvidenceSummary ineligiblePrefix = EmptySummary() with
        {
            Prefix = new SpeakerPrefixObservation(SpeakerPrefixObservationState.Ineligible, prefixRange, default, false, SpeakerVerificationReason.InsufficientSpeech),
        };
        SpeakerCandidateProgress lowSpeechShort = exhaustedShort with { SpeechSufficient = false };
        SpeakerEvaluationDecision ineligible = _policy.Decide(in lowSpeechShort, in ineligiblePrefix, purpose, SpeakerPurposeCompletionMode.FixedCandidate, true);
        Assert.Equal(SpeakerVerificationStatus.InsufficientEvidence, ineligible.Status);
        Assert.Equal(SpeakerVerificationReason.InsufficientSpeech, ineligible.Reason);
    }

    [Theory]
    [InlineData("FixedCandidate", false, "Unavailable", "InferenceOverload")]
    [InlineData("SlidingRealtime", false, "Unavailable", "InferenceOverload")]
    [InlineData("SlidingDeferred", false, "Pending", "WaitingForInference")]
    [InlineData("SlidingDeferred", true, "Unavailable", "InferenceOverload")]
    public void ResolveScheduleReceipt_OverloadedZeroObserved_RespectsInputCompleteAndNeverFabricatesPendingWindow(
        string modeName,
        bool inputComplete,
        string expectedStatusName,
        string expectedReasonName)
    {
        SpeakerPurposeCompletionMode mode = Enum.Parse<SpeakerPurposeCompletionMode>(modeName);
        SpeakerVerificationStatus expectedStatus = Enum.Parse<SpeakerVerificationStatus>(expectedStatusName);
        SpeakerVerificationReason expectedReason = Enum.Parse<SpeakerVerificationReason>(expectedReasonName);
        SpeakerPurposePolicy purpose = Purpose(SpeakerVerificationPurpose.SingleTalk);
        SpeakerCandidateProgress progress = Progress(inputComplete: inputComplete, ringCaughtUp: false);
        SpeakerEvidenceSummary summary = EmptySummary();

        SpeakerEvaluationDecision decision = _policy.ResolveScheduleReceipt(in progress, in summary, purpose, mode, SpeakerScheduleReceipt.Overloaded);

        Assert.Equal(expectedStatus, decision.Status);
        Assert.Equal(expectedReason, decision.Reason);
        Assert.Equal(SpeakerSampleRange.Empty, decision.PendingWindow);
    }

    [Fact]
    public void ResolveScheduleReceipt_MapsCandidateBusyActualWindowAndStopped()
    {
        SpeakerPurposePolicy purpose = Purpose(SpeakerVerificationPurpose.BargeInCommand);
        SpeakerCandidateProgress progress = Progress();
        SpeakerEvidenceSummary summary = EmptySummary();
        var actualWindow = new SpeakerSampleRange(0, 8000);

        SpeakerEvaluationDecision busy = _policy.ResolveScheduleReceipt(
            in progress,
            in summary,
            purpose,
            SpeakerPurposeCompletionMode.SlidingRealtime,
            SpeakerScheduleReceipt.CandidateBusy(actualWindow));
        Assert.Equal(SpeakerVerificationStatus.Pending, busy.Status);
        Assert.Equal(SpeakerVerificationReason.WaitingForInference, busy.Reason);
        Assert.Equal(actualWindow, busy.PendingWindow);

        SpeakerEvaluationDecision stopped = _policy.ResolveScheduleReceipt(
            in progress,
            in summary,
            purpose,
            SpeakerPurposeCompletionMode.SlidingRealtime,
            SpeakerScheduleReceipt.Stopped);
        Assert.Equal(SpeakerVerificationStatus.Unavailable, stopped.Status);
        Assert.Equal(SpeakerVerificationReason.RuntimeStopping, stopped.Reason);
    }

    [Fact]
    public void CompactedUtterance_MatchesShortExhaustedCandidateAndEchoDominatedRejectsEarly()
    {
        SpeakerPurposePolicy purpose = Purpose(SpeakerVerificationPurpose.BargeInCommand, requiredMatches: 2);
        var shortRange = new SpeakerSampleRange(0, 4800);
        var matchScore = new SpeakerWindowScore(0.62f, 0.64f, 0.63f, CalibratedScore: 0.63f, LogLikelihoodRatio: 1.2f);
        SpeakerCandidateProgress exhaustedShort = Progress(inputComplete: true, ringCaughtUp: true, speechSufficient: true, selectedWindows: 0);

        SpeakerEvidenceSummary compactedMatch = EmptySummary() with
        {
            HasBestScore = true,
            BestWindowScore = matchScore,
            Compacted = new SpeakerCompactedObservation(
                SpeakerCompactedObservationState.Scored,
                shortRange,
                SpeakerInferenceMode.CompactedNearEnd,
                4800,
                matchScore,
                IsMatch: true,
                IsHighConfidence: false,
                IsRejected: false,
                SpeakerVerificationReason.None),
        };
        SpeakerEvaluationDecision matched = _policy.Decide(in exhaustedShort, in compactedMatch, purpose, SpeakerPurposeCompletionMode.SlidingRealtime, false);
        Assert.Equal(SpeakerVerificationStatus.Match, matched.Status);
        Assert.Equal(SpeakerVerificationReason.CompactedUtteranceMatch, matched.Reason);
        Assert.Equal(shortRange, matched.SupportingRange);

        // Echo-dominated compacted evidence rejects immediately even before input completes.
        SpeakerCandidateProgress openCandidate = Progress(inputComplete: false, ringCaughtUp: true, speechSufficient: false, selectedWindows: 0);
        var echoScore = new SpeakerWindowScore(0.15f, 0.16f, 0.15f, CalibratedScore: 0.15f, LogLikelihoodRatio: -5.0f, CompetitorScore: 0.92f, IsEchoDominated: true);
        SpeakerEvidenceSummary echoDominated = EmptySummary() with
        {
            HasBestScore = true,
            BestWindowScore = echoScore,
            HasEchoDominatedEvidence = true,
            Compacted = new SpeakerCompactedObservation(
                SpeakerCompactedObservationState.Scored,
                shortRange,
                SpeakerInferenceMode.CompactedNearEnd,
                4800,
                echoScore,
                IsMatch: false,
                IsHighConfidence: false,
                IsRejected: true,
                SpeakerVerificationReason.None,
                HasEchoMasking: true),
        };
        SpeakerEvaluationDecision rejected = _policy.Decide(in openCandidate, in echoDominated, purpose, SpeakerPurposeCompletionMode.SlidingRealtime, false);
        Assert.Equal(SpeakerVerificationStatus.Mismatch, rejected.Status);
        Assert.Equal(SpeakerVerificationReason.EchoDominatedMismatch, rejected.Reason);
    }

    [Fact]
    public void MultiWindowFusedEmbedding_MatchesAmbiguousWindowsViaAggregatedMatch()
    {
        SpeakerPurposePolicy purpose = Purpose(SpeakerVerificationPurpose.BargeInCommand, requiredMatches: 2);
        SpeakerCandidateProgress progress = Progress(inputComplete: false, ringCaughtUp: true, speechSufficient: true, selectedWindows: 2);
        var w1 = new SpeakerSampleRange(0, 8000);
        var w2 = new SpeakerSampleRange(1600, 9600);
        var fusedScore = new SpeakerWindowScore(0.64f, 0.65f, 0.64f, CalibratedScore: 0.64f, LogLikelihoodRatio: 1.4f);

        SpeakerEvidenceSummary summary = EmptySummary() with
        {
            AmbiguousWindows = 2,
            HasBestScore = true,
            BestWindowScore = fusedScore,
            HasLatestScoredWindow = true,
            LatestScoredRange = w2,
            HasFusedScore = true,
            FusedScore = fusedScore,
            FusedIsMatch = true,
            CumulativeLlr = 1.4f,
        };

        SpeakerEvaluationDecision decision = _policy.Decide(in progress, in summary, purpose, SpeakerPurposeCompletionMode.SlidingRealtime, false);
        Assert.Equal(SpeakerVerificationStatus.Match, decision.Status);
        Assert.Equal(SpeakerVerificationReason.AggregatedMatch, decision.Reason);
        Assert.Equal(fusedScore, decision.ReportedScore);
    }

    [Fact]
    public void SchedulingPriority_EchoMaskedCompactedRunsBeforeRawWindow_CleanCompactedRunsAfterRawWindow()
    {
        SpeakerPurposePolicy purpose = Purpose(SpeakerVerificationPurpose.BargeInCommand, requiredMatches: 2);
        SpeakerCandidateProgress progress = Progress(inputComplete: false, ringCaughtUp: true, speechSufficient: true, selectedWindows: 1);
        var rawRange = new SpeakerSampleRange(0, 8000);
        var compactedRange = new SpeakerSampleRange(0, 9600);

        SpeakerEvidenceSummary echoMaskedSummary = EmptySummary() with
        {
            MissingWindows = 1,
            NextMissingWindow = rawRange,
            Compacted = new SpeakerCompactedObservation(
                SpeakerCompactedObservationState.Missing,
                compactedRange,
                SpeakerInferenceMode.CompactedNearEnd,
                4800,
                default,
                false,
                false,
                false,
                SpeakerVerificationReason.None,
                HasEchoMasking: true),
        };
        SpeakerEvaluationDecision echoDecision = _policy.Decide(in progress, in echoMaskedSummary, purpose, SpeakerPurposeCompletionMode.SlidingRealtime, false);
        Assert.Equal(SpeakerEvaluationDecisionKind.NeedsInference, echoDecision.Kind);
        Assert.Equal(SpeakerInferenceMode.CompactedNearEnd, echoDecision.RequestedMode);
        Assert.Equal(compactedRange, echoDecision.PendingWindow);

        SpeakerEvidenceSummary cleanSummary = echoMaskedSummary with
        {
            Compacted = echoMaskedSummary.Compacted with { Mode = SpeakerInferenceMode.CompactedClean, HasEchoMasking = false },
        };
        SpeakerEvaluationDecision cleanDecision = _policy.Decide(in progress, in cleanSummary, purpose, SpeakerPurposeCompletionMode.SlidingRealtime, false);
        Assert.Equal(SpeakerEvaluationDecisionKind.NeedsInference, cleanDecision.Kind);
        Assert.Equal(SpeakerInferenceMode.RawWindow, cleanDecision.RequestedMode);
        Assert.Equal(rawRange, cleanDecision.PendingWindow);
    }

    private static SpeakerPurposePolicy Purpose(
        SpeakerVerificationPurpose purpose,
        bool allowStrongUpstream = true,
        int windowCount = 3,
        int requiredMatches = 2)
        => new(
            purpose,
            Enabled: true,
            Threshold: 0.5f,
            HighConfidenceThreshold: 0.8f,
            IndeterminateScoreMargin: 0.08f,
            WindowCount: windowCount,
            RequiredMatches: requiredMatches,
            MinimumSpeechSamples: 4800,
            InferenceTimeout: TimeSpan.FromMilliseconds(250),
            RecentOwnerPriorSamples: 32000,
            AllowStrongUpstreamOneVote: allowStrongUpstream);

    private static SpeakerCandidateProgress Progress(
        bool inputComplete = false,
        bool ringCaughtUp = true,
        bool speechSufficient = true,
        int selectedWindows = 0,
        int targetWindows = 3,
        bool hasFocus = false,
        bool strongUpstream = false,
        bool recentPrior = false,
        SpeakerSampleRange activeJob = default)
        => new(
            inputComplete,
            ringCaughtUp,
            speechSufficient ? 8000 : 0,
            speechSufficient,
            selectedWindows,
            targetWindows,
            RequiredEvidenceEnd: 11200,
            hasFocus,
            strongUpstream,
            recentPrior,
            activeJob.IsValid ? activeJob : SpeakerSampleRange.Empty);

    private static SpeakerEvidenceSummary EmptySummary()
        => new(
            0,
            0,
            0,
            0,
            0,
            0,
            false,
            default,
            false,
            false,
            false,
            SpeakerSampleRange.Empty,
            SpeakerSampleRange.Empty,
            SpeakerSampleRange.Empty,
            SpeakerSampleRange.Empty,
            SpeakerSampleRange.Empty,
            SpeakerSampleRange.Empty,
            SpeakerVerificationReason.None,
            SpeakerPrefixObservation.NotApplicable);
}
