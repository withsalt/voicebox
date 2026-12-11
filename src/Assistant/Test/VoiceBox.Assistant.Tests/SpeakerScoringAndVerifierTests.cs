using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.Speaker.Controllers;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;
using VoiceBox.Assistant.Modules.Speaker.State;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Core.Services.AudioService.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class SpeakerScoringAndVerifierTests
{
    private static readonly float[] OwnerBase = FakeSpeakerService.Normalize([1f, 0f, 0f, 0f]);
    private static readonly float[] OwnerProto1 = FakeSpeakerService.Normalize([0.99f, 0.14f, 0f, 0f]);
    private static readonly float[] OwnerProto2 = FakeSpeakerService.Normalize([0.99f, -0.14f, 0f, 0f]);
    private static readonly float[] TtsCompetitor = FakeSpeakerService.Normalize([0f, 0f, 1f, 0f]);
    private static readonly float[] Impostor = FakeSpeakerService.Normalize([0f, 0f, 0f, 1f]);

    [Fact]
    public void SpeakerScoringBackend_EchoDominanceHardRejectsAndDurationWeightsLlr()
    {
        SpeakerPrototypeBank bank = CreateOwnerBank();
        SpeakerScoringPolicy scoring = CreateDefaultScoringPolicy();
        var competitors = new SpeakerCompetitorBank(maxPrototypes: 4);
        competitors.ObservePrototype(TtsCompetitor);

        float[] ownerWithStrongTts = FakeSpeakerService.Normalize([0.20f, 0f, 0.98f, 0f]);
        SpeakerWindowScore echoScore = SpeakerScoringBackend.Score(
            ownerWithStrongTts,
            bank,
            threshold: 0.65f,
            indeterminateMargin: 0.10f,
            scoring,
            competitors.Snapshot,
            speechDurationSeconds: 0.6f,
            meanNearEndProbability: 0.5f,
            isDoubleTalkContext: true);

        Assert.True(echoScore.IsEchoDominated);
        Assert.False(echoScore.IsMatch(0.65f));
        Assert.True(echoScore.IsRejected(0.65f, 0.10f));
        Assert.True(echoScore.LogLikelihoodRatio <= -2.0f);

        SpeakerWindowScore shortOwner = SpeakerScoringBackend.Score(
            OwnerBase,
            bank,
            threshold: 0.65f,
            indeterminateMargin: 0.10f,
            scoring,
            competitors: null,
            speechDurationSeconds: 0.15f,
            meanNearEndProbability: float.NaN,
            isDoubleTalkContext: false);
        SpeakerWindowScore longOwner = SpeakerScoringBackend.Score(
            OwnerBase,
            bank,
            threshold: 0.65f,
            indeterminateMargin: 0.10f,
            scoring,
            competitors: null,
            speechDurationSeconds: 1.50f,
            meanNearEndProbability: float.NaN,
            isDoubleTalkContext: false);

        Assert.True(shortOwner.IsMatch(0.65f));
        Assert.True(longOwner.IsHighConfidence(0.65f, 0.80f));
        Assert.True(longOwner.QualityWeight > shortOwner.QualityWeight);
        Assert.True(longOwner.LogLikelihoodRatio > shortOwner.LogLikelihoodRatio);
    }

    [Fact]
    public async Task SpeakerVerifier_LazyScoring_ReactsToLiveCompetitorWithoutReExtractingEmbedding()
    {
        using var service = new FakeSpeakerService(sampleRate: 16000, embeddingSize: 4, windowSamples: 4000, hopSamples: 2000, threshold: 0.65f);
        // Raw cosine with OwnerBase is ~0.55 (< 0.65 threshold), while orthogonalized cosine wrt TtsCompetitor is ~1.0!
        service.SetCaptureEmbedding([0.55f, 0f, 0.835f, 0f]);

        SpeakerCaptureDescriptor descriptor = CreateDescriptor();
        var options = new VoiceAssistantSpeakerOptions();
        options.Confirmation.Enable = true;
        options.Confirmation.WindowCount = 1;
        options.Confirmation.RequiredMatches = 1;
        options.Confirmation.MinimumSpeechMs = 150;
        options.Confirmation.Threshold = 0.65f;
        options.Confirmation.HighConfidenceThreshold = 0.80f;
        options.Confirmation.IndeterminateScoreMargin = 0.08f;

        var purposes = new SpeakerPurposeSet(Wakeup: false, BargeInCommand: true, SingleTalk: false);
        SpeakerVerificationPolicy policy = SpeakerVerificationPolicy.Create(service, options, 16000, 1, purposes);
        OwnerSpeakerProfileVariant variant = CreateVariant(descriptor);

        using var verifier = new SpeakerVerifier(service, policy, variant, descriptor, NullLogger.Instance);
        verifier.Start();
        try
        {
            float[] speech = CreateSpeechSamples(4000, amplitude: 0.25f);
            verifier.OnSpeakerCapture(CreateFrame(streamEpoch: 1, startSample: 0, speech, descriptor.FrontendFingerprint));

            SpeakerCandidateId candidateId = verifier.NewCandidateId();
            var query = new SpeakerEvidenceQuery(
                SpeakerVerificationPurpose.BargeInCommand,
                StreamEpoch: 1,
                CandidateStartSample: 0,
                CandidateEndSampleExclusive: 4000,
                InputComplete: true,
                CandidateId: candidateId);

            SpeakerVerificationResult beforeCompetitor = await verifier.WaitForDecisionAsync(query, TimeSpan.FromSeconds(2));
            Assert.NotEqual(SpeakerVerificationStatus.Match, beforeCompetitor.Status);
            int extractsBefore = service.ExtractCallCount;
            Assert.True(extractsBefore >= 1);

            // Online TTS competitor arrives: lazy re-scoring must rescue the cached embedding with ZERO new ExtractEmbedding calls.
            Assert.True(verifier.Competitors.ObservePrototype(TtsCompetitor));

            SpeakerVerificationResult afterCompetitor = verifier.Evaluate(in query);
            Assert.Equal(extractsBefore, service.ExtractCallCount);
            Assert.Equal(SpeakerVerificationStatus.Match, afterCompetitor.Status);
            Assert.True(afterCompetitor.OrthogonalOwnerScore > 0.90f);
        }
        finally
        {
            await verifier.StopAsync();
        }
    }

    [Fact]
    public async Task SpeakerVerifier_SingleTalk_SlidingDeferred_DoesNotRejectBeforeInputComplete()
    {
        using var service = new FakeSpeakerService(sampleRate: 16000, embeddingSize: 4, windowSamples: 4000, hopSamples: 2000, threshold: 0.65f);
        service.SetCaptureEmbedding(Impostor);

        SpeakerCaptureDescriptor descriptor = CreateDescriptor();
        var options = new VoiceAssistantSpeakerOptions();
        options.Confirmation.Enable = true;
        options.Confirmation.WindowCount = 1;
        options.Confirmation.RequiredMatches = 1;
        options.Confirmation.MinimumSpeechMs = 150;
        options.Confirmation.Threshold = 0.65f;
        options.Confirmation.HighConfidenceThreshold = 0.80f;

        var purposes = new SpeakerPurposeSet(Wakeup: false, BargeInCommand: false, SingleTalk: true);
        SpeakerVerificationPolicy policy = SpeakerVerificationPolicy.Create(service, options, 16000, 1, purposes);
        OwnerSpeakerProfileVariant variant = CreateVariant(descriptor);

        using var verifier = new SpeakerVerifier(service, policy, variant, descriptor, NullLogger.Instance);
        verifier.Start();
        try
        {
            float[] speech = CreateSpeechSamples(4000, amplitude: 0.25f);
            verifier.OnSpeakerCapture(CreateFrame(streamEpoch: 1, startSample: 0, speech, descriptor.FrontendFingerprint));

            SpeakerCandidateId candidateId = verifier.NewCandidateId();
            var openQuery = new SpeakerEvidenceQuery(
                SpeakerVerificationPurpose.SingleTalk,
                StreamEpoch: 1,
                CandidateStartSample: 0,
                CandidateEndSampleExclusive: 4000,
                InputComplete: false,
                CandidateId: candidateId);

            // Trigger inference and wait deterministically for the raw window embedding to land in the cache.
            _ = verifier.Evaluate(in openQuery);
            DateTime deadline = DateTime.UtcNow.AddSeconds(2);
            while (!verifier.Cache.TryGet(1, 0, 4000, out _))
            {
                TimeSpan remaining = deadline - DateTime.UtcNow;
                Assert.True(remaining > TimeSpan.Zero, "Expected window embedding to be cached before deadline.");
                await verifier.EvidenceChanged.WaitAsync(remaining);
            }

            Assert.True(verifier.Cache.TryGet(1, 0, 4000, out _));
            SpeakerVerificationResult openResult = verifier.Evaluate(in openQuery);
            Assert.Equal(1, openResult.ObservedWindows);
            Assert.Equal(1, openResult.RejectedWindows);
            Assert.Equal(SpeakerVerificationStatus.Pending, openResult.Status);

            SpeakerEvidenceQuery completedQuery = openQuery with
            {
                InputComplete = true,
            };
            SpeakerVerificationResult finalResult = await verifier.WaitForDecisionAsync(completedQuery, TimeSpan.FromSeconds(2));
            Assert.Equal(SpeakerVerificationStatus.Mismatch, finalResult.Status);

            // Re-evaluating the same finalized candidate under NullLogger (Debug disabled) must still count it once.
            _ = verifier.Evaluate(in completedQuery);
            _ = verifier.Evaluate(in completedQuery);
            Assert.Equal(1, verifier.Diagnostics.Snapshot().FinalCandidates);
        }
        finally
        {
            await verifier.StopAsync();
        }
    }

    [Fact]
    public void SpeakerDecisionPolicy_AllBranches_PreserveFullMetadataAndPriorEvidenceEnd()
    {
        var policy = new SpeakerPurposePolicy(0.65f, 0.80f, 0.08f, 3, 2, 2400, TimeSpan.FromMilliseconds(500), 16000, AllowStrongUpstreamOneVote: true);
        var query = new SpeakerEvidenceQuery(SpeakerVerificationPurpose.BargeInCommand, 7, 1000, 9000, InputComplete: false, CandidateId: new SpeakerCandidateId(42));
        var rangeA = new SpeakerSampleRange(1000, 5000);
        var rangeB = new SpeakerSampleRange(3000, 7000);
        var rangeC = new SpeakerSampleRange(5000, 9000);
        var hiScore = new SpeakerWindowScore(0.86f, 0.91f, 0.88f, 0.89f, 3.2f, 0.12f, 0.90f, IsEchoDominated: false);
        var matchScore = new SpeakerWindowScore(0.70f, 0.76f, 0.73f, 0.74f, 1.4f, 0.18f, 0.77f, IsEchoDominated: false);
        var fusedScore = new SpeakerWindowScore(0.71f, 0.75f, 0.72f, 0.73f, 1.9f, 0.21f, 0.76f, IsEchoDominated: false);
        var echoScore = new SpeakerWindowScore(0.32f, 0.35f, 0.33f, 0.28f, -3.5f, 0.92f, 0.20f, IsEchoDominated: true);
        var rejectScore = new SpeakerWindowScore(0.25f, 0.30f, 0.27f, 0.26f, -2.4f, 0.15f, 0.29f, IsEchoDominated: false);
        var ambigScore = new SpeakerWindowScore(0.61f, 0.63f, 0.62f, 0.62f, 0.1f, 0.25f, 0.64f, IsEchoDominated: false);

        SpeakerVerificationResult Eval(
            in SpeakerCandidateProgress progress,
            in SpeakerEvidenceSummary summary,
            SpeakerPurposeCompletionMode mode,
            out long priorEnd,
            SpeakerVerificationReason readFailure = SpeakerVerificationReason.None)
        {
            SpeakerEvaluationDecision decision = SpeakerDecisionPolicy.Decide(in progress, in summary, policy, mode, readFailure);
            var snapshot = new SpeakerEvidenceReadSnapshot(policy, mode, readFailure, 1, progress, summary);
            return SpeakerDecisionPolicy.BuildResult(in query, in snapshot, in decision, out priorEnd);
        }

        static void AssertWindowScore(in SpeakerVerificationResult result, in SpeakerWindowScore expected)
        {
            Assert.Equal(expected.Reported, result.Score);
            Assert.Equal(expected.CentroidScore, result.CentroidScore);
            Assert.Equal(expected.BestPrototypeScore, result.BestPrototypeScore);
            Assert.Equal(expected.Top2MeanScore, result.Top2MeanScore);
            Assert.Equal(expected.LogLikelihoodRatio, result.LogLikelihoodRatio);
            Assert.Equal(expected.CompetitorScore, result.CompetitorScore);
            Assert.Equal(expected.OrthogonalOwnerScore, result.OrthogonalOwnerScore);
        }

        // 1. HighConfidenceMatch
        var pHc = new SpeakerCandidateProgress(false, false, 4000, true, 1, 3, 9000, false, false, false, SpeakerSampleRange.Empty, 4000);
        var sHc = new SpeakerEvidenceSummary(
            1, 0, 0, 0, 0, 0, true, hiScore, true, true, true, rangeA, rangeA, rangeA,
            SpeakerSampleRange.Empty, SpeakerSampleRange.Empty, SpeakerSampleRange.Empty, SpeakerVerificationReason.None, 1000);
        SpeakerVerificationResult rHc = Eval(in pHc, in sHc, SpeakerPurposeCompletionMode.SlidingRealtime, out long priorHc);
        Assert.Equal(SpeakerVerificationStatus.Match, rHc.Status);
        Assert.Equal(SpeakerVerificationReason.HighConfidenceMatch, rHc.Reason);
        Assert.True(rHc.HighConfidenceMatch);
        Assert.False(rHc.UsedStrongUpstreamEvidence);
        Assert.False(rHc.UsedRecentOwnerPrior);
        Assert.Equal(5000, priorHc);
        AssertWindowScore(in rHc, in hiScore);

        // 2. StrongUpstreamMatch
        var pStrong = pHc with { StrongUpstreamEvidence = true };
        var sMatch = sHc with { BestWindowScore = matchScore, LatestScoredHighConfidence = false };
        SpeakerVerificationResult rStrong = Eval(in pStrong, in sMatch, SpeakerPurposeCompletionMode.SlidingRealtime, out long priorStrong);
        Assert.Equal(SpeakerVerificationStatus.Match, rStrong.Status);
        Assert.Equal(SpeakerVerificationReason.StrongUpstreamMatch, rStrong.Reason);
        Assert.False(rStrong.HighConfidenceMatch);
        Assert.True(rStrong.UsedStrongUpstreamEvidence);
        Assert.False(rStrong.UsedRecentOwnerPrior);
        Assert.Equal(5000, priorStrong);
        AssertWindowScore(in rStrong, in matchScore);

        // 3. RecentOwnerPriorMatch
        var pPrior = pHc with { HasRecentOwnerPrior = true };
        SpeakerVerificationResult rPrior = Eval(in pPrior, in sMatch, SpeakerPurposeCompletionMode.SlidingRealtime, out long priorRecent);
        Assert.Equal(SpeakerVerificationStatus.Match, rPrior.Status);
        Assert.Equal(SpeakerVerificationReason.RecentOwnerPriorMatch, rPrior.Reason);
        Assert.False(rPrior.UsedStrongUpstreamEvidence);
        Assert.True(rPrior.UsedRecentOwnerPrior);
        Assert.Equal(5000, priorRecent);

        // 4. MajorityMatch
        var sMaj = sMatch with { MatchedWindows = 2, FirstMatchedRange = rangeA, LatestMatchedRange = rangeB };
        SpeakerVerificationResult rMaj = Eval(in pHc, in sMaj, SpeakerPurposeCompletionMode.SlidingRealtime, out long priorMaj);
        Assert.Equal(SpeakerVerificationStatus.Match, rMaj.Status);
        Assert.Equal(SpeakerVerificationReason.MajorityMatch, rMaj.Reason);
        Assert.Equal(1000, rMaj.EvidenceStartSample);
        Assert.Equal(7000, rMaj.EvidenceEndSampleExclusive);
        Assert.Equal(7000, priorMaj);
        AssertWindowScore(in rMaj, in matchScore);

        // 5. CompactedUtteranceMatch
        var compactedMatch = new SpeakerCompactedObservation(SpeakerCompactedObservationState.Scored, rangeC, SpeakerInferenceMode.CompactedClean, 4000, matchScore, true, false, false, SpeakerVerificationReason.None);
        var sCompMatch = sMatch with { MatchedWindows = 0, LatestScoredMatched = false, Compacted = compactedMatch };
        SpeakerVerificationResult rCompMatch = Eval(in pHc, in sCompMatch, SpeakerPurposeCompletionMode.SlidingRealtime, out long priorComp);
        Assert.Equal(SpeakerVerificationStatus.Match, rCompMatch.Status);
        Assert.Equal(SpeakerVerificationReason.CompactedUtteranceMatch, rCompMatch.Reason);
        Assert.Equal(9000, priorComp);
        AssertWindowScore(in rCompMatch, in matchScore);

        // 6. AggregatedMatch
        var sAgg = new SpeakerEvidenceSummary(
            1, 0, 1, 0, 0, 0, true, ambigScore, true, false, false, rangeB, rangeA, rangeA,
            SpeakerSampleRange.Empty, SpeakerSampleRange.Empty, SpeakerSampleRange.Empty, SpeakerVerificationReason.None, 3000,
            HasFusedScore: true, FusedScore: fusedScore, FusedIsMatch: true, CumulativeLlr: 1.9f);
        SpeakerVerificationResult rAgg = Eval(in pHc, in sAgg, SpeakerPurposeCompletionMode.SlidingRealtime, out long priorAgg);
        Assert.Equal(SpeakerVerificationStatus.Match, rAgg.Status);
        Assert.Equal(SpeakerVerificationReason.AggregatedMatch, rAgg.Reason);
        Assert.Equal(5000, priorAgg);
        AssertWindowScore(in rAgg, in fusedScore);

        // 7. EchoDominatedMismatch
        var compactedEcho = new SpeakerCompactedObservation(SpeakerCompactedObservationState.Scored, rangeB, SpeakerInferenceMode.CompactedNearEnd, 4000, echoScore, false, false, true, SpeakerVerificationReason.None, HasEchoMasking: true);
        var sEcho = new SpeakerEvidenceSummary(
            0, 1, 0, 0, 0, 0, true, echoScore, true, false, false, rangeB, SpeakerSampleRange.Empty, SpeakerSampleRange.Empty,
            rangeB, rangeB, SpeakerSampleRange.Empty, SpeakerVerificationReason.None, 3000, Compacted: compactedEcho, HasEchoDominatedEvidence: true);
        SpeakerVerificationResult rEcho = Eval(in pHc, in sEcho, SpeakerPurposeCompletionMode.SlidingRealtime, out long priorEcho);
        Assert.Equal(SpeakerVerificationStatus.Mismatch, rEcho.Status);
        Assert.Equal(SpeakerVerificationReason.EchoDominatedMismatch, rEcho.Reason);
        Assert.Equal(0, priorEcho);
        AssertWindowScore(in rEcho, in echoScore);

        // 8. MajorityMismatch
        var sRej = new SpeakerEvidenceSummary(
            0, 2, 0, 0, 0, 0, true, rejectScore, true, false, false, rangeB, SpeakerSampleRange.Empty, SpeakerSampleRange.Empty,
            rangeA, rangeB, SpeakerSampleRange.Empty, SpeakerVerificationReason.None, 3000);
        SpeakerVerificationResult rRej = Eval(in pHc, in sRej, SpeakerPurposeCompletionMode.SlidingRealtime, out long priorRej);
        Assert.Equal(SpeakerVerificationStatus.Mismatch, rRej.Status);
        Assert.Equal(SpeakerVerificationReason.MajorityMismatch, rRej.Reason);
        Assert.Equal(0, priorRej);
        AssertWindowScore(in rRej, in rejectScore);

        // 9. NeedsInference + ResolveScheduleReceipt (Queued, CandidateBusy, Stopped, Overloaded)
        var sMissing = new SpeakerEvidenceSummary(
            0, 0, 1, 1, 0, 0, true, ambigScore, true, false, false, rangeA, SpeakerSampleRange.Empty, SpeakerSampleRange.Empty,
            SpeakerSampleRange.Empty, SpeakerSampleRange.Empty, rangeC, SpeakerVerificationReason.None, 1000, CumulativeLlr: 0.25f);
        SpeakerEvaluationDecision needInf = SpeakerDecisionPolicy.Decide(in pHc, in sMissing, policy, SpeakerPurposeCompletionMode.SlidingRealtime);
        Assert.Equal(SpeakerEvaluationDecisionKind.NeedsInference, needInf.Kind);
        Assert.Equal(rangeC, needInf.PendingWindow);

        var readMissing = new SpeakerEvidenceReadSnapshot(policy, SpeakerPurposeCompletionMode.SlidingRealtime, SpeakerVerificationReason.None, 1, pHc, sMissing);
        SpeakerEvaluationDecision queuedDec = SpeakerDecisionPolicy.ResolveScheduleReceipt(in pHc, in sMissing, policy, SpeakerPurposeCompletionMode.SlidingRealtime, SpeakerScheduleReceipt.Queued(rangeC));
        SpeakerVerificationResult rQueued = SpeakerDecisionPolicy.BuildResult(in query, in readMissing, in queuedDec, out _);
        Assert.Equal(SpeakerVerificationStatus.Pending, rQueued.Status);
        Assert.Equal(SpeakerVerificationReason.WaitingForInference, rQueued.Reason);
        Assert.Equal(5000, rQueued.PendingWindowStartSample);
        Assert.Equal(9000, rQueued.PendingWindowEndSampleExclusive);
        Assert.Equal(0.25f, rQueued.LogLikelihoodRatio);
        Assert.Equal(ambigScore.CompetitorScore, rQueued.CompetitorScore);
        Assert.Equal(ambigScore.OrthogonalOwnerScore, rQueued.OrthogonalOwnerScore);

        SpeakerEvaluationDecision busyDec = SpeakerDecisionPolicy.ResolveScheduleReceipt(in pHc, in sMissing, policy, SpeakerPurposeCompletionMode.SlidingRealtime, SpeakerScheduleReceipt.CandidateBusy(rangeA));
        SpeakerVerificationResult rBusy = SpeakerDecisionPolicy.BuildResult(in query, in readMissing, in busyDec, out _);
        Assert.Equal(SpeakerVerificationStatus.Pending, rBusy.Status);
        Assert.Equal(1000, rBusy.PendingWindowStartSample);
        Assert.Equal(5000, rBusy.PendingWindowEndSampleExclusive);

        SpeakerEvaluationDecision stoppedDec = SpeakerDecisionPolicy.ResolveScheduleReceipt(in pHc, in sMissing, policy, SpeakerPurposeCompletionMode.SlidingRealtime, SpeakerScheduleReceipt.Stopped);
        SpeakerVerificationResult rStopped = SpeakerDecisionPolicy.BuildResult(in query, in readMissing, in stoppedDec, out _);
        Assert.Equal(SpeakerVerificationStatus.Unavailable, rStopped.Status);
        Assert.Equal(SpeakerVerificationReason.RuntimeStopping, rStopped.Reason);

        var sNoObs = new SpeakerEvidenceSummary(
            0, 0, 0, 1, 0, 0, false, default, false, false, false, SpeakerSampleRange.Empty, SpeakerSampleRange.Empty, SpeakerSampleRange.Empty,
            SpeakerSampleRange.Empty, SpeakerSampleRange.Empty, rangeC, SpeakerVerificationReason.None, -1);
        var readNoObs = new SpeakerEvidenceReadSnapshot(policy, SpeakerPurposeCompletionMode.SlidingRealtime, SpeakerVerificationReason.None, 1, pHc, sNoObs);
        SpeakerEvaluationDecision overloadDec = SpeakerDecisionPolicy.ResolveScheduleReceipt(in pHc, in sNoObs, policy, SpeakerPurposeCompletionMode.SlidingRealtime, SpeakerScheduleReceipt.Overloaded);
        SpeakerVerificationResult rOverload = SpeakerDecisionPolicy.BuildResult(in query, in readNoObs, in overloadDec, out _);
        Assert.Equal(SpeakerVerificationStatus.Unavailable, rOverload.Status);
        Assert.Equal(SpeakerVerificationReason.InferenceOverload, rOverload.Reason);

        SpeakerEvaluationDecision deferredOverload = SpeakerDecisionPolicy.ResolveScheduleReceipt(in pHc, in sNoObs, policy, SpeakerPurposeCompletionMode.SlidingDeferred, SpeakerScheduleReceipt.Overloaded);
        Assert.Equal(SpeakerVerificationStatus.Pending, deferredOverload.Status);

        // 10. WaitForAudio
        var sWait = new SpeakerEvidenceSummary(
            0, 0, 1, 0, 0, 0, true, ambigScore, true, false, false, rangeA, SpeakerSampleRange.Empty, SpeakerSampleRange.Empty,
            SpeakerSampleRange.Empty, SpeakerSampleRange.Empty, SpeakerSampleRange.Empty, SpeakerVerificationReason.None, 1000, CumulativeLlr: 0.1f);
        SpeakerVerificationResult rWait = Eval(in pHc, in sWait, SpeakerPurposeCompletionMode.SlidingRealtime, out _);
        Assert.Equal(SpeakerVerificationStatus.Pending, rWait.Status);
        Assert.Equal(SpeakerVerificationReason.WaitingForEvidence, rWait.Reason);
        Assert.Equal(-1, rWait.PendingWindowStartSample);
        Assert.Equal(-1, rWait.PendingWindowEndSampleExclusive);

        // 11. InsufficientEvidence (exhausted ambiguous)
        var pExhausted = pHc with { InputComplete = true, RingCaughtUp = true, SelectedWindowCount = 3 };
        SpeakerVerificationResult rInsuff = Eval(in pExhausted, in sWait, SpeakerPurposeCompletionMode.SlidingRealtime, out _);
        Assert.Equal(SpeakerVerificationStatus.InsufficientEvidence, rInsuff.Status);
        Assert.Equal(SpeakerVerificationReason.AmbiguousEvidence, rInsuff.Reason);
        Assert.Equal(ambigScore.Reported, rInsuff.Score);
        Assert.Equal(0.1f, rInsuff.LogLikelihoodRatio);
        Assert.Equal(ambigScore.CompetitorScore, rInsuff.CompetitorScore);
        Assert.Equal(ambigScore.OrthogonalOwnerScore, rInsuff.OrthogonalOwnerScore);

        // 12. Unavailable (read failure)
        SpeakerVerificationResult rUnavail = Eval(in pExhausted, in sWait, SpeakerPurposeCompletionMode.SlidingRealtime, out _, SpeakerVerificationReason.AudioExpired);
        Assert.Equal(SpeakerVerificationStatus.Unavailable, rUnavail.Status);
        Assert.Equal(SpeakerVerificationReason.AudioExpired, rUnavail.Reason);

        // 13. SpeakerEvidenceSummary.Empty preserves LatestEvaluatedWindowStartSample == -1 (prevents denied-anchor corruption).
        Assert.Equal(-1, SpeakerEvidenceSummary.Empty.LatestEvaluatedWindowStartSample);
        var emptySnapshot = new SpeakerEvidenceReadSnapshot(policy, SpeakerPurposeCompletionMode.SlidingRealtime, SpeakerVerificationReason.AudioExpired, 0, default, SpeakerEvidenceSummary.Empty);
        SpeakerEvaluationDecision emptyDec = SpeakerDecisionPolicy.Decide(default, SpeakerEvidenceSummary.Empty, policy, SpeakerPurposeCompletionMode.SlidingRealtime, SpeakerVerificationReason.AudioExpired);
        SpeakerVerificationResult emptyRes = SpeakerDecisionPolicy.BuildResult(in query, in emptySnapshot, in emptyDec, out _);
        Assert.Equal(-1, emptyRes.LatestEvaluatedWindowStartSample);
    }

    [Fact]
    public void WakeupPreRollTimeline_ZeroPreRoll_StillAllowsWakeupSpeakerAuthorization()
    {
        var timeline = new Modules.Wakeup.Models.WakeupPreRollTimeline(preRollSamples: 0, sampleRate: 16000, channels: 1, replayLeadInMs: 100);
        var range = new CaptureRange(StreamEpoch: 1, 1, 1, StartSample: 1000, EndSampleExclusive: 9000, TimestampTicks: 1);
        timeline.SetOrigin(in range);
        timeline.Append(new float[8000], captureEndSample: 9000);

        var wakeup = new Core.Services.WakeupService.Models.WakeupEventArgs("你好小智", 95, 50, 300, 100);
        long wakeStart = timeline.ComputeWakeStartCaptureSample(wakeup);
        long candidateStart = timeline.ComputeCandidateStartCaptureSample(wakeStart);

        Assert.True(wakeStart >= timeline.WakeDetectorStartCaptureSample);
        Assert.True(candidateStart >= timeline.WakeDetectorStartCaptureSample);
        Assert.True(candidateStart < 9000);
    }

    private static SpeakerPrototypeBank CreateOwnerBank()
        => new(
            OwnerBase,
            [
                new SpeakerPrototype("p1", OwnerProto1, 0.98f),
                new SpeakerPrototype("p2", OwnerProto2, 0.98f),
            ]);

    private static SpeakerCaptureDescriptor CreateDescriptor()
        => SpeakerCaptureDescriptor.Create(16000, 1, SampleFormat.Float32, highPassFilterEnabled: false, captureProcessorEnabled: false, captureProcessorId: null);

    private static OwnerSpeakerProfileVariant CreateVariant(SpeakerCaptureDescriptor descriptor)
    {
        SpeakerPrototypeBank bank = CreateOwnerBank();
        var banks = new Dictionary<SpeakerPurposeBank, SpeakerPrototypeBank>
        {
            [SpeakerPurposeBank.CleanNearEnd] = bank,
            [SpeakerPurposeBank.DoubleTalkNearEnd] = bank,
        };
        return new OwnerSpeakerProfileVariant("v1", descriptor.FrontendFingerprint, descriptor.TapId, DateTimeOffset.UtcNow, banks, OwnerSpeakerProfileQuality.Empty);
    }

    private static SpeakerScoringPolicy CreateDefaultScoringPolicy()
    {
        var defaults = new SpeakerScoringOptions();
        return new SpeakerScoringPolicy(
            defaults.TtsOrthogonalFloor,
            defaults.TtsEchoDominanceMinScore,
            defaults.TtsEchoDominanceMargin,
            defaults.TtsCompetitorPenaltyWeight,
            defaults.QmfDurationReferenceSeconds,
            defaults.QmfDurationFloor,
            MaxEvaluationWindowSamples: 32000,
            MinCompactedSpeechSamples: 1600,
            defaults.NearEndMaskMinProbability,
            defaults.RenderActiveRms,
            defaults.MaxCompetitorPrototypes);
    }

    private static float[] CreateSpeechSamples(int count, float amplitude)
    {
        var samples = new float[count];
        for (int i = 0; i < count; i++)
            samples[i] = amplitude * MathF.Sin(2f * MathF.PI * 300f * i / 16000f);
        return samples;
    }

    private static SpeakerCaptureFrame CreateFrame(long streamEpoch, long startSample, float[] audio, string fingerprint)
        => new(
            new CaptureRange(streamEpoch, 1, 1, startSample, startSample + audio.Length, TimestampTicks: 1),
            16000,
            1,
            audio,
            HasDiscontinuity: false,
            fingerprint);
}
