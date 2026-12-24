using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.Speaker.Buffering;
using VoiceBox.Assistant.Modules.Speaker.Controllers;
using VoiceBox.Assistant.Modules.Speaker.Evidence;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;
using VoiceBox.Assistant.Modules.Speaker.State;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.SpeakerService;
using VoiceBox.Core.Services.SpeakerService.Models;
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

    [Fact]
    public async Task SpeakerVerifier_SameEpochBackwardTimelineJump_InvalidatesCachedOwnerEmbeddingAndPrior()
    {
        using var service = new FakeSpeakerService(sampleRate: 16000, embeddingSize: 4, windowSamples: 4000, hopSamples: 2000, threshold: 0.65f);
        service.SetCaptureEmbedding(OwnerBase);

        SpeakerCaptureDescriptor descriptor = CreateDescriptor();
        var options = new VoiceAssistantSpeakerOptions();
        options.Confirmation.Enable = true;
        options.Confirmation.WindowCount = 1;
        options.Confirmation.RequiredMatches = 1;
        options.Confirmation.MinimumSpeechMs = 150;
        options.Confirmation.Threshold = 0.65f;
        options.Confirmation.HighConfidenceThreshold = 0.80f;

        var purposes = new SpeakerPurposeSet(Wakeup: false, BargeInCommand: true, SingleTalk: false);
        SpeakerVerificationPolicy policy = SpeakerVerificationPolicy.Create(service, options, 16000, 1, purposes);
        OwnerSpeakerProfileVariant variant = CreateVariant(descriptor);

        using var verifier = new SpeakerVerifier(service, policy, variant, descriptor, NullLogger.Instance);
        verifier.Start();
        try
        {
            float[] speech = CreateSpeechSamples(4000, amplitude: 0.25f);
            verifier.OnSpeakerCapture(CreateFrame(streamEpoch: 1, startSample: 0, speech, descriptor.FrontendFingerprint));

            var ownerQuery = new SpeakerEvidenceQuery(
                SpeakerVerificationPurpose.BargeInCommand,
                StreamEpoch: 1,
                CandidateStartSample: 0,
                CandidateEndSampleExclusive: 4000,
                InputComplete: true,
                CandidateId: verifier.NewCandidateId());
            SpeakerVerificationResult firstResult = await verifier.WaitForDecisionAsync(ownerQuery, TimeSpan.FromSeconds(2));
            Assert.Equal(SpeakerVerificationStatus.Match, firstResult.Status);
            Assert.True(verifier.Cache.TryGet(1, 0, 4000, out _));

            long preResetGeneration = verifier.Cache.ClearGeneration;

            // Same stream epoch jumps backward to sample 0 with impostor audio; cached owner embedding must be cleared.
            service.SetCaptureEmbedding(Impostor);
            verifier.OnSpeakerCapture(CreateFrame(streamEpoch: 1, startSample: 0, speech, descriptor.FrontendFingerprint));
            Assert.True(verifier.Cache.ClearGeneration > preResetGeneration);

            // Stale pre-reset worker store must not poison the reset cache or clear a new in-flight reservation.
            Assert.True(verifier.Cache.TryReserve(1, 4000, 8000));
            var staleEvidence = new SpeakerWindowEvidence(
                1,
                4000,
                8000,
                SpeakerWindowEvidenceKind.Scored,
                SpeakerVerificationReason.None,
                default,
                embedding: OwnerBase);
            Assert.False(verifier.Cache.TryStore(staleEvidence, preResetGeneration));
            Assert.True(verifier.Cache.IsInFlight(1, 4000, 8000));
            verifier.Cache.Release(1, 4000, 8000, preResetGeneration);
            Assert.True(verifier.Cache.IsInFlight(1, 4000, 8000));
            verifier.Cache.Release(1, 4000, 8000);

            var impostorQuery = new SpeakerEvidenceQuery(
                SpeakerVerificationPurpose.BargeInCommand,
                StreamEpoch: 1,
                CandidateStartSample: 0,
                CandidateEndSampleExclusive: 4000,
                InputComplete: true,
                CandidateId: verifier.NewCandidateId());
            SpeakerVerificationResult afterReset = await verifier.WaitForDecisionAsync(impostorQuery, TimeSpan.FromSeconds(2));
            Assert.Equal(SpeakerVerificationStatus.Mismatch, afterReset.Status);
            Assert.False(afterReset.UsedRecentOwnerPrior);
        }
        finally
        {
            await verifier.StopAsync();
        }
    }

    [Fact]
    public async Task SpeakerInferenceScheduler_Cancel_AtomicallyReleasesInFlightReservationBeforeUnlock()
    {
        using var blocker = new BlockingSpeakerService();
        var options = new VoiceAssistantSpeakerOptions();
        options.Confirmation.Enable = true;
        var purposes = new SpeakerPurposeSet(Wakeup: false, BargeInCommand: true, SingleTalk: false);
        SpeakerVerificationPolicy policy = SpeakerVerificationPolicy.Create(blocker, options, 16000, 1, purposes);

        var timeline = new SpeakerAudioTimelineBuffer(capacitySamples: 16000, sampleRate: 16000);
        float[] speech = CreateSpeechSamples(8000, amplitude: 0.25f);
        Assert.True(timeline.Append(CreateFrame(streamEpoch: 1, startSample: 0, speech, "fp")));

        var cache = new SpeakerEvidenceCache();
        var quality = new SpeakerWindowQualityEvaluator(policy.MinFrameRms, policy.SampleRate);
        var competitors = new SpeakerCompetitorBank(maxPrototypes: 2);
        var executor = new SpeakerInferenceExecutor(blocker, timeline, cache, quality, policy, competitors, NullLogger.Instance);
        using var scheduler = new SpeakerInferenceScheduler(executor, cache, scratchLength: 16000, capacity: 8);
        scheduler.Start();
        try
        {
            for (int iter = 0; iter < 50; iter++)
            {
                long blockerStart = 0;
                long targetStart = 2000;
                cache.Clear();

                blocker.ArmBlockOnNextExtract();
                var blockerJob = new SpeakerInferenceJob(
                    1,
                    blockerStart,
                    blockerStart + 4000,
                    SpeakerInferencePriority.BargeInCommandCandidate,
                    new SpeakerCandidateId(iter * 3 + 1),
                    false);
                Assert.Equal(SpeakerScheduleResult.Queued, scheduler.TrySchedule(in blockerJob).Result);
                Assert.True(blocker.WaitForExtractEntered(TimeSpan.FromSeconds(2)));

                var candidateA = new SpeakerCandidateId(iter * 3 + 2);
                var candidateB = new SpeakerCandidateId(iter * 3 + 3);
                var jobA = new SpeakerInferenceJob(1, targetStart, targetStart + 4000, SpeakerInferencePriority.WakeupCandidate, candidateA, false);
                var jobB = new SpeakerInferenceJob(1, targetStart, targetStart + 4000, SpeakerInferencePriority.WakeupCandidate, candidateB, false);
                Assert.Equal(SpeakerScheduleResult.Queued, scheduler.TrySchedule(in jobA).Result);

                using var startGate = new ManualResetEventSlim(false);
                SpeakerScheduleReceipt receiptB = default;
                Task cancelTask = Task.Run(() =>
                {
                    startGate.Wait();
                    scheduler.Cancel(candidateA);
                });
                Task scheduleTask = Task.Run(() =>
                {
                    startGate.Wait();
                    receiptB = scheduler.TrySchedule(in jobB);
                });

                startGate.Set();
                await Task.WhenAll(cancelTask, scheduleTask);
                blocker.ReleaseExtract();

                Assert.True(
                    receiptB.Result is SpeakerScheduleResult.Queued or SpeakerScheduleResult.AlreadyKnown,
                    $"Unexpected schedule result on iteration {iter}: {receiptB.Result}");

                // Every receipt that claims the target window is queued or already in-flight must actually execute and publish to cache.
                DateTime deadline = DateTime.UtcNow.AddSeconds(2);
                while (true)
                {
                    Task update = cache.UpdateSignal;
                    if (cache.TryGet(1, targetStart, targetStart + 4000, out _))
                        break;

                    TimeSpan remaining = deadline - DateTime.UtcNow;
                    Assert.True(
                        remaining > TimeSpan.Zero,
                        $"Target window was lost after concurrent Cancel/TrySchedule on iteration {iter} (receipt={receiptB.Result}).");
                    await update.WaitAsync(remaining);
                }
            }
        }
        finally
        {
            blocker.ReleaseExtract();
            await scheduler.StopAsync();
        }
    }

    [Fact]
    public void SpeakerEmbeddingMath_TryNormalizeInPlace_HandlesSubnormalAndLargeFiniteVectors()
    {
        float[] tiny = [1e-40f, 0f, 0f, 0f];
        Assert.True(SpeakerEmbeddingMath.TryNormalizeInPlace(tiny));
        Assert.All(tiny, static v => Assert.True(float.IsFinite(v)));
        Assert.Equal(1f, SpeakerEmbeddingMath.CosineSimilarity(tiny, [1f, 0f, 0f, 0f]), tolerance: 1e-6f);
        Assert.Equal(1f, tiny[0], tolerance: 1e-6f);
        Assert.Equal(0f, tiny[1]);

        float[] huge = [3e38f, 3e38f, 0f, 0f];
        Assert.True(SpeakerEmbeddingMath.TryNormalizeInPlace(huge));
        Assert.All(huge, static v => Assert.True(float.IsFinite(v)));
        float expected = 1f / MathF.Sqrt(2f);
        Assert.Equal(expected, huge[0], tolerance: 1e-5f);
        Assert.Equal(expected, huge[1], tolerance: 1e-5f);
    }

    [Fact]
    public async Task SpeakerCompetitorTracker_ObserveRender_IgnoresNonFiniteRenderRms()
    {
        using var service = new FakeSpeakerService(sampleRate: 16000, embeddingSize: 4, windowSamples: 4000, hopSamples: 2000);
        var options = new VoiceAssistantSpeakerOptions();
        options.Confirmation.Enable = true;
        SpeakerVerificationPolicy policy = SpeakerVerificationPolicy.Create(service, options, 16000, 1, new SpeakerPurposeSet(false, true, false));
        var timeline = new SpeakerAudioTimelineBuffer(capacitySamples: 16000, sampleRate: 16000);
        var cache = new SpeakerEvidenceCache();
        var quality = new SpeakerWindowQualityEvaluator(policy.MinFrameRms, policy.SampleRate);
        var competitors = new SpeakerCompetitorBank(maxPrototypes: 2);
        var executor = new SpeakerInferenceExecutor(service, timeline, cache, quality, policy, competitors, NullLogger.Instance);
        using var scheduler = new SpeakerInferenceScheduler(executor, cache, scratchLength: 16000, capacity: 4);
        scheduler.Start();
        try
        {
            var tracker = new SpeakerCompetitorTracker(sampleRate: 16000, captureWindowSamples: 8000, renderActiveRms: 0.02f, maxPrototypes: 2);
            float[] renderChunk = CreateSpeechSamples(8000, amplitude: 0.25f);

            tracker.ObserveRender(streamEpoch: 1, renderChunk, renderRms: float.NaN, playbackActive: true, scheduler);
            tracker.ObserveRender(streamEpoch: 1, renderChunk, renderRms: float.NaN, playbackActive: true, scheduler);
            Assert.Equal(0, scheduler.QueueDepth);
            Assert.Equal(0, service.ExtractCallCount);

            tracker.ObserveRender(streamEpoch: 1, renderChunk, renderRms: 0.15f, playbackActive: true, scheduler);
            DateTime deadline = DateTime.UtcNow.AddSeconds(2);
            while (true)
            {
                Task update = cache.UpdateSignal;
                if (service.ExtractCallCount > 0)
                    break;

                TimeSpan remaining = deadline - DateTime.UtcNow;
                Assert.True(remaining > TimeSpan.Zero, "Expected competitor embedding extraction for valid finite renderRms.");
                await update.WaitAsync(remaining);
            }
        }
        finally
        {
            await scheduler.StopAsync();
        }
    }

    private sealed class BlockingSpeakerService : ISpeakerService
    {
        private readonly ManualResetEventSlim _entered = new(false);
        private readonly ManualResetEventSlim _release = new(true);
        private int _blockNext;

        public int EmbeddingSize => 4;
        public int SampleRate => 16000;
        public float Threshold => 0.65f;
        public int StreamingWindowSamples => 4000;
        public int StreamingHopSamples => 2000;
        public IReadOnlyCollection<string> EnrolledSpeakers => Array.Empty<string>();
        public event EventHandler<SpeakerEventArgs>? OnResult;

        public void ArmBlockOnNextExtract()
        {
            _entered.Reset();
            _release.Reset();
            Volatile.Write(ref _blockNext, 1);
        }

        public bool WaitForExtractEntered(TimeSpan timeout) => _entered.Wait(timeout);

        public void ReleaseExtract() => _release.Set();

        public float[] ExtractEmbedding(ReadOnlySpan<float> samples)
        {
            if (Interlocked.Exchange(ref _blockNext, 0) != 0)
            {
                _entered.Set();
                _release.Wait();
            }

            return (float[])OwnerBase.Clone();
        }

        public float CompareEmbeddings(ReadOnlySpan<float> embedding1, ReadOnlySpan<float> embedding2)
            => SpeakerEmbeddingMath.CosineSimilarity(embedding1, embedding2);

        public float Verify(ReadOnlySpan<float> samples1, ReadOnlySpan<float> samples2) => 1f;
        public void Enroll(string speakerName, ReadOnlySpan<float> samples) { }
        public bool Unenroll(string speakerName) => false;
        public void FeedAudio(ReadOnlySpan<float> samples) => _ = OnResult;
        public void Reset() { }

        public void Dispose()
        {
            _release.Set();
            _entered.Dispose();
            _release.Dispose();
        }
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

    [Fact]
    public void SpeakerAsNormScorer_SwapsPrototypeRankAfterNormalization_ExcludesCentroidFromTop2_AndHonorsEchoDominance()
    {
        float[] protoA = FakeSpeakerService.Normalize([1f, 0f, 0f, 0f]);
        float[] protoB = FakeSpeakerService.Normalize([0f, 1f, 0f, 0f]);
        float[] centroid = FakeSpeakerService.Normalize([0.7071f, 0.7071f, 0f, 0f]);
        // Test vector is closer in raw cosine to protoA (0.80) than protoB (0.60), and even closer to centroid (~0.99).
        float[] test = FakeSpeakerService.Normalize([0.80f, 0.60f, 0f, 0f]);

        var bank = new SpeakerPrototypeBank(
            centroid,
            [
                new SpeakerPrototype("pA", protoA, 0.95f),
                new SpeakerPrototype("pB", protoB, 0.95f),
            ]);

        // protoA has high cohort mean (0.75, std 0.10 -> z_enroll = +0.5),
        // protoB has low cohort mean (0.10, std 0.10 -> z_enroll = +5.0),
        // centroid has very low cohort mean (0.00, std 0.10 -> z_enroll = +9.9).
        var bankStats = new SpeakerAsNormBankStats(
            centroidStats: new SpeakerAsNormStats(0.00f, 0.10f, "test-v1"),
            prototypeStats:
            [
                new SpeakerAsNormStats(0.75f, 0.10f, "test-v1"),
                new SpeakerAsNormStats(0.10f, 0.10f, "test-v1"),
            ],
            cohortVersion: "test-v1");
        var testStats = new SpeakerAsNormStats(0.20f, 0.20f, "test-v1");

        SpeakerAsNormWindowScore score = SpeakerAsNormScorer.Score(test, bank, bankStats, in testStats, isEchoDominated: false, minStd: 1e-3f);
        Assert.True(score.IsValid);
        // Raw cosine preferred protoA (0.80 > 0.60), but after AS-Norm protoB ranks #1 (index 1).
        Assert.Equal(1, score.BestPrototypeIndex);
        Assert.True(score.BestPrototypeZ > score.SecondPrototypeZ);
        // Centroid Z is higher than both prototypes, yet Top2MeanZ MUST average ONLY prototypes (never including centroid).
        Assert.True(score.CentroidZ > score.BestPrototypeZ);
        Assert.Equal(0.5f * (score.BestPrototypeZ + score.SecondPrototypeZ), score.Top2MeanZ, precision: 5);
        // Consensus = max(z_top2, min(z_centroid, z_best)) = z_best (since z_centroid > z_best > z_top2).
        Assert.Equal(Math.Max(score.Top2MeanZ, Math.Min(score.CentroidZ, score.BestPrototypeZ)), score.ConsensusZ, precision: 5);
        // Independent Z-score scale is NOT clamped to [-1, 1].
        Assert.True(score.ConsensusZ > 2.5f);
        Assert.True(score.ClearsThreshold(1.55f));

        // Echo dominance MUST block match regardless of how high ConsensusZ is.
        SpeakerAsNormWindowScore echoScore = SpeakerAsNormScorer.Score(test, bank, bankStats, in testStats, isEchoDominated: true, minStd: 1e-3f);
        Assert.True(echoScore.IsValid);
        Assert.True(echoScore.BlockedByEchoDominance);
        Assert.False(echoScore.ClearsThreshold(1.55f));
    }

    [Fact]
    public async Task SpeakerVerifier_AsNormShadow_CachesTestStats_ComputesFreshForFused_CountsCandidateOnce_AndFailsSafeOnBadCohort()
    {
        const string digest = "78817ca21a9707ad886d50745162231027a09c997fbf2ecf741c5d8ff4db1bf8";
        string tempDir = Path.Combine(Path.GetTempPath(), $"vbx-asnorm-test-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        string cohortPath = Path.Combine(tempDir, "cohort.bin");
        try
        {
            var rng = new Random(2026);
            var cohortVectors = new List<float[]>(24);
            for (int i = 0; i < 24; i++)
            {
                cohortVectors.Add(FakeSpeakerService.Normalize([
                    (float)(rng.NextDouble() * 2 - 1),
                    (float)(rng.NextDouble() * 2 - 1),
                    (float)(rng.NextDouble() * 2 - 1),
                    (float)(rng.NextDouble() * 2 - 1),
                ]));
            }
            SpeakerAsNormCohort created = SpeakerAsNormCohort.CreateFromVectors("unit-cohort-24", digest, defaultTopK: 8, cohortVectors);
            SpeakerAsNormCohort.SaveBinary(cohortPath, created, useFloat16: true);

            using var service = new FakeSpeakerService(sampleRate: 16000, embeddingSize: 4, windowSamples: 4000, hopSamples: 2000, threshold: 0.65f)
            {
                ModelId = "wespeaker_cnceleb_resnet34",
                ModelDigest = digest,
            };
            service.SetCaptureEmbedding(OwnerBase);
            SpeakerCaptureDescriptor descriptor = CreateDescriptor();
            OwnerSpeakerProfileVariant variant = CreateVariant(descriptor);

            // 1. Switch-off vs Switch-on produces identical cosine decision.
            var offOptions = new VoiceAssistantSpeakerOptions();
            offOptions.Confirmation.Enable = true;
            offOptions.Confirmation.WindowCount = 2;
            offOptions.Confirmation.RequiredMatches = 2;
            offOptions.Confirmation.MinimumSpeechMs = 150;
            offOptions.Confirmation.RecentOwnerPriorMs = 0;
            offOptions.Scoring.EnableAsNormShadow = false;
            offOptions.Scoring.AsNormCohortPath = cohortPath;
            SpeakerVerificationPolicy offPolicy = SpeakerVerificationPolicy.Create(service, offOptions, 16000, 1, new SpeakerPurposeSet(false, false, true));

            var onOptions = offOptions.Clone();
            onOptions.Scoring.EnableAsNormShadow = true;
            onOptions.Scoring.AsNormShadowEarlyThreshold = 1.2f;
            onOptions.Scoring.AsNormShadowLateThreshold = 1.0f;
            SpeakerVerificationPolicy onPolicy = SpeakerVerificationPolicy.Create(service, onOptions, 16000, 1, new SpeakerPurposeSet(false, false, true));

            SpeakerVerificationResult offResult;
            using (var offVerifier = new SpeakerVerifier(service, offPolicy, variant, descriptor, NullLogger.Instance))
            {
                Assert.False(offVerifier.IsAsNormShadowActive);
                offVerifier.Start();
                try
                {
                    offVerifier.OnSpeakerCapture(CreateFrame(1, 0, CreateSpeechSamples(6000, 0.25f), descriptor.FrontendFingerprint));
                    offResult = await offVerifier.WaitForDecisionAsync(
                        new SpeakerEvidenceQuery(SpeakerVerificationPurpose.SingleTalk, 1, 0, 6000, InputComplete: true, CandidateId: offVerifier.NewCandidateId()),
                        TimeSpan.FromSeconds(2));
                }
                finally { await offVerifier.StopAsync(); }
            }

            using (var onVerifier = new SpeakerVerifier(service, onPolicy, variant, descriptor, NullLogger.Instance))
            {
                Assert.True(onVerifier.IsAsNormShadowActive);
                SpeakerAsNormCohort cohort = onVerifier.AsNormCohort!;
                long scansAfterStartup = cohort.ComputeCount; // Enroll-side precomputation only.
                Assert.True(scansAfterStartup >= 3);

                onVerifier.Start();
                try
                {
                    onVerifier.OnSpeakerCapture(CreateFrame(1, 0, CreateSpeechSamples(4000, 0.25f), descriptor.FrontendFingerprint));
                    SpeakerCandidateId candId = onVerifier.NewCandidateId();
                    var singleWinQuery = new SpeakerEvidenceQuery(SpeakerVerificationPurpose.SingleTalk, 1, 0, 4000, InputComplete: true, CandidateId: candId);
                    SpeakerVerificationResult onResult1 = await onVerifier.WaitForDecisionAsync(singleWinQuery, TimeSpan.FromSeconds(2));
                    Assert.Equal(offResult.Status, onResult1.Status);
                    Assert.Equal(offResult.Score, onResult1.Score);

                    // Worker computed cohort stats ONCE for [0,4000); re-evaluating the cached window MUST NOT trigger any new cohort scans!
                    long scansAfterFirst = cohort.ComputeCount;
                    Assert.Equal(scansAfterStartup + 1, scansAfterFirst);
                    _ = onVerifier.Evaluate(singleWinQuery);
                    _ = onVerifier.Evaluate(singleWinQuery);
                    Assert.Equal(scansAfterFirst, cohort.ComputeCount);

                    // Final shadow diagnostics MUST count the candidate strictly ONCE despite repeated Evaluate() calls.
                    SpeakerVerificationDiagnosticsSnapshot snap = onVerifier.Diagnostics.Snapshot();
                    Assert.Equal(1, snap.AsNormShadowCandidates);
                    Assert.True(onVerifier.Diagnostics.LastShadowSummary.HasScore);

                    // Adding a second window on a borderline (non-HC) candidate triggers Window 2 inference
                    // AND multi-window fusion, which computes its OWN fresh cohort stats on the fused vector.
                    service.SetCaptureEmbedding([0.72f, 0.6939f, 0f, 0f]);
                    onVerifier.OnSpeakerCapture(CreateFrame(1, 6000, CreateSpeechSamples(6000, 0.25f), descriptor.FrontendFingerprint));
                    var twoWinQuery = new SpeakerEvidenceQuery(SpeakerVerificationPurpose.SingleTalk, 1, 6000, 12000, InputComplete: true, CandidateId: onVerifier.NewCandidateId());
                    SpeakerVerificationResult fusedRes = await onVerifier.WaitForDecisionAsync(twoWinQuery, TimeSpan.FromSeconds(2));
                    Assert.Equal(SpeakerVerificationStatus.Match, fusedRes.Status);
                    Assert.True(fusedRes.ObservedWindows >= 2);
                    // Two new raw windows (+2) + fused embedding fresh scan (+1) >= scansAfterFirst + 3.
                    Assert.True(cohort.ComputeCount >= scansAfterFirst + 3);
                    Assert.Equal(2, onVerifier.Diagnostics.Snapshot().AsNormShadowCandidates);
                }
                finally { await onVerifier.StopAsync(); }
            }

            // 2. Model digest mismatch safely disables AS-Norm shadow without breaking cosine verification.
            service.ModelDigest = "0000000000000000000000000000000000000000000000000000000000000000";
            using (var badDigestVerifier = new SpeakerVerifier(service, onPolicy, variant, descriptor, NullLogger.Instance))
                Assert.False(badDigestVerifier.IsAsNormShadowActive);

            // 3. Missing cohort path safely disables AS-Norm shadow.
            var missingOptions = onOptions.Clone();
            missingOptions.Scoring.AsNormCohortPath = Path.Combine(tempDir, "does-not-exist.bin");
            SpeakerVerificationPolicy missingPolicy = SpeakerVerificationPolicy.Create(service, missingOptions, 16000, 1, new SpeakerPurposeSet(false, false, true));
            service.ModelDigest = digest;
            using (var missingVerifier = new SpeakerVerifier(service, missingPolicy, variant, descriptor, NullLogger.Instance))
                Assert.False(missingVerifier.IsAsNormShadowActive);
        }
        finally
        {
            if (Directory.Exists(tempDir))
                Directory.Delete(tempDir, recursive: true);
        }
    }

    [Fact]
    public void SpeakerAsNormEventCalibrator_CrossCorpusSharedFarBudget_BoundsEventFarAcrossCorpora()
    {
        var rng = new Random(909);
        List<SpeakerAsNormEventTrial> MakeCorpus(float impostorShift, int targets, int impostors)
        {
            var trials = new List<SpeakerAsNormEventTrial>(targets + impostors);
            for (int i = 0; i < targets; i++)
            {
                float early = 2.6f + (float)(rng.NextDouble() * 1.4 - 0.5);
                float final = early + 0.6f + (float)(rng.NextDouble() * 0.4);
                trials.Add(new SpeakerAsNormEventTrial(early, final, IsTarget: true));
            }
            for (int i = 0; i < impostors; i++)
            {
                // Independent early/final impostor tails demonstrate why independent-OR inflates FAR while shared budget holds.
                float early = impostorShift + (float)(rng.NextDouble() * 2.2 - 1.1);
                float final = impostorShift + (float)(rng.NextDouble() * 2.2 - 1.1);
                trials.Add(new SpeakerAsNormEventTrial(early, final, IsTarget: false));
            }
            return trials;
        }

        List<SpeakerAsNormEventTrial> devA = MakeCorpus(impostorShift: 0.0f, targets: 200, impostors: 2000);
        List<SpeakerAsNormEventTrial> devB = MakeCorpus(impostorShift: 0.35f, targets: 200, impostors: 2000);
        List<SpeakerAsNormEventTrial> heldOutC = MakeCorpus(impostorShift: 0.25f, targets: 200, impostors: 2000);

        SpeakerAsNormEventCalibration calibrated = SpeakerAsNormEventCalibrator.CalibrateCrossCorpus([devA, devB], targetDevFar: 0.005, earlyFarShare: 0.20);
        Assert.True(calibrated.EarlyThreshold >= calibrated.LateThreshold);

        // Both development corpora must individually satisfy the <= 0.5% event FAR cap under the shared frozen thresholds.
        SpeakerAsNormEventCalibration evalA = SpeakerAsNormEventCalibrator.EvaluateFrozen(devA, calibrated.EarlyThreshold, calibrated.LateThreshold);
        SpeakerAsNormEventCalibration evalB = SpeakerAsNormEventCalibrator.EvaluateFrozen(devB, calibrated.EarlyThreshold, calibrated.LateThreshold);
        SpeakerAsNormEventCalibration evalC = SpeakerAsNormEventCalibrator.EvaluateFrozen(heldOutC, calibrated.EarlyThreshold, calibrated.LateThreshold);

        Assert.True(evalA.EvaluatedFar <= 0.005);
        Assert.True(evalB.EvaluatedFar <= 0.005);
        Assert.True(evalC.EvaluatedFar < 0.01);
        Assert.True(evalC.EvaluatedFrr < 0.05);
        Assert.True(evalC.TargetEarlyAcceptRate > 0.50);
    }
}
