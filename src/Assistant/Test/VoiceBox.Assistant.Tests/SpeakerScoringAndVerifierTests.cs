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
        SpeakerAsNormCohort cohort = TestSpeakerCohort.GetOrCreate(4);
        Assert.True(cohort.TryComputeBankStats(bank, topKOverride: 0, scoring.AsNormMinStd, out SpeakerAsNormBankStats? bankStats));
        var competitors = new SpeakerCompetitorBank(maxPrototypes: 4);
        competitors.ObservePrototype(TtsCompetitor);

        float[] ownerWithStrongTts = FakeSpeakerService.Normalize([0.20f, 0f, 0.98f, 0f]);
        Assert.True(cohort.TryComputeStats(ownerWithStrongTts, topKOverride: 0, scoring.AsNormMinStd, out SpeakerAsNormStats echoTestStats));
        SpeakerWindowScore echoScore = SpeakerScoringBackend.Score(
            ownerWithStrongTts,
            in echoTestStats,
            bank,
            bankStats!,
            cohort,
            threshold: 1.60f,
            indeterminateMargin: 0.40f,
            scoring,
            competitors.Snapshot,
            speechDurationSeconds: 0.6f,
            meanNearEndProbability: 0.5f,
            isDoubleTalkContext: true);

        Assert.True(echoScore.IsEchoDominated);
        Assert.False(echoScore.IsMatch(1.60f));
        Assert.True(echoScore.IsRejected(1.60f, 0.40f));
        Assert.True(echoScore.LogLikelihoodRatio <= -2.0f);

        Assert.True(cohort.TryComputeStats(OwnerBase, topKOverride: 0, scoring.AsNormMinStd, out SpeakerAsNormStats ownerTestStats));
        SpeakerWindowScore shortOwner = SpeakerScoringBackend.Score(
            OwnerBase,
            in ownerTestStats,
            bank,
            bankStats!,
            cohort,
            threshold: 1.60f,
            indeterminateMargin: 0.40f,
            scoring,
            competitors: null,
            speechDurationSeconds: 0.15f,
            meanNearEndProbability: float.NaN,
            isDoubleTalkContext: false);
        SpeakerWindowScore longOwner = SpeakerScoringBackend.Score(
            OwnerBase,
            in ownerTestStats,
            bank,
            bankStats!,
            cohort,
            threshold: 1.60f,
            indeterminateMargin: 0.40f,
            scoring,
            competitors: null,
            speechDurationSeconds: 1.50f,
            meanNearEndProbability: float.NaN,
            isDoubleTalkContext: false);

        Assert.True(shortOwner.IsMatch(1.60f));
        Assert.True(longOwner.IsHighConfidence(1.60f, 2.25f));
        Assert.True(longOwner.QualityWeight > shortOwner.QualityWeight);
        Assert.True(longOwner.LogLikelihoodRatio > shortOwner.LogLikelihoodRatio);
        Assert.True(longOwner.RawCosineScore > 0.95f);
    }

    [Fact]
    public async Task SpeakerVerifier_LazyScoring_ReactsToLiveCompetitorWithoutReExtractingEmbedding()
    {
        using var service = new FakeSpeakerService(sampleRate: 16000, embeddingSize: 4, windowSamples: 4000, hopSamples: 2000);
        // Mixed owner + TTS vector fails AS-Norm threshold before competitor learning, while vector-space orthogonal de-echoing rescues OwnerBase.
        service.SetCaptureEmbedding([0.55f, 0f, 0.835f, 0f]);

        SpeakerCaptureDescriptor descriptor = CreateDescriptor();
        var options = new VoiceAssistantSpeakerOptions();
        options.Confirmation.Enable = true;
        options.Confirmation.WindowCount = 1;
        options.Confirmation.RequiredMatches = 1;
        options.Confirmation.MinimumSpeechMs = 150;
        options.Confirmation.Threshold = 1.60f;
        options.Confirmation.HighConfidenceThreshold = 2.40f;
        options.Confirmation.IndeterminateScoreMargin = 0.40f;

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
            Assert.True(afterCompetitor.OrthogonalOwnerScore > 2.20f);
        }
        finally
        {
            await verifier.StopAsync();
        }
    }

    [Fact]
    public async Task SpeakerVerifier_SingleTalk_SlidingDeferred_DoesNotRejectBeforeInputComplete()
    {
        using var service = new FakeSpeakerService(sampleRate: 16000, embeddingSize: 4, windowSamples: 4000, hopSamples: 2000);
        service.SetCaptureEmbedding(Impostor);

        SpeakerCaptureDescriptor descriptor = CreateDescriptor();
        var options = new VoiceAssistantSpeakerOptions();
        options.Confirmation.Enable = true;
        options.Confirmation.WindowCount = 1;
        options.Confirmation.RequiredMatches = 1;
        options.Confirmation.MinimumSpeechMs = 150;
        options.Confirmation.Threshold = 1.60f;
        options.Confirmation.HighConfidenceThreshold = 2.40f;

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
        var policy = new SpeakerPurposePolicy(1.60f, 2.25f, 0.40f, 3, 2, 2400, TimeSpan.FromMilliseconds(500), 16000, AllowStrongUpstreamOneVote: true);
        var query = new SpeakerEvidenceQuery(SpeakerVerificationPurpose.BargeInCommand, 7, 1000, 9000, InputComplete: false, CandidateId: new SpeakerCandidateId(42));
        var rangeA = new SpeakerSampleRange(1000, 5000);
        var rangeB = new SpeakerSampleRange(3000, 7000);
        var rangeC = new SpeakerSampleRange(5000, 9000);
        var hiScore = new SpeakerWindowScore(2.86f, 3.11f, 2.98f, 2.98f, 3.2f, 0.12f, 3.10f, IsEchoDominated: false, RawCosineScore: 0.91f);
        var matchScore = new SpeakerWindowScore(1.80f, 2.10f, 1.95f, 1.95f, 1.4f, 0.18f, 2.15f, IsEchoDominated: false, RawCosineScore: 0.74f);
        var fusedScore = new SpeakerWindowScore(1.82f, 2.05f, 1.92f, 1.92f, 1.9f, 0.21f, 2.08f, IsEchoDominated: false, RawCosineScore: 0.75f);
        var echoScore = new SpeakerWindowScore(-0.32f, -0.15f, -0.24f, -0.30f, -3.5f, 0.92f, -0.50f, IsEchoDominated: true, RawCosineScore: 0.30f);
        var rejectScore = new SpeakerWindowScore(-1.25f, -0.95f, -1.10f, -1.10f, -2.4f, 0.15f, -1.05f, IsEchoDominated: false, RawCosineScore: 0.26f);
        var ambigScore = new SpeakerWindowScore(1.38f, 1.50f, 1.44f, 1.44f, 0.1f, 0.25f, 1.48f, IsEchoDominated: false, RawCosineScore: 0.62f);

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
        using var service = new FakeSpeakerService(sampleRate: 16000, embeddingSize: 4, windowSamples: 4000, hopSamples: 2000);
        service.SetCaptureEmbedding(OwnerBase);

        SpeakerCaptureDescriptor descriptor = CreateDescriptor();
        var options = new VoiceAssistantSpeakerOptions();
        options.Confirmation.Enable = true;
        options.Confirmation.WindowCount = 1;
        options.Confirmation.RequiredMatches = 1;
        options.Confirmation.MinimumSpeechMs = 150;
        options.Confirmation.Threshold = 1.60f;
        options.Confirmation.HighConfidenceThreshold = 2.25f;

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
        var executor = new SpeakerInferenceExecutor(blocker, timeline, cache, quality, policy, competitors, TestSpeakerCohort.GetOrCreate(4), NullLogger.Instance);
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
        var executor = new SpeakerInferenceExecutor(service, timeline, cache, quality, policy, competitors, TestSpeakerCohort.GetOrCreate(4), NullLogger.Instance);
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
        public string? CohortPath => TestSpeakerCohort.GetOrCreatePath(EmbeddingSize);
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
    public async Task SpeakerVerifier_AsNorm_CachesTestStats_ComputesFreshForFused_CountsCandidateOnce_AndFailsClosedOnBadCohort()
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

            using var service = new FakeSpeakerService(sampleRate: 16000, embeddingSize: 4, windowSamples: 4000, hopSamples: 2000)
            {
                ModelId = "wespeaker_cnceleb_resnet34",
                ModelDigest = digest,
                CohortPath = null,
            };
            service.SetCaptureEmbedding(OwnerBase);
            SpeakerCaptureDescriptor descriptor = CreateDescriptor();
            OwnerSpeakerProfileVariant variant = CreateVariant(descriptor);

            var options = new VoiceAssistantSpeakerOptions();
            options.Confirmation.Enable = true;
            options.Confirmation.WindowCount = 2;
            options.Confirmation.RequiredMatches = 2;
            options.Confirmation.MinimumSpeechMs = 150;
            options.Confirmation.RecentOwnerPriorMs = 0;
            options.Confirmation.Threshold = 1.10f;
            options.Confirmation.HighConfidenceThreshold = 2.20f;
            options.Scoring.AsNormCohortPath = cohortPath;
            SpeakerVerificationPolicy policy = SpeakerVerificationPolicy.Create(service, options, 16000, 1, new SpeakerPurposeSet(false, false, true));

            using (var verifier = new SpeakerVerifier(service, policy, variant, descriptor, NullLogger.Instance))
            {
                SpeakerAsNormCohort cohort = verifier.AsNormCohort;
                long scansAfterStartup = cohort.ComputeCount; // Enroll-side precomputation only.
                Assert.True(scansAfterStartup >= 3);

                verifier.Start();
                try
                {
                    verifier.OnSpeakerCapture(CreateFrame(1, 0, CreateSpeechSamples(4000, 0.25f), descriptor.FrontendFingerprint));
                    SpeakerCandidateId candId = verifier.NewCandidateId();
                    var singleWinQuery = new SpeakerEvidenceQuery(SpeakerVerificationPurpose.SingleTalk, 1, 0, 4000, InputComplete: true, CandidateId: candId);
                    SpeakerVerificationResult res1 = await verifier.WaitForDecisionAsync(singleWinQuery, TimeSpan.FromSeconds(2));
                    Assert.Equal(SpeakerVerificationStatus.Match, res1.Status);
                    Assert.True(res1.Score > 2.0f);

                    // Worker computed cohort stats ONCE for [0,4000); re-evaluating the cached window MUST NOT trigger any new cohort scans.
                    long scansAfterFirst = cohort.ComputeCount;
                    Assert.Equal(scansAfterStartup + 1, scansAfterFirst);
                    _ = verifier.Evaluate(singleWinQuery);
                    _ = verifier.Evaluate(singleWinQuery);
                    Assert.Equal(scansAfterFirst, cohort.ComputeCount);

                    // Final diagnostics MUST count the candidate strictly ONCE despite repeated Evaluate() calls.
                    Assert.Equal(1, verifier.Diagnostics.Snapshot().FinalCandidates);

                    // A borderline (non-HC) vector triggers Window 2 inference AND multi-window fusion, computing fresh cohort stats for the fused vector.
                    float[] borderline = FakeSpeakerService.Normalize([0.82f, 0.57f, 0f, 0f]);
                    SpeakerPrototypeBank cleanBank = variant.Banks[SpeakerPurposeBank.CleanNearEnd];
                    Assert.True(cohort.TryComputeBankStats(cleanBank, 0, 1e-3f, out SpeakerAsNormBankStats? cleanStats));
                    Assert.True(cohort.TryComputeStats(borderline, 0, 1e-3f, out SpeakerAsNormStats bStats));
                    float borderlineZ = SpeakerAsNormScorer.Score(borderline, cleanBank, cleanStats!, in bStats, false, 1e-3f).ConsensusZ;
                    var twoWinOptions = options.Clone();
                    twoWinOptions.Confirmation.Threshold = borderlineZ - 0.15f;
                    twoWinOptions.Confirmation.HighConfidenceThreshold = borderlineZ + 0.60f;
                    SpeakerVerificationPolicy twoWinPolicy = SpeakerVerificationPolicy.Create(service, twoWinOptions, 16000, 1, new SpeakerPurposeSet(false, false, true));

                    using var twoWinVerifier = new SpeakerVerifier(service, twoWinPolicy, variant, descriptor, NullLogger.Instance);
                    SpeakerAsNormCohort twoWinCohort = twoWinVerifier.AsNormCohort;
                    long twoWinStartupScans = twoWinCohort.ComputeCount;
                    twoWinVerifier.Start();
                    try
                    {
                        service.SetCaptureEmbedding(borderline);
                        twoWinVerifier.OnSpeakerCapture(CreateFrame(1, 6000, CreateSpeechSamples(6000, 0.25f), descriptor.FrontendFingerprint));
                        var twoWinQuery = new SpeakerEvidenceQuery(SpeakerVerificationPurpose.SingleTalk, 1, 6000, 12000, InputComplete: true, CandidateId: twoWinVerifier.NewCandidateId());
                        SpeakerVerificationResult fusedRes = await twoWinVerifier.WaitForDecisionAsync(twoWinQuery, TimeSpan.FromSeconds(2));
                        Assert.Equal(SpeakerVerificationStatus.Match, fusedRes.Status);
                        Assert.True(fusedRes.ObservedWindows >= 2);
                        // Two raw windows (+2) + fused embedding fresh scan (+1) >= startup + 3.
                        Assert.True(twoWinCohort.ComputeCount >= twoWinStartupScans + 3);
                        Assert.Equal(1, twoWinVerifier.Diagnostics.Snapshot().FinalCandidates);
                    }
                    finally { await twoWinVerifier.StopAsync(); }
                }
                finally { await verifier.StopAsync(); }
            }

            // 1. Model digest mismatch MUST fail closed instead of falling back to raw cosine.
            service.ModelDigest = "0000000000000000000000000000000000000000000000000000000000000000";
            Assert.Throws<InvalidOperationException>(() => new SpeakerVerifier(service, policy, variant, descriptor, NullLogger.Instance));

            // 2. Missing cohort path MUST fail closed.
            var missingOptions = options.Clone();
            missingOptions.Scoring.AsNormCohortPath = Path.Combine(tempDir, "does-not-exist.bin");
            SpeakerVerificationPolicy missingPolicy = SpeakerVerificationPolicy.Create(service, missingOptions, 16000, 1, new SpeakerPurposeSet(false, false, true));
            service.ModelDigest = digest;
            Assert.Throws<InvalidOperationException>(() => new SpeakerVerifier(service, missingPolicy, variant, descriptor, NullLogger.Instance));

            // 3. No bundled CohortPath and no configured AsNormCohortPath MUST fail closed.
            var noCohortOptions = options.Clone();
            noCohortOptions.Scoring.AsNormCohortPath = null;
            SpeakerVerificationPolicy noCohortPolicy = SpeakerVerificationPolicy.Create(service, noCohortOptions, 16000, 1, new SpeakerPurposeSet(false, false, true));
            Assert.Throws<InvalidOperationException>(() => new SpeakerVerifier(service, noCohortPolicy, variant, descriptor, NullLogger.Instance));

            // 4. Unusable bank statistics (std below minStd) MUST fail closed.
            var highMinStdOptions = options.Clone();
            highMinStdOptions.Scoring.AsNormMinStd = 0.99f;
            SpeakerVerificationPolicy highMinStdPolicy = SpeakerVerificationPolicy.Create(service, highMinStdOptions, 16000, 1, new SpeakerPurposeSet(false, false, true));
            Assert.Throws<InvalidOperationException>(() => new SpeakerVerifier(service, highMinStdPolicy, variant, descriptor, NullLogger.Instance));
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

    [Fact]
    public async Task SpeakerVerifier_DegenerateTestCohortStd_FailsWindowClosedWithoutCosineFallback()
    {
        const string digest = "1111111111111111111111111111111111111111111111111111111111111111";
        string tempDir = Path.Combine(Path.GetTempPath(), $"vbx-asnorm-deg-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        string cohortPath = Path.Combine(tempDir, "cohort.bin");
        try
        {
            // Cohort vectors have healthy spread along axis 0 (owner), but identical 0 projection along axis 3 (test vector):
            // bank stats along OwnerBase succeed, while Impostor=[0,0,0,1] yields std=0 < minStd and must fail as InvalidEmbedding.
            var vectors = new List<float[]>(8)
            {
                FakeSpeakerService.Normalize([0.90f, 0.4359f, 0f, 0f]),
                FakeSpeakerService.Normalize([0.70f, 0.7141f, 0f, 0f]),
                FakeSpeakerService.Normalize([0.50f, 0.8660f, 0f, 0f]),
                FakeSpeakerService.Normalize([0.30f, 0.9539f, 0f, 0f]),
                FakeSpeakerService.Normalize([0.10f, 0.9950f, 0f, 0f]),
                FakeSpeakerService.Normalize([-0.20f, 0.9798f, 0f, 0f]),
                FakeSpeakerService.Normalize([-0.50f, 0.8660f, 0f, 0f]),
                FakeSpeakerService.Normalize([-0.80f, 0.6000f, 0f, 0f]),
            };
            SpeakerAsNormCohort.SaveBinary(cohortPath, SpeakerAsNormCohort.CreateFromVectors("deg-cohort", digest, defaultTopK: 4, vectors), useFloat16: false);

            using var service = new FakeSpeakerService(sampleRate: 16000, embeddingSize: 4, windowSamples: 4000, hopSamples: 2000)
            {
                ModelDigest = digest,
                CohortPath = null,
            };
            service.SetCaptureEmbedding(Impostor);

            SpeakerCaptureDescriptor descriptor = CreateDescriptor();
            OwnerSpeakerProfileVariant variant = CreateVariant(descriptor);
            var options = new VoiceAssistantSpeakerOptions();
            options.Confirmation.Enable = true;
            options.Confirmation.WindowCount = 1;
            options.Confirmation.RequiredMatches = 1;
            options.Confirmation.MinimumSpeechMs = 150;
            options.Scoring.AsNormCohortPath = cohortPath;
            options.Scoring.AsNormMinStd = 1e-3f;
            SpeakerVerificationPolicy policy = SpeakerVerificationPolicy.Create(service, options, 16000, 1, new SpeakerPurposeSet(false, false, true));

            using var verifier = new SpeakerVerifier(service, policy, variant, descriptor, NullLogger.Instance);
            verifier.Start();
            try
            {
                verifier.OnSpeakerCapture(CreateFrame(1, 0, CreateSpeechSamples(4000, 0.25f), descriptor.FrontendFingerprint));
                SpeakerVerificationResult res = await verifier.WaitForDecisionAsync(
                    new SpeakerEvidenceQuery(SpeakerVerificationPurpose.SingleTalk, 1, 0, 4000, InputComplete: true, CandidateId: verifier.NewCandidateId()),
                    TimeSpan.FromSeconds(2));
                Assert.Equal(SpeakerVerificationStatus.Unavailable, res.Status);
                Assert.Equal(SpeakerVerificationReason.InvalidEmbedding, res.Reason);
            }
            finally { await verifier.StopAsync(); }
        }
        finally
        {
            if (Directory.Exists(tempDir))
                Directory.Delete(tempDir, recursive: true);
        }
    }

    [Fact]
    public void SpeakerWindowScore_DefaultAndInvalidBackendScore_FailClosedAndNeverMatchOrReject()
    {
        SpeakerWindowScore zeroDefault = default;
        Assert.False(zeroDefault.IsFinite);
        Assert.False(zeroDefault.IsMatch(-2.0f));
        Assert.False(zeroDefault.IsHighConfidence(-2.0f, -1.0f));
        Assert.False(zeroDefault.IsRejected(1.60f, 0.40f));

        SpeakerPrototypeBank bank = CreateOwnerBank();
        SpeakerScoringPolicy scoring = CreateDefaultScoringPolicy();
        SpeakerAsNormCohort cohort = TestSpeakerCohort.GetOrCreate(4);
        Assert.True(cohort.TryComputeBankStats(bank, 0, scoring.AsNormMinStd, out SpeakerAsNormBankStats? bankStats));

        // Mismatched cohort version or invalid testStats must return an invalid score (IsFinite == false), even for negative thresholds.
        var badStats = new SpeakerAsNormStats(0.1f, 0.2f, "other-cohort-version");
        SpeakerWindowScore invalidScore = SpeakerScoringBackend.Score(
            OwnerBase,
            in badStats,
            bank,
            bankStats!,
            cohort,
            threshold: -2.0f,
            indeterminateMargin: 0.40f,
            scoring,
            competitors: null,
            speechDurationSeconds: 0.5f,
            meanNearEndProbability: float.NaN,
            isDoubleTalkContext: false);

        Assert.False(invalidScore.IsFinite);
        Assert.False(invalidScore.IsMatch(-2.0f));
        Assert.False(invalidScore.IsRejected(1.60f, 0.40f));
    }

    [Fact]
    public void SpeakerScoringBackend_HighTtsDampingZero_StillAppliesUnrescuedPenalty()
    {
        SpeakerPrototypeBank bank = CreateOwnerBank();
        SpeakerScoringPolicy scoring = CreateDefaultScoringPolicy();
        SpeakerAsNormCohort cohort = TestSpeakerCohort.GetOrCreate(4);
        Assert.True(cohort.TryComputeBankStats(bank, 0, scoring.AsNormMinStd, out SpeakerAsNormBankStats? bankStats));

        // Competitor correlated with owner so rCentroidTts = 0.60, test vector has bestTts = 0.94 (>= 0.92 damping zero)
        // and rawOwner ~= 0.84 (bestTts - rawOwner = 0.10 < 0.12 echo-dominance margin), so rescueWeight == 0 and unrescued penalty MUST apply.
        float[] corrCompetitor = FakeSpeakerService.Normalize([0.60f, 0f, 0.80f, 0f]);
        var competitors = new SpeakerCompetitorBank(maxPrototypes: 4);
        competitors.ObservePrototype(corrCompetitor);
        float[] testVec = FakeSpeakerService.Normalize([0.84f, 0f, 0.5426f, 0f]);
        Assert.True(SpeakerEmbeddingMath.CosineSimilarity(testVec, corrCompetitor) >= 0.92f);
        Assert.True(cohort.TryComputeStats(testVec, 0, scoring.AsNormMinStd, out SpeakerAsNormStats testStats));

        SpeakerWindowScore withoutCompetitor = SpeakerScoringBackend.Score(
            testVec,
            in testStats,
            bank,
            bankStats!,
            cohort,
            threshold: 1.00f,
            indeterminateMargin: 0.40f,
            scoring,
            competitors: null,
            speechDurationSeconds: 0.5f,
            meanNearEndProbability: 0.8f,
            isDoubleTalkContext: true);
        SpeakerWindowScore withCompetitor = SpeakerScoringBackend.Score(
            testVec,
            in testStats,
            bank,
            bankStats!,
            cohort,
            threshold: 1.00f,
            indeterminateMargin: 0.40f,
            scoring,
            competitors.Snapshot,
            speechDurationSeconds: 0.5f,
            meanNearEndProbability: 0.8f,
            isDoubleTalkContext: true);

        Assert.False(withCompetitor.IsEchoDominated);
        Assert.True(withCompetitor.Reported < withoutCompetitor.Reported);
    }

    [Fact]
    public async Task SpeakerVerifier_DoubleTalkPollingAndDualBank_CachesOrthogonalDeEchoCohortScan()
    {
        using var service = new FakeSpeakerService(sampleRate: 16000, embeddingSize: 4, windowSamples: 4000, hopSamples: 2000);
        service.SetCaptureEmbedding([0.55f, 0f, 0.835f, 0f]);
        SpeakerCaptureDescriptor descriptor = CreateDescriptor();
        var banks = new Dictionary<SpeakerPurposeBank, SpeakerPrototypeBank>
        {
            [SpeakerPurposeBank.CleanNearEnd] = CreateOwnerBank(),
            [SpeakerPurposeBank.DoubleTalkNearEnd] = CreateOwnerBank(),
        };
        var variant = new OwnerSpeakerProfileVariant(
            "v1",
            descriptor.FrontendFingerprint,
            descriptor.TapId,
            DateTimeOffset.UtcNow,
            banks,
            OwnerSpeakerProfileQuality.Empty);

        var options = new VoiceAssistantSpeakerOptions();
        options.Confirmation.Enable = true;
        options.Confirmation.WindowCount = 1;
        options.Confirmation.RequiredMatches = 1;
        options.Confirmation.MinimumSpeechMs = 150;
        options.Confirmation.Threshold = 1.60f;
        options.Confirmation.HighConfidenceThreshold = 2.40f;
        SpeakerVerificationPolicy policy = SpeakerVerificationPolicy.Create(service, options, 16000, 1, new SpeakerPurposeSet(false, true, false));

        using var verifier = new SpeakerVerifier(service, policy, variant, descriptor, NullLogger.Instance);
        SpeakerAsNormCohort cohort = verifier.AsNormCohort;
        long baselineScans = cohort.ComputeCount;
        verifier.Start();
        try
        {
            Assert.True(verifier.Competitors.ObservePrototype(TtsCompetitor));
            verifier.OnSpeakerCapture(CreateFrame(1, 0, CreateSpeechSamples(4000, 0.25f), descriptor.FrontendFingerprint));
            var query = new SpeakerEvidenceQuery(SpeakerVerificationPurpose.BargeInCommand, 1, 0, 4000, InputComplete: true, CandidateId: verifier.NewCandidateId());
            SpeakerVerificationResult first = await verifier.WaitForDecisionAsync(query, TimeSpan.FromSeconds(2));
            Assert.Equal(SpeakerVerificationStatus.Match, first.Status);

            long scansAfterFirst = cohort.ComputeCount;
            // Exactly 1 raw test window scan + 1 shared orthogonal de-echo scan across BOTH CleanNearEnd and DoubleTalkNearEnd banks.
            Assert.Equal(baselineScans + 2, scansAfterFirst);
            for (int i = 0; i < 10; i++)
                _ = verifier.Evaluate(in query);
            Assert.Equal(scansAfterFirst, cohort.ComputeCount);
        }
        finally { await verifier.StopAsync(); }
    }

    [Fact]
    public async Task SpeakerVerifier_ShortUtterancePriorRelaxation_DisabledInDoubleTalkAndActiveCompetitors()
    {
        using var service = new FakeSpeakerService(sampleRate: 16000, embeddingSize: 4, windowSamples: 4000, hopSamples: 2000);
        SpeakerCaptureDescriptor descriptor = CreateDescriptor();
        OwnerSpeakerProfileVariant variant = CreateVariant(descriptor);
        SpeakerAsNormCohort cohort = TestSpeakerCohort.GetOrCreate(4);
        SpeakerPrototypeBank cleanBank = variant.Banks[SpeakerPurposeBank.CleanNearEnd];
        float[] borderline = FakeSpeakerService.Normalize([0.74f, 0.6726f, 0f, 0f]);
        Assert.True(cohort.TryComputeBankStats(cleanBank, 0, 1e-3f, out SpeakerAsNormBankStats? cleanStats));
        Assert.True(cohort.TryComputeStats(borderline, 0, 1e-3f, out SpeakerAsNormStats borderlineStats));
        float borderlineZ = SpeakerAsNormScorer.Score(borderline, cleanBank, cleanStats!, in borderlineStats, false, 1e-3f).ConsensusZ;

        var options = new VoiceAssistantSpeakerOptions();
        options.Confirmation.Enable = true;
        options.Confirmation.WindowCount = 1;
        options.Confirmation.RequiredMatches = 1;
        options.Confirmation.MinimumSpeechMs = 150;
        options.Confirmation.Threshold = borderlineZ + 0.15f;
        options.Confirmation.HighConfidenceThreshold = borderlineZ + 1.00f;
        options.Confirmation.RecentOwnerPriorMs = 10000;
        options.Scoring.ShortUtterancePriorThresholdRelaxation = 0.40f;
        SpeakerVerificationPolicy policy = SpeakerVerificationPolicy.Create(service, options, 16000, 1, new SpeakerPurposeSet(false, true, true));

        using var verifier = new SpeakerVerifier(service, policy, variant, descriptor, NullLogger.Instance);
        verifier.Start();
        try
        {
            float[] speech = CreateSpeechSamples(4000, 0.25f);
            // Establish clean owner prior.
            service.SetCaptureEmbedding(OwnerBase);
            verifier.OnSpeakerCapture(CreateFrame(1, 0, speech, descriptor.FrontendFingerprint));
            SpeakerVerificationResult initMatch = await verifier.WaitForDecisionAsync(
                new SpeakerEvidenceQuery(SpeakerVerificationPurpose.SingleTalk, 1, 0, 4000, InputComplete: true, CandidateId: verifier.NewCandidateId()),
                TimeSpan.FromSeconds(2));
            Assert.Equal(SpeakerVerificationStatus.Match, initMatch.Status);

            // Double-talk BargeInCommand must NOT apply short-utterance threshold relaxation even when recent owner prior exists.
            service.SetCaptureEmbedding(borderline);
            verifier.OnSpeakerCapture(CreateFrame(1, 4000, speech, descriptor.FrontendFingerprint));
            SpeakerVerificationResult dtRes = await verifier.WaitForDecisionAsync(
                new SpeakerEvidenceQuery(SpeakerVerificationPurpose.BargeInCommand, 1, 4000, 8000, InputComplete: true, CandidateId: verifier.NewCandidateId()),
                TimeSpan.FromSeconds(2));
            Assert.NotEqual(SpeakerVerificationStatus.Match, dtRes.Status);

            // Active TTS competitors also disable short-utterance threshold relaxation on SingleTalk.
            Assert.True(verifier.Competitors.ObservePrototype(TtsCompetitor));
            verifier.OnSpeakerCapture(CreateFrame(1, 8000, speech, descriptor.FrontendFingerprint));
            SpeakerVerificationResult compRes = await verifier.WaitForDecisionAsync(
                new SpeakerEvidenceQuery(SpeakerVerificationPurpose.SingleTalk, 1, 8000, 12000, InputComplete: true, CandidateId: verifier.NewCandidateId()),
                TimeSpan.FromSeconds(2));
            Assert.NotEqual(SpeakerVerificationStatus.Match, compRes.Status);
        }
        finally { await verifier.StopAsync(); }
    }

    [Fact]
    public void SpeakerAsNormCohort_UnnormalizedVectorMatchesUnitVector_AndOverflowHeaderReturnsFalse()
    {
        SpeakerAsNormCohort cohort = TestSpeakerCohort.GetOrCreate(4);
        float[] unit = FakeSpeakerService.Normalize([0.8f, 0.4f, 0.2f, 0.1f]);
        float[] scaled = unit.Select(static v => v * 7.5f).ToArray();

        Assert.True(cohort.TryComputeStats(unit, 0, 1e-3f, out SpeakerAsNormStats unitStats));
        Assert.True(cohort.TryComputeStats(scaled, 0, 1e-3f, out SpeakerAsNormStats scaledStats));
        Assert.Equal(unitStats.Mean, scaledStats.Mean, precision: 5);
        Assert.Equal(unitStats.Std, scaledStats.Std, precision: 5);
        Assert.False(cohort.TryComputeStats([0f, 0f, 0f, 0f], 0, 1e-3f, out _));

        // Corrupt binary header with uint > int.MaxValue must return false instead of throwing OverflowException.
        string tempPath = Path.Combine(Path.GetTempPath(), $"vbx-corrupt-cohort-{Guid.NewGuid():N}.bin");
        try
        {
            var corrupt = new byte[48];
            corrupt[0] = (byte)'V'; corrupt[1] = (byte)'B'; corrupt[2] = (byte)'X'; corrupt[3] = (byte)'C';
            corrupt[4] = 1; corrupt[5] = 0; // version 1
            corrupt[6] = 1; corrupt[7] = 0; // FP16
            corrupt[8] = 0xFF; corrupt[9] = 0xFF; corrupt[10] = 0xFF; corrupt[11] = 0xFF; // count = uint.MaxValue
            File.WriteAllBytes(tempPath, corrupt);

            Assert.False(SpeakerAsNormCohort.TryLoad(tempPath, expectedEmbeddingSize: 4, expectedModelDigest: null, out SpeakerAsNormCohort? loaded, out string? error));
            Assert.Null(loaded);
            Assert.False(string.IsNullOrWhiteSpace(error));
        }
        finally
        {
            try { File.Delete(tempPath); } catch { }
        }
    }

    [Fact]
    public void SpeakerAsNormCohort_PriorMetadataRoundTrip_FloorsOutOfDomainWithoutClampingInDomain()
    {
        var vectors = new List<float[]>
        {
            FakeSpeakerService.Normalize([1f, 0f, 0f, 0f]),
            FakeSpeakerService.Normalize([0.92f, 0.39f, 0f, 0f]),
            FakeSpeakerService.Normalize([0.85f, -0.52f, 0f, 0f]),
            FakeSpeakerService.Normalize([0.40f, 0.91f, 0f, 0f]),
            FakeSpeakerService.Normalize([0.30f, -0.95f, 0f, 0f]),
            FakeSpeakerService.Normalize([0f, 0f, 0.99f, 0.14f]),
            FakeSpeakerService.Normalize([0f, 0f, 0.98f, -0.20f]),
            FakeSpeakerService.Normalize([0f, 0f, -0.99f, 0.14f]),
        };

        const float priorMean = 0.30f;
        const float priorStd = 0.08f;
        SpeakerAsNormCohort created = SpeakerAsNormCohort.CreateFromVectors("prior-test-v1", "abcdef123456", defaultTopK: 3, vectors, priorMean, priorStd);
        string tempPath = Path.Combine(Path.GetTempPath(), $"vbx-prior-cohort-{Guid.NewGuid():N}.bin");
        try
        {
            SpeakerAsNormCohort.SaveBinary(tempPath, created, useFloat16: true);
            bool ok = SpeakerAsNormCohort.TryLoad(
                tempPath,
                expectedEmbeddingSize: 4,
                expectedModelDigest: "abcdef123456",
                out SpeakerAsNormCohort? loaded,
                out string? err);
            Assert.True(ok, err);
            Assert.NotNull(loaded);
            Assert.Equal(priorMean, loaded!.PriorMean, precision: 6);
            Assert.Equal(priorStd, loaded.PriorStd, precision: 6);

            // Out-of-domain vector orthogonal to the first 5 cohort entries has low Top-3 mean & small std -> floored to (priorMean, priorStd).
            float[] outOfDomain = FakeSpeakerService.Normalize([0f, 0f, 0.05f, 0.998f]);
            Assert.True(loaded.TryComputeStats(outOfDomain, topKOverride: 0, minStd: 1e-3f, out SpeakerAsNormStats oodStats));
            Assert.Equal(priorMean, oodStats.Mean, precision: 5);
            Assert.Equal(priorStd, oodStats.Std, precision: 5);

            // In-domain high-similarity vector exceeds both priorMean and priorStd -> empirical stats preserved without clamping.
            float[] inDomain = FakeSpeakerService.Normalize([0.99f, 0.14f, 0f, 0f]);
            SpeakerAsNormCohort unfloored = SpeakerAsNormCohort.CreateFromVectors("prior-test-v1", "abcdef123456", defaultTopK: 3, vectors);
            Assert.True(unfloored.TryComputeStats(inDomain, topKOverride: 0, minStd: 1e-3f, out SpeakerAsNormStats rawInDomain));
            Assert.True(loaded.TryComputeStats(inDomain, topKOverride: 0, minStd: 1e-3f, out SpeakerAsNormStats flooredInDomain));
            Assert.True(rawInDomain.Mean > priorMean);
            Assert.Equal(rawInDomain.Mean, flooredInDomain.Mean, precision: 2);
        }
        finally
        {
            try { File.Delete(tempPath); } catch { }
        }
    }

    [Fact]
    public void SpeakerDecisionPolicy_SubWindowCompacted_BlocksEarlyOneShotAcceptUntilFullWindowOrExhausted()
    {
        var policy = new SpeakerPurposePolicy(2.50f, 3.30f, 0.45f, 3, 2, 3200, TimeSpan.FromMilliseconds(500), 16000, AllowStrongUpstreamOneVote: true);
        var range = new SpeakerSampleRange(0, 3520);
        var strongScore = new SpeakerWindowScore(4.20f, 4.50f, 4.35f, 4.35f, LogLikelihoodRatio: 2.5f);

        // Sub-window (220ms < 495ms) compacted segment while input is still open must NOT fire HighConfidence, RecentOwnerPrior, or early-LLR match.
        var subWindowCompacted = new SpeakerCompactedObservation(
            SpeakerCompactedObservationState.Scored,
            range,
            SpeakerInferenceMode.CompactedNearEnd,
            CompactedSpeechSamples: 3520,
            strongScore,
            IsMatch: true,
            IsHighConfidence: false,
            IsRejected: false,
            SpeakerVerificationReason.None,
            HasEchoMasking: false,
            IsFullWindow: false);
        var summary = SpeakerEvidenceSummary.Empty with
        {
            HasBestScore = true,
            BestWindowScore = strongScore,
            Compacted = subWindowCompacted,
        };
        var openWithPrior = new SpeakerCandidateProgress(
            InputComplete: false,
            RingCaughtUp: true,
            SpeechSamples: 3520,
            SpeechSufficient: true,
            SelectedWindowCount: 0,
            TargetWindowCount: 3,
            RequiredEvidenceEnd: 14320,
            HasFocusInterval: false,
            StrongUpstreamEvidence: false,
            HasRecentOwnerPrior: true,
            ActiveCandidateJob: SpeakerSampleRange.Empty,
            FullCoverageSpeechSamples: 11120);

        SpeakerEvaluationDecision openDecision = SpeakerDecisionPolicy.Decide(
            in openWithPrior,
            in summary,
            policy,
            SpeakerPurposeCompletionMode.SlidingRealtime);
        Assert.Equal(SpeakerVerificationStatus.Pending, openDecision.Status);

        // Once the short utterance finishes (InputComplete = true -> CandidateExhausted), the sub-window compacted match IS accepted.
        var exhaustedWithPrior = openWithPrior with { InputComplete = true };
        SpeakerEvaluationDecision exhaustedDecision = SpeakerDecisionPolicy.Decide(
            in exhaustedWithPrior,
            in summary,
            policy,
            SpeakerPurposeCompletionMode.SlidingRealtime);
        Assert.Equal(SpeakerVerificationStatus.Match, exhaustedDecision.Status);

        // Once a full window has accumulated (IsFullWindow = true), HighConfidenceMatch fires immediately even while open.
        var fullWindowSummary = summary with
        {
            Compacted = subWindowCompacted with
            {
                CompactedSpeechSamples = 8000,
                IsHighConfidence = true,
                IsFullWindow = true,
            },
        };
        SpeakerEvaluationDecision fullDecision = SpeakerDecisionPolicy.Decide(
            in openWithPrior,
            in fullWindowSummary,
            policy,
            SpeakerPurposeCompletionMode.SlidingRealtime);
        Assert.Equal(SpeakerVerificationStatus.Match, fullDecision.Status);
        Assert.Equal(SpeakerVerificationReason.HighConfidenceMatch, fullDecision.Reason);
    }

    [Fact]
    public async Task SpeakerVerifier_SubWindowCompacted_DoesNotOneShotHighConfidenceBeforeFullWindow()
    {
        using var service = new FakeSpeakerService(sampleRate: 16000, embeddingSize: 4, windowSamples: 8000, hopSamples: 3200);
        service.SetCaptureEmbedding(OwnerBase);
        SpeakerCaptureDescriptor descriptor = CreateDescriptor();
        OwnerSpeakerProfileVariant variant = CreateVariant(descriptor);

        var options = new VoiceAssistantSpeakerOptions();
        options.Confirmation.Enable = true;
        options.Confirmation.WindowCount = 3;
        options.Confirmation.RequiredMatches = 2;
        options.Confirmation.MinimumSpeechMs = 200;
        options.Confirmation.Threshold = 1.60f;
        options.Confirmation.HighConfidenceThreshold = 2.40f;
        SpeakerVerificationPolicy policy = SpeakerVerificationPolicy.Create(service, options, 16000, 1, new SpeakerPurposeSet(false, true, false));

        using var verifier = new SpeakerVerifier(service, policy, variant, descriptor, NullLogger.Instance);
        verifier.Start();
        try
        {
            // Feed only 250ms (4000 samples < 8000 WindowSamples) of speech while InputComplete = false.
            verifier.OnSpeakerCapture(CreateFrame(1, 0, CreateSpeechSamples(4000, 0.25f), descriptor.FrontendFingerprint));
            var openQuery = new SpeakerEvidenceQuery(
                SpeakerVerificationPurpose.BargeInCommand,
                1,
                0,
                4000,
                InputComplete: false,
                CandidateId: verifier.NewCandidateId());
            SpeakerVerificationResult scheduled = verifier.Evaluate(in openQuery);
            long checkpointEnd = scheduled.PendingWindowEndSampleExclusive;
            Assert.True(checkpointEnd is > 0 and < 8000);

            DateTime deadline = DateTime.UtcNow.AddSeconds(2);
            while (!verifier.Cache.TryGet(1, 0, checkpointEnd, out _, SpeakerInferenceMode.CompactedNearEnd))
            {
                TimeSpan remaining = deadline - DateTime.UtcNow;
                Assert.True(remaining > TimeSpan.Zero, "Expected sub-window CompactedNearEnd inference to complete.");
                await verifier.EvidenceChanged.WaitAsync(remaining);
            }

            // Even with a high owner Z-score, sub-window compacted must stay Pending while speech is still ongoing.
            SpeakerVerificationResult openResult = verifier.Evaluate(in openQuery);
            Assert.Equal(SpeakerVerificationStatus.Pending, openResult.Status);

            // Once the utterance ends (InputComplete = true), the completed short utterance matches cleanly.
            var closedQuery = openQuery with { InputComplete = true };
            SpeakerVerificationResult closedResult = await verifier.WaitForDecisionAsync(closedQuery, TimeSpan.FromSeconds(2));
            Assert.Equal(SpeakerVerificationStatus.Match, closedResult.Status);
        }
        finally { await verifier.StopAsync(); }
    }
}
