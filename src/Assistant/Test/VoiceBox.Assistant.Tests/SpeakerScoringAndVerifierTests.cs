using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Controllers;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Models;
using VoiceBox.Assistant.Capabilities.Speaker.Buffering;
using VoiceBox.Assistant.Capabilities.Speaker.Controllers;
using VoiceBox.Assistant.Capabilities.Speaker.Diagnostics;
using VoiceBox.Assistant.Capabilities.Speaker.Models;
using VoiceBox.Assistant.Capabilities.Speaker.Policies;
using VoiceBox.Assistant.Capabilities.Speaker.Profiles;
using VoiceBox.Assistant.Capabilities.Speaker.State;
using VoiceBox.Assistant.Capabilities.Speaker.Streaming;
using VoiceBox.Assistant.Capabilities.Wakeup.Models;
using VoiceBox.Assistant.Composition.Configuration;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.CoreDomain.Configuration;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.WakeupService.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class SpeakerScoringAndVerifierTests
{
    private const int SampleRate = 16000;
    private static readonly float[] OwnerBase = FakeSpeakerService.Normalize([1f, 0f, 0f, 0f]);
    private static readonly float[] OwnerProto1 = FakeSpeakerService.Normalize([0.99f, 0.14f, 0f, 0f]);
    private static readonly float[] OwnerProto2 = FakeSpeakerService.Normalize([0.99f, -0.14f, 0f, 0f]);
    private static readonly float[] OwnerDoubleTalk = FakeSpeakerService.Normalize([0.70f, 0.71f, 0f, 0f]);
    private static readonly float[] OwnerWakeup = FakeSpeakerService.Normalize([0.70f, 0f, 0.71f, 0f]);
    private static readonly float[] TtsCompetitor = FakeSpeakerService.Normalize([0f, 0f, 1f, 0f]);
    private static readonly float[] Impostor = FakeSpeakerService.Normalize([0f, 0f, 0f, 1f]);
    private static readonly float[] AliceEmbedding = FakeSpeakerService.Normalize([1f, 0f, 0f, 0f]);
    private static readonly float[] BobEmbedding = FakeSpeakerService.Normalize([0f, 1f, 0f, 0f]);
    private static readonly float[] StrangerEmbedding = FakeSpeakerService.Normalize([0f, 0f, 1f, 0f]);

    [Fact]
    public void SpeakerScoringBackend_EchoDominanceHardRejectsAndDurationWeightsLlr()
    {
        SpeakerPrototypeBank bank = CreateOwnerBank();
        SpeakerDecisionPolicy.ScoringPolicy scoring = SpeakerDecisionPolicy.ScoringPolicy.CreateDefault();
        SpeakerAsNormCohort cohort = TestSpeakerCohort.GetOrCreate(4);
        Assert.True(cohort.TryComputeBankStats(bank, topKOverride: 0, scoring.AsNormMinStd, out SpeakerAsNormCohort.BankStats? bankStats));
        var competitors = new SpeakerCompetitorBank(maxPrototypes: 4);
        competitors.ObservePrototype(TtsCompetitor);

        float[] ownerWithStrongTts = FakeSpeakerService.Normalize([0.20f, 0f, 0.98f, 0f]);
        Assert.True(cohort.TryComputeStats(ownerWithStrongTts, topKOverride: 0, scoring.AsNormMinStd, out SpeakerAsNormCohort.Stats echoTestStats));
        SpeakerWindowScore echoScore = SpeakerScorer.Score(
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

        Assert.True(cohort.TryComputeStats(OwnerBase, topKOverride: 0, scoring.AsNormMinStd, out SpeakerAsNormCohort.Stats ownerTestStats));
        SpeakerWindowScore shortOwner = SpeakerScorer.Score(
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
        SpeakerWindowScore longOwner = SpeakerScorer.Score(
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
    public async Task SpeakerVerifier_LiveCompetitorRescue_ReScoresWithoutNewChunkInference()
    {
        using var service = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
        service.SetCaptureEmbedding([0.55f, 0f, 0.835f, 0f]);

        IdentityCaptureDescriptor descriptor = CreateDescriptor();
        var options = new VoiceAssistantSpeakerOptions { MinSpeechDuration = TimeSpan.FromMilliseconds(400), Thresholds = new(1.60f) };
        var speakerTuning = new SpeakerTuning { HighConfidenceThreshold = 2.40f, IndeterminateScoreMargin = 0.40f };
        SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(
            service,
            options,
            SampleRate,
            1,
            new SpeakerPurposeSet(false, true, false),
            tuning: speakerTuning);
        SpeakerProfileVariant variant = CreateVariant(descriptor);

        using var verifier = new SpeakerVerifier(
            service,
            policy,
            [new EnrolledSpeakerRecord(new AssistantUserProfile("owner", "Owner"), variant)],
            descriptor,
            NullLogger.Instance,
            TimeProvider.System);
        verifier.Start();
        try
        {
            float[] speech = CreateSpeechSamples(8000, amplitude: 0.25f);
            verifier.OnIdentityCapture(CreateFrame(streamEpoch: 1, startSample: 0, speech, descriptor.FrontendFingerprint));

            var query = new SpeakerEvidenceQuery(
                SpeakerVerificationPurpose.BargeInCommand,
                1,
                0,
                8000,
                InputComplete: true,
                CandidateId: verifier.NewCandidateId());
            SpeakerVerificationResult beforeCompetitor = await verifier.WaitForDecisionAsync(query, TimeSpan.FromSeconds(2));
            Assert.NotEqual(SpeakerVerificationStatus.Match, beforeCompetitor.Status);
            int chunksBefore = service.ChunkCallCount;
            Assert.True(chunksBefore >= 1);

            Assert.True(verifier.Competitors.ObservePrototype(TtsCompetitor));
            SpeakerVerificationResult afterCompetitor = verifier.Evaluate(in query);
            Assert.Equal(chunksBefore, service.ChunkCallCount);
            Assert.Equal(SpeakerVerificationStatus.Match, afterCompetitor.Status);
            Assert.True(afterCompetitor.OrthogonalOwnerScore > 2.20f);
        }
        finally
        {
            await verifier.StopAsync();
        }
    }

    [Fact]
    public async Task SpeakerVerifier_SingleTalk_DefersMismatchUntilInputComplete_AndCountsCandidateOnce()
    {
        using var service = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
        service.SetCaptureEmbedding(Impostor);

        IdentityCaptureDescriptor descriptor = CreateDescriptor();
        var options = new VoiceAssistantSpeakerOptions { MinSpeechDuration = TimeSpan.FromMilliseconds(400), Thresholds = new(1.60f) };
        var speakerTuning = new SpeakerTuning { HighConfidenceThreshold = 2.40f };
        SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(
            service,
            options,
            SampleRate,
            1,
            new SpeakerPurposeSet(false, false, true),
            tuning: speakerTuning);
        SpeakerProfileVariant variant = CreateVariant(descriptor);

        using var verifier = new SpeakerVerifier(
            service,
            policy,
            [new EnrolledSpeakerRecord(new AssistantUserProfile("owner", "Owner"), variant)],
            descriptor,
            NullLogger.Instance,
            TimeProvider.System);
        verifier.Start();
        try
        {
            float[] speech = CreateSpeechSamples(9600, amplitude: 0.25f);
            verifier.OnIdentityCapture(CreateFrame(streamEpoch: 1, startSample: 0, speech, descriptor.FrontendFingerprint));
            await WaitUntilIdleAsync(verifier);

            SpeakerCandidateId candidateId = verifier.NewCandidateId();
            var openQuery = new SpeakerEvidenceQuery(SpeakerVerificationPurpose.SingleTalk, 1, 0, 9600, InputComplete: false, CandidateId: candidateId);
            SpeakerVerificationResult openResult = verifier.Evaluate(in openQuery);
            Assert.Equal(SpeakerVerificationStatus.Pending, openResult.Status);

            SpeakerEvidenceQuery completedQuery = openQuery with { InputComplete = true };
            SpeakerVerificationResult finalResult = await verifier.WaitForDecisionAsync(completedQuery, TimeSpan.FromSeconds(2));
            Assert.Equal(SpeakerVerificationStatus.Mismatch, finalResult.Status);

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
    public void WakeupPreRollTimeline_ZeroPreRoll_StillAllowsWakeupSpeakerAuthorization()
    {
        var timeline = new WakeupPreRollTimeline(preRollSamples: 0, sampleRate: SampleRate, channels: 1, speakerLeadInMs: 100);
        var range = new CaptureRange(StreamEpoch: 1, 1, 1, StartSample: 1000, EndSampleExclusive: 9000, TimestampTicks: 1);
        timeline.SetOrigin(in range);
        timeline.AdvancePreRollFloor(captureEndSample: 9000);

        var wakeup = new WakeupEventArgs("你好小智", 95, 50, 300, 100);
        long wakeStart = timeline.ComputeWakeStartCaptureSample(wakeup);
        long candidateStart = timeline.ComputeCandidateStartCaptureSample(wakeStart);

        Assert.True(wakeStart >= timeline.WakeDetectorStartCaptureSample);
        Assert.True(candidateStart >= timeline.WakeDetectorStartCaptureSample);
        Assert.True(candidateStart < 9000);
    }

    [Fact]
    public async Task SpeakerVerifier_SameEpochBackwardTimelineJump_InvalidatesPriorAndOldGeneration()
    {
        using var service = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
        service.SetCaptureEmbedding(OwnerBase);

        IdentityCaptureDescriptor descriptor = CreateDescriptor();
        var options = new VoiceAssistantSpeakerOptions { MinSpeechDuration = TimeSpan.FromMilliseconds(400), Thresholds = new(1.60f) };
        var speakerTuning = new SpeakerTuning { HighConfidenceThreshold = 2.25f };
        SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(
            service,
            options,
            SampleRate,
            1,
            new SpeakerPurposeSet(false, true, false),
            tuning: speakerTuning);
        SpeakerProfileVariant variant = CreateVariant(descriptor);

        using var verifier = new SpeakerVerifier(
            service,
            policy,
            [new EnrolledSpeakerRecord(new AssistantUserProfile("owner", "Owner"), variant)],
            descriptor,
            NullLogger.Instance,
            TimeProvider.System);
        verifier.Start();
        try
        {
            float[] speech = CreateSpeechSamples(8000, amplitude: 0.25f);
            verifier.OnIdentityCapture(CreateFrame(streamEpoch: 1, startSample: 0, speech, descriptor.FrontendFingerprint));

            var ownerQuery = new SpeakerEvidenceQuery(
                SpeakerVerificationPurpose.BargeInCommand,
                1,
                0,
                8000,
                InputComplete: true,
                CandidateId: verifier.NewCandidateId());
            SpeakerVerificationResult firstResult = await verifier.WaitForDecisionAsync(ownerQuery, TimeSpan.FromSeconds(2));
            Assert.Equal(SpeakerVerificationStatus.Match, firstResult.Status);

            service.SetCaptureEmbedding(Impostor);
            verifier.OnIdentityCapture(CreateFrame(streamEpoch: 1, startSample: 0, speech, descriptor.FrontendFingerprint));

            var impostorQuery = new SpeakerEvidenceQuery(
                SpeakerVerificationPurpose.BargeInCommand,
                1,
                0,
                8000,
                InputComplete: true,
                CandidateId: verifier.NewCandidateId());
            SpeakerVerificationResult afterReset = await verifier.WaitForDecisionAsync(impostorQuery, TimeSpan.FromSeconds(2));
            Assert.Equal(SpeakerVerificationStatus.Mismatch, afterReset.Status);
            Assert.False(afterReset.UsedRecentSpeakerPrior);
        }
        finally
        {
            await verifier.StopAsync();
        }
    }

    [Fact]
    public void SpeakerEmbeddingMath_TryNormalizeInPlace_HandlesSubnormalAndLargeFiniteVectors()
    {
        float[] tiny = [1e-40f, 0f, 0f, 0f];
        Assert.True(SpeakerEmbeddingMath.TryNormalizeInPlace(tiny));
        Assert.All(tiny, static v => Assert.True(float.IsFinite(v)));
        Assert.Equal(1f, SpeakerEmbeddingMath.CosineSimilarity(tiny, [1f, 0f, 0f, 0f]), tolerance: 1e-6f);

        float[] huge = [3e38f, 3e38f, 0f, 0f];
        Assert.True(SpeakerEmbeddingMath.TryNormalizeInPlace(huge));
        Assert.All(huge, static v => Assert.True(float.IsFinite(v)));
        float expected = 1f / MathF.Sqrt(2f);
        Assert.Equal(expected, huge[0], tolerance: 1e-5f);
        Assert.Equal(expected, huge[1], tolerance: 1e-5f);
    }

    [Fact]
    public async Task SpeakerCompetitorBank_ObserveRender_IgnoresNonFiniteRenderRms()
    {
        using var service = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
        var options = new VoiceAssistantSpeakerOptions();
        SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(service, options, SampleRate, 1, new SpeakerPurposeSet(false, true, false));
        var competitors = new SpeakerCompetitorBank(maxPrototypes: 2, sampleRate: SampleRate, windowSamples: 8000, renderActiveRms: 0.02f);
        var diagnostics = new SpeakerVerificationDiagnostics(NullLogger.Instance, TimeProvider.System);
        using var lane = new StreamingSpeakerLane(service, policy, competitors, diagnostics, TimeProvider.System, NullLogger.Instance);
        lane.Start();
        try
        {
            float[] renderChunk = CreateSpeechSamples(8000, amplitude: 0.25f);

            competitors.ObserveRender(streamEpoch: 1, renderChunk, renderRms: float.NaN, playbackActive: true, lane);
            Assert.False(lane.HasPendingBackgroundWork);
            Assert.Equal(0, service.ExtractCallCount);

            competitors.ObserveRender(streamEpoch: 1, renderChunk, renderRms: 0.15f, playbackActive: true, lane);
            DateTime deadline = DateTime.UtcNow.AddSeconds(2);
            while (!competitors.Snapshot.IsUsable)
            {
                Assert.True(DateTime.UtcNow < deadline, "Expected competitor embedding extraction for valid finite renderRms.");
                await Task.Delay(10);
            }

            Assert.True(service.ExtractCallCount >= 1);
        }
        finally
        {
            await lane.StopAsync();
        }
    }

    [Fact]
    public void SpeakerScorer_SwapsPrototypeRankAfterNormalization_ExcludesCentroidFromTop2_AndHonorsEchoDominance()
    {
        float[] protoA = FakeSpeakerService.Normalize([1f, 0f, 0f, 0f]);
        float[] protoB = FakeSpeakerService.Normalize([0f, 1f, 0f, 0f]);
        float[] centroid = FakeSpeakerService.Normalize([0.7071f, 0.7071f, 0f, 0f]);
        float[] test = FakeSpeakerService.Normalize([0.80f, 0.60f, 0f, 0f]);

        var bank = new SpeakerPrototypeBank(centroid, [new SpeakerPrototype("pA", protoA, 0.95f), new SpeakerPrototype("pB", protoB, 0.95f)]);
        var bankStats = new SpeakerAsNormCohort.BankStats(
            centroidStats: new SpeakerAsNormCohort.Stats(0.00f, 0.10f, "test-v1"),
            prototypeStats: [new SpeakerAsNormCohort.Stats(0.75f, 0.10f, "test-v1"), new SpeakerAsNormCohort.Stats(0.10f, 0.10f, "test-v1")],
            cohortVersion: "test-v1");
        var testStats = new SpeakerAsNormCohort.Stats(0.20f, 0.20f, "test-v1");

        SpeakerScorer.AsNormScore score = SpeakerScorer.ScoreAsNorm(test, bank, bankStats, in testStats, isEchoDominated: false, minStd: 1e-3f, out _);
        Assert.True(score.IsValid);
        Assert.Equal(1, score.BestPrototypeIndex);
        Assert.True(score.BestPrototypeZ > score.SecondPrototypeZ);
        Assert.True(score.CentroidZ > score.BestPrototypeZ);
        Assert.Equal(0.5f * (score.BestPrototypeZ + score.SecondPrototypeZ), score.Top2MeanZ, precision: 5);
        Assert.Equal(Math.Max(score.Top2MeanZ, Math.Min(score.CentroidZ, score.BestPrototypeZ)), score.ConsensusZ, precision: 5);
        Assert.True(score.ConsensusZ > 2.5f);

        SpeakerScorer.AsNormScore echoScore = SpeakerScorer.ScoreAsNorm(test, bank, bankStats, in testStats, isEchoDominated: true, minStd: 1e-3f, out _);
        Assert.True(echoScore.IsValid);
        Assert.True(echoScore.BlockedByEchoDominance);
        Assert.False(echoScore.ClearsThreshold(1.55f));
    }

    [Fact]
    public void SpeakerVerifier_AsNorm_FailsClosedOnBadOrMissingCohort()
    {
        const string digest = "78817ca21a9707ad886d50745162231027a09c997fbf2ecf741c5d8ff4db1bf8";
        string tempDir = CreateTempDir("asnorm-test");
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

            SpeakerAsNormCohort.SaveBinary(
                cohortPath,
                SpeakerAsNormCohort.CreateFromVectors("unit-cohort-24", digest, defaultTopK: 8, cohortVectors),
                useFloat16: true);

            using var service = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4)
            {
                ModelId = "voicebox_stream_sv_fl12m_v1",
                ModelDigest = digest,
                CohortPath = null,
            };
            IdentityCaptureDescriptor descriptor = CreateDescriptor();
            SpeakerProfileVariant variant = CreateVariant(descriptor);
            EnrolledSpeakerRecord[] enrolled = [new EnrolledSpeakerRecord(new AssistantUserProfile("owner", "Owner"), variant)];

            var options = new VoiceAssistantSpeakerOptions { AsNormCohortPath = cohortPath };
            SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(service, options, SampleRate, 1, new SpeakerPurposeSet(false, false, true));

            service.ModelDigest = "0000000000000000000000000000000000000000000000000000000000000000";
            Assert.Throws<InvalidOperationException>(
                () => new SpeakerVerifier(service, policy, enrolled, descriptor, NullLogger.Instance, TimeProvider.System));

            service.ModelDigest = digest;
            var missingOptions = new VoiceAssistantSpeakerOptions { AsNormCohortPath = Path.Combine(tempDir, "does-not-exist.bin") };
            Assert.Throws<InvalidOperationException>(() => new SpeakerVerifier(
                service,
                SpeakerDecisionPolicy.Create(service, missingOptions, SampleRate, 1, new SpeakerPurposeSet(false, false, true)),
                enrolled,
                descriptor,
                NullLogger.Instance,
                TimeProvider.System));

            var noCohortOptions = new VoiceAssistantSpeakerOptions { AsNormCohortPath = null };
            Assert.Throws<InvalidOperationException>(() => new SpeakerVerifier(
                service,
                SpeakerDecisionPolicy.Create(service, noCohortOptions, SampleRate, 1, new SpeakerPurposeSet(false, false, true)),
                enrolled,
                descriptor,
                NullLogger.Instance,
                TimeProvider.System));

            var highMinStdTuning = new SpeakerTuning { AsNormMinStd = 0.99f };
            Assert.Throws<InvalidOperationException>(() => new SpeakerVerifier(
                service,
                SpeakerDecisionPolicy.Create(service, options, SampleRate, 1, new SpeakerPurposeSet(false, false, true), tuning: highMinStdTuning),
                enrolled,
                descriptor,
                NullLogger.Instance,
                TimeProvider.System));
        }
        finally
        {
            DeleteDirSafe(tempDir);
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
        SpeakerDecisionPolicy.ScoringPolicy scoring = SpeakerDecisionPolicy.ScoringPolicy.CreateDefault();
        SpeakerAsNormCohort cohort = TestSpeakerCohort.GetOrCreate(4);
        Assert.True(cohort.TryComputeBankStats(bank, 0, scoring.AsNormMinStd, out SpeakerAsNormCohort.BankStats? bankStats));

        var badStats = new SpeakerAsNormCohort.Stats(0.1f, 0.2f, "other-cohort-version");
        SpeakerWindowScore invalidScore = SpeakerScorer.Score(
            OwnerBase,
            in badStats,
            bank,
            bankStats!,
            cohort,
            -2.0f,
            0.40f,
            scoring,
            null,
            0.5f,
            float.NaN,
            false);
        Assert.False(invalidScore.IsFinite);
        Assert.False(invalidScore.IsMatch(-2.0f));
        Assert.False(invalidScore.IsRejected(1.60f, 0.40f));
    }

    [Fact]
    public void SpeakerScoringBackend_HighTtsDampingZero_StillAppliesUnrescuedPenalty()
    {
        SpeakerPrototypeBank bank = CreateOwnerBank();
        SpeakerDecisionPolicy.ScoringPolicy scoring = SpeakerDecisionPolicy.ScoringPolicy.CreateDefault();
        SpeakerAsNormCohort cohort = TestSpeakerCohort.GetOrCreate(4);
        Assert.True(cohort.TryComputeBankStats(bank, 0, scoring.AsNormMinStd, out SpeakerAsNormCohort.BankStats? bankStats));

        float[] corrCompetitor = FakeSpeakerService.Normalize([0.60f, 0f, 0.80f, 0f]);
        var competitors = new SpeakerCompetitorBank(maxPrototypes: 4);
        competitors.ObservePrototype(corrCompetitor);
        float[] testVec = FakeSpeakerService.Normalize([0.84f, 0f, 0.5426f, 0f]);
        Assert.True(cohort.TryComputeStats(testVec, 0, scoring.AsNormMinStd, out SpeakerAsNormCohort.Stats testStats));

        SpeakerWindowScore withoutCompetitor = SpeakerScorer.Score(
            testVec,
            in testStats,
            bank,
            bankStats!,
            cohort,
            1.00f,
            0.40f,
            scoring,
            null,
            0.5f,
            0.8f,
            true);
        SpeakerWindowScore withCompetitor = SpeakerScorer.Score(
            testVec,
            in testStats,
            bank,
            bankStats!,
            cohort,
            1.00f,
            0.40f,
            scoring,
            competitors.Snapshot,
            0.5f,
            0.8f,
            true);

        Assert.False(withCompetitor.IsEchoDominated);
        Assert.True(withCompetitor.Reported < withoutCompetitor.Reported);
    }

    [Fact]
    public async Task SpeakerVerifier_RecentOwnerPrior_PausesDecayDuringPlaybackAndClearsOnImpostorMismatch()
    {
        using var service = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
        service.SetCaptureEmbedding(OwnerBase);

        IdentityCaptureDescriptor descriptor = CreateDescriptor();
        SpeakerProfileVariant variant = CreateVariant(descriptor);
        float[] borderlineVector = FakeSpeakerService.Normalize([0.74f, 0.6726f, 0f, 0f]);
        SpeakerAsNormCohort cohort = TestSpeakerCohort.GetOrCreate(4);
        SpeakerPrototypeBank cleanBank = variant.Banks[SpeakerPurposeBank.CleanNearEnd];
        Assert.True(cohort.TryComputeBankStats(cleanBank, 0, 1e-3f, out SpeakerAsNormCohort.BankStats? cleanStats));
        Assert.True(cohort.TryComputeStats(borderlineVector, 0, 1e-3f, out SpeakerAsNormCohort.Stats borderlineStats));
        float borderlineZ = SpeakerScorer.ScoreAsNorm(borderlineVector, cleanBank, cleanStats!, in borderlineStats, false, 1e-3f, out _).ConsensusZ;

        var options = new VoiceAssistantSpeakerOptions
        {
            MinSpeechDuration = TimeSpan.FromMilliseconds(400),
            Thresholds = new(borderlineZ + 0.15f),
            RecentSpeakerPriorWindow = TimeSpan.FromMilliseconds(1000),
        };
        var speakerTuning = new SpeakerTuning
        {
            HighConfidenceThreshold = borderlineZ + 1.00f,
            ShortUtterancePriorThresholdRelaxation = 0.40f,
        };

        SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(
            service,
            options,
            SampleRate,
            1,
            new SpeakerPurposeSet(false, true, true),
            tuning: speakerTuning);
        using var verifier = new SpeakerVerifier(
            service,
            policy,
            [new EnrolledSpeakerRecord(new AssistantUserProfile("owner", "Owner"), variant)],
            descriptor,
            NullLogger.Instance,
            TimeProvider.System);
        verifier.Start();
        try
        {
            float[] speech = CreateSpeechSamples(8000, amplitude: 0.25f);
            verifier.OnIdentityCapture(CreateFrame(1, 0, speech, descriptor.FrontendFingerprint));
            SpeakerVerificationResult firstResult = await verifier.WaitForDecisionAsync(
                new SpeakerEvidenceQuery(SpeakerVerificationPurpose.SingleTalk, 1, 0, 8000, InputComplete: true, CandidateId: verifier.NewCandidateId()),
                TimeSpan.FromSeconds(2));
            Assert.Equal(SpeakerVerificationStatus.Match, firstResult.Status);

            verifier.SetPlaybackActive(true);
            float[] playbackChunk = CreateSpeechSamples(8000, amplitude: 0.02f);
            for (int i = 1; i <= 6; i++)
                verifier.OnIdentityCapture(CreateFrame(1, i * 8000L, playbackChunk, descriptor.FrontendFingerprint));
            verifier.SetPlaybackActive(false);

            service.SetCaptureEmbedding(borderlineVector);
            long shortStart = 7 * 8000L;
            verifier.OnIdentityCapture(CreateFrame(1, shortStart, speech, descriptor.FrontendFingerprint));
            SpeakerVerificationResult shortResult = await verifier.WaitForDecisionAsync(
                new SpeakerEvidenceQuery(
                    SpeakerVerificationPurpose.SingleTalk,
                    1,
                    shortStart,
                    shortStart + 8000,
                    InputComplete: true,
                    CandidateId: verifier.NewCandidateId()),
                TimeSpan.FromSeconds(2));
            Assert.Equal(SpeakerVerificationStatus.Match, shortResult.Status);

            service.SetCaptureEmbedding(Impostor);
            long impStart = 8 * 8000L;
            verifier.OnIdentityCapture(CreateFrame(1, impStart, speech, descriptor.FrontendFingerprint));
            SpeakerVerificationResult impResult = await verifier.WaitForDecisionAsync(
                new SpeakerEvidenceQuery(
                    SpeakerVerificationPurpose.SingleTalk,
                    1,
                    impStart,
                    impStart + 8000,
                    InputComplete: true,
                    CandidateId: verifier.NewCandidateId()),
                TimeSpan.FromSeconds(2));
            Assert.Equal(SpeakerVerificationStatus.Mismatch, impResult.Status);

            service.SetCaptureEmbedding(borderlineVector);
            long afterStart = 9 * 8000L;
            verifier.OnIdentityCapture(CreateFrame(1, afterStart, speech, descriptor.FrontendFingerprint));
            SpeakerVerificationResult afterResult = await verifier.WaitForDecisionAsync(
                new SpeakerEvidenceQuery(
                    SpeakerVerificationPurpose.SingleTalk,
                    1,
                    afterStart,
                    afterStart + 8000,
                    InputComplete: true,
                    CandidateId: verifier.NewCandidateId()),
                TimeSpan.FromSeconds(2));
            Assert.NotEqual(SpeakerVerificationStatus.Match, afterResult.Status);
        }
        finally
        {
            await verifier.StopAsync();
        }
    }

    [Fact]
    public async Task SpeakerVerifier_DualBankScoringAndWakeupPhraseBankRoundTrip()
    {
        using var service = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
        IdentityCaptureDescriptor descriptor = CreateDescriptor();
        var clock = new ManualTimeProvider();

        var banks = new Dictionary<SpeakerPurposeBank, SpeakerPrototypeBank>
        {
            [SpeakerPurposeBank.CleanNearEnd] = CreateBank(OwnerBase),
            [SpeakerPurposeBank.DoubleTalkNearEnd] = CreateBank(OwnerDoubleTalk),
            [SpeakerPurposeBank.WakeupPhrase] = CreateBank(OwnerWakeup),
        };
        var variant = new SpeakerProfileVariant("v1", descriptor.FrontendFingerprint, descriptor.TapId, clock.GetUtcNow(), banks, SpeakerProfileQuality.Empty);

        string tempPath = Path.Combine(AppContext.BaseDirectory, "tmp-tests", $"vbx-dualbank-{Guid.NewGuid():N}.json");
        try
        {
            var profile = new SpeakerProfile("owner", clock.GetUtcNow(), SpeakerProfileStore.DescribeProvider(service), [variant]);
            await SpeakerProfileStore.SaveAsync(service, tempPath, profile, clock);
            SpeakerProfile reloaded = SpeakerProfileStore.Load(service, tempPath, expectedSpeakerId: "owner");
            SpeakerProfileVariant reloadedVariant = SpeakerProfileStore.RequireVariant(
                reloaded,
                descriptor,
                [SpeakerPurposeBank.CleanNearEnd, SpeakerPurposeBank.DoubleTalkNearEnd],
                tempPath);
            Assert.True(reloadedVariant.TryGetBank(SpeakerPurposeBank.WakeupPhrase, out SpeakerPrototypeBank? reloadedWakeup));
            Assert.NotNull(reloadedWakeup);

            SpeakerAsNormCohort cohort = TestSpeakerCohort.GetOrCreate(4);
            Assert.True(cohort.TryComputeBankStats(banks[SpeakerPurposeBank.CleanNearEnd], 0, 1e-3f, out SpeakerAsNormCohort.BankStats? cleanStats));
            Assert.True(cohort.TryComputeBankStats(banks[SpeakerPurposeBank.DoubleTalkNearEnd], 0, 1e-3f, out SpeakerAsNormCohort.BankStats? dtStats));
            Assert.True(cohort.TryComputeBankStats(banks[SpeakerPurposeBank.WakeupPhrase], 0, 1e-3f, out SpeakerAsNormCohort.BankStats? wkStats));
            Assert.True(cohort.TryComputeStats(OwnerBase, 0, 1e-3f, out SpeakerAsNormCohort.Stats cleanTestStats));
            Assert.True(cohort.TryComputeStats(OwnerWakeup, 0, 1e-3f, out SpeakerAsNormCohort.Stats wkTestStats));
            float crossDtZ = SpeakerScorer.ScoreAsNorm(
                OwnerBase,
                banks[SpeakerPurposeBank.DoubleTalkNearEnd],
                dtStats!,
                in cleanTestStats,
                false,
                1e-3f,
                out _).ConsensusZ;
            float selfCleanZ = SpeakerScorer.ScoreAsNorm(
                OwnerBase,
                banks[SpeakerPurposeBank.CleanNearEnd],
                cleanStats!,
                in cleanTestStats,
                false,
                1e-3f,
                out _).ConsensusZ;
            float crossCleanZ = SpeakerScorer.ScoreAsNorm(
                OwnerWakeup,
                banks[SpeakerPurposeBank.CleanNearEnd],
                cleanStats!,
                in wkTestStats,
                false,
                1e-3f,
                out _).ConsensusZ;
            float selfWakeupZ = SpeakerScorer.ScoreAsNorm(
                OwnerWakeup,
                banks[SpeakerPurposeBank.WakeupPhrase],
                wkStats!,
                in wkTestStats,
                false,
                1e-3f,
                out _).ConsensusZ;
            float strictThreshold = 0.5f * (Math.Max(crossDtZ, crossCleanZ) + Math.Min(selfCleanZ, selfWakeupZ));

            var options = new VoiceAssistantSpeakerOptions { MinSpeechDuration = TimeSpan.FromMilliseconds(400), Thresholds = new(strictThreshold) };
            var speakerTuning = new SpeakerTuning { HighConfidenceThreshold = strictThreshold + 0.80f };

            SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(
                service,
                options,
                SampleRate,
                1,
                new SpeakerPurposeSet(true, true, false),
                tuning: speakerTuning);
            using var verifier = new SpeakerVerifier(
                service,
                policy,
                [new EnrolledSpeakerRecord(new AssistantUserProfile("owner", "Owner"), reloadedVariant)],
                descriptor,
                NullLogger.Instance,
                TimeProvider.System);
            verifier.Start();
            try
            {
                float[] speech = CreateSpeechSamples(8000, amplitude: 0.25f);

                service.SetCaptureEmbedding(OwnerBase);
                verifier.OnIdentityCapture(CreateFrame(1, 0, speech, descriptor.FrontendFingerprint));
                SpeakerVerificationResult bargeInResult = await verifier.WaitForDecisionAsync(
                    new SpeakerEvidenceQuery(
                        SpeakerVerificationPurpose.BargeInCommand,
                        1,
                        0,
                        8000,
                        InputComplete: true,
                        CandidateId: verifier.NewCandidateId()),
                    TimeSpan.FromSeconds(2));
                Assert.Equal(SpeakerVerificationStatus.Match, bargeInResult.Status);

                service.SetCaptureEmbedding(OwnerWakeup);
                verifier.OnIdentityCapture(CreateFrame(1, 8000, speech, descriptor.FrontendFingerprint));
                SpeakerVerificationResult wakeupResult = await verifier.WaitForDecisionAsync(
                    new SpeakerEvidenceQuery(SpeakerVerificationPurpose.Wakeup, 1, 8000, 16000, InputComplete: true, CandidateId: verifier.NewCandidateId()),
                    TimeSpan.FromSeconds(2));
                Assert.Equal(SpeakerVerificationStatus.Match, wakeupResult.Status);
            }
            finally
            {
                await verifier.StopAsync();
            }
        }
        finally
        {
            try { File.Delete(tempPath); }
            catch { }
        }
    }

    [Fact]
    public void SpeakerAsNormCohort_UnnormalizedVectorMatchesUnitVector_AndOverflowHeaderReturnsFalse()
    {
        SpeakerAsNormCohort cohort = TestSpeakerCohort.GetOrCreate(4);
        float[] unit = FakeSpeakerService.Normalize([0.8f, 0.4f, 0.2f, 0.1f]);
        float[] scaled = unit.Select(static v => v * 7.5f).ToArray();

        Assert.True(cohort.TryComputeStats(unit, 0, 1e-3f, out SpeakerAsNormCohort.Stats unitStats));
        Assert.True(cohort.TryComputeStats(scaled, 0, 1e-3f, out SpeakerAsNormCohort.Stats scaledStats));
        Assert.Equal(unitStats.Mean, scaledStats.Mean, precision: 5);
        Assert.Equal(unitStats.Std, scaledStats.Std, precision: 5);
        Assert.False(cohort.TryComputeStats([0f, 0f, 0f, 0f], 0, 1e-3f, out _));

        string tempPath = Path.Combine(AppContext.BaseDirectory, "tmp-tests", $"vbx-corrupt-cohort-{Guid.NewGuid():N}.bin");
        Directory.CreateDirectory(Path.GetDirectoryName(tempPath)!);
        try
        {
            var corrupt = new byte[48];
            corrupt[0] = (byte)'V';
            corrupt[1] = (byte)'B';
            corrupt[2] = (byte)'X';
            corrupt[3] = (byte)'C';
            corrupt[4] = 1;
            corrupt[6] = 1;
            corrupt[8] = 0xFF;
            corrupt[9] = 0xFF;
            corrupt[10] = 0xFF;
            corrupt[11] = 0xFF;
            File.WriteAllBytes(tempPath, corrupt);

            Assert.False(SpeakerAsNormCohort.TryLoad(tempPath, 4, null, out SpeakerAsNormCohort? loaded, out string? error));
            Assert.Null(loaded);
            Assert.False(string.IsNullOrWhiteSpace(error));
        }
        finally
        {
            try { File.Delete(tempPath); }
            catch { }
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
        string tempPath = Path.Combine(AppContext.BaseDirectory, "tmp-tests", $"vbx-prior-cohort-{Guid.NewGuid():N}.bin");
        Directory.CreateDirectory(Path.GetDirectoryName(tempPath)!);
        try
        {
            SpeakerAsNormCohort.SaveBinary(tempPath, created, useFloat16: true);
            Assert.True(SpeakerAsNormCohort.TryLoad(tempPath, 4, "abcdef123456", out SpeakerAsNormCohort? loaded, out string? err), err);
            Assert.Equal(priorMean, loaded!.PriorMean, precision: 6);
            Assert.Equal(priorStd, loaded.PriorStd, precision: 6);

            float[] outOfDomain = FakeSpeakerService.Normalize([0f, 0f, 0.05f, 0.998f]);
            Assert.True(loaded.TryComputeStats(outOfDomain, 0, 1e-3f, out SpeakerAsNormCohort.Stats oodStats));
            Assert.Equal(priorMean, oodStats.Mean, precision: 5);
            Assert.Equal(priorStd, oodStats.Std, precision: 5);
        }
        finally
        {
            try { File.Delete(tempPath); }
            catch { }
        }
    }

    [Fact]
    public async Task SpeakerVerifier_MultiUserOpenSet_DistinguishesAliceAndBobAndRejectsStranger()
    {
        using var service = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
        IdentityCaptureDescriptor descriptor = CreateDescriptor();
        var options = new VoiceAssistantSpeakerOptions
        {
            MinSpeechDuration = TimeSpan.FromMilliseconds(400),
            Thresholds = new(1.60f),
            CompetitorMargin = 0.75f,
        };
        SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(service, options, SampleRate, 1, new SpeakerPurposeSet(false, false, true));
        EnrolledSpeakerRecord[] enrolled =
        [
            CreateEnrolledRecord(new AssistantUserProfile("alice", "Alice"), descriptor, AliceEmbedding),
            CreateEnrolledRecord(new AssistantUserProfile("bob", "Bob"), descriptor, BobEmbedding),
        ];

        using var verifier = new SpeakerVerifier(service, policy, enrolled, descriptor, NullLogger.Instance, TimeProvider.System);
        verifier.Start();
        try
        {
            float[] speech = CreateSpeechSamples(8000, 0.25f);

            service.SetCaptureEmbedding(AliceEmbedding);
            verifier.OnIdentityCapture(CreateFrame(1, 0, speech, descriptor.FrontendFingerprint));
            SpeakerVerificationResult aliceResult = await verifier.WaitForDecisionAsync(
                new SpeakerEvidenceQuery(SpeakerVerificationPurpose.SingleTalk, 1, 0, 8000, InputComplete: true, CandidateId: verifier.NewCandidateId()),
                TimeSpan.FromSeconds(2));

            service.SetCaptureEmbedding(BobEmbedding);
            verifier.OnIdentityCapture(CreateFrame(1, 8000, speech, descriptor.FrontendFingerprint));
            SpeakerVerificationResult bobResult = await verifier.WaitForDecisionAsync(
                new SpeakerEvidenceQuery(SpeakerVerificationPurpose.SingleTalk, 1, 8000, 16000, InputComplete: true, CandidateId: verifier.NewCandidateId()),
                TimeSpan.FromSeconds(2));

            service.SetCaptureEmbedding(StrangerEmbedding);
            verifier.OnIdentityCapture(CreateFrame(1, 16000, speech, descriptor.FrontendFingerprint));
            SpeakerVerificationResult strangerResult = await verifier.WaitForDecisionAsync(
                new SpeakerEvidenceQuery(SpeakerVerificationPurpose.SingleTalk, 1, 16000, 24000, InputComplete: true, CandidateId: verifier.NewCandidateId()),
                TimeSpan.FromSeconds(2));

            Assert.Equal(SpeakerVerificationStatus.Match, aliceResult.Status);
            Assert.Equal("alice", aliceResult.MatchedUserId);
            Assert.Equal("bob", aliceResult.RunnerUpUserId);
            Assert.True(aliceResult.MarginZ >= options.CompetitorMargin);

            Assert.Equal(SpeakerVerificationStatus.Match, bobResult.Status);
            Assert.Equal("bob", bobResult.MatchedUserId);
            Assert.Equal("alice", bobResult.RunnerUpUserId);
            Assert.True(bobResult.MarginZ >= options.CompetitorMargin);

            Assert.Equal(SpeakerVerificationStatus.Mismatch, strangerResult.Status);
            Assert.Null(strangerResult.MatchedUserId);
        }
        finally
        {
            await verifier.StopAsync();
        }
    }

    [Fact]
    public async Task SpeakerVerifier_Top1Top2WithinCompetitorMargin_RejectsAsAmbiguousSpeakerConflict()
    {
        using var service = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
        IdentityCaptureDescriptor descriptor = CreateDescriptor();
        var options = new VoiceAssistantSpeakerOptions
        {
            MinSpeechDuration = TimeSpan.FromMilliseconds(400),
            Thresholds = new(1.20f),
            CompetitorMargin = 0.75f,
        };
        SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(service, options, SampleRate, 1, new SpeakerPurposeSet(false, false, true));
        float[] closeBob = FakeSpeakerService.Normalize([0.90f, 0.4359f, 0f, 0f]);
        EnrolledSpeakerRecord[] enrolled =
        [
            CreateEnrolledRecord(new AssistantUserProfile("alice", "Alice"), descriptor, AliceEmbedding),
            CreateEnrolledRecord(new AssistantUserProfile("bob", "Bob"), descriptor, closeBob),
        ];

        using var verifier = new SpeakerVerifier(service, policy, enrolled, descriptor, NullLogger.Instance, TimeProvider.System);
        verifier.Start();
        try
        {
            float[] midpoint = FakeSpeakerService.Normalize([0.975f, 0.222f, 0f, 0f]);
            service.SetCaptureEmbedding(midpoint);
            float[] speech = CreateSpeechSamples(8000, 0.25f);
            verifier.OnIdentityCapture(CreateFrame(1, 0, speech, descriptor.FrontendFingerprint));

            SpeakerVerificationResult result = await verifier.WaitForDecisionAsync(
                new SpeakerEvidenceQuery(SpeakerVerificationPurpose.SingleTalk, 1, 0, 8000, InputComplete: true, CandidateId: verifier.NewCandidateId()),
                TimeSpan.FromSeconds(2));

            Assert.Equal(SpeakerVerificationStatus.InsufficientEvidence, result.Status);
            Assert.Equal(SpeakerVerificationReason.AmbiguousSpeakerConflict, result.Reason);
            Assert.Null(result.MatchedUserId);
            Assert.True(result.MarginZ < options.CompetitorMargin);
        }
        finally
        {
            await verifier.StopAsync();
        }
    }

    [Fact]
    public async Task SpeakerVerifier_MidUtteranceSpeakerSwitchAliceToBob_RejectsAsAmbiguousSpeakerConflict()
    {
        using var service = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
        int stepIndex = 0;
        service.StepEmbeddingSelector = _ => Interlocked.Increment(ref stepIndex) <= 28 ? AliceEmbedding : BobEmbedding;

        IdentityCaptureDescriptor descriptor = CreateDescriptor();
        var options = new VoiceAssistantSpeakerOptions
        {
            MinSpeechDuration = TimeSpan.FromMilliseconds(400),
            Thresholds = new(1.20f),
            CompetitorMargin = 0.75f,
        };
        SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(service, options, SampleRate, 1, new SpeakerPurposeSet(false, false, true));
        EnrolledSpeakerRecord[] enrolled =
        [
            CreateEnrolledRecord(new AssistantUserProfile("alice", "Alice"), descriptor, AliceEmbedding),
            CreateEnrolledRecord(new AssistantUserProfile("bob", "Bob"), descriptor, BobEmbedding),
        ];

        using var verifier = new SpeakerVerifier(service, policy, enrolled, descriptor, NullLogger.Instance, TimeProvider.System);
        verifier.Start();
        try
        {
            float[] speech = CreateSpeechSamples(19200, 0.25f);
            verifier.OnIdentityCapture(CreateFrame(1, 0, speech, descriptor.FrontendFingerprint));

            SpeakerVerificationResult result = await verifier.WaitForDecisionAsync(
                new SpeakerEvidenceQuery(SpeakerVerificationPurpose.SingleTalk, 1, 0, 19200, InputComplete: true, CandidateId: verifier.NewCandidateId()),
                TimeSpan.FromSeconds(2));

            Assert.NotEqual(SpeakerVerificationStatus.Match, result.Status);
            Assert.Null(result.MatchedUserId);
            Assert.Equal(SpeakerVerificationReason.AmbiguousSpeakerConflict, result.Reason);
        }
        finally
        {
            await verifier.StopAsync();
        }
    }

    [Fact]
    public async Task SpeakerVerifier_RecentSpeakerPrior_AntiStickiness_DoesNotStealBobTurnAfterAlice()
    {
        using var service = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
        IdentityCaptureDescriptor descriptor = CreateDescriptor();
        var options = new VoiceAssistantSpeakerOptions
        {
            MinSpeechDuration = TimeSpan.FromMilliseconds(500),
            Thresholds = new(1.60f),
            RecentSpeakerPriorWindow = TimeSpan.FromMilliseconds(15_000),
        };
        SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(service, options, SampleRate, 1, new SpeakerPurposeSet(false, false, true));
        EnrolledSpeakerRecord[] enrolled =
        [
            CreateEnrolledRecord(new AssistantUserProfile("alice", "Alice"), descriptor, AliceEmbedding),
            CreateEnrolledRecord(new AssistantUserProfile("bob", "Bob"), descriptor, BobEmbedding),
        ];

        using var verifier = new SpeakerVerifier(service, policy, enrolled, descriptor, NullLogger.Instance, TimeProvider.System);
        verifier.Start();
        try
        {
            float[] speech = CreateSpeechSamples(9600, 0.25f);
            service.SetCaptureEmbedding(AliceEmbedding);
            verifier.OnIdentityCapture(CreateFrame(1, 0, speech, descriptor.FrontendFingerprint));
            SpeakerVerificationResult aliceResult = await verifier.WaitForDecisionAsync(
                new SpeakerEvidenceQuery(SpeakerVerificationPurpose.SingleTalk, 1, 0, 9600, InputComplete: true, CandidateId: verifier.NewCandidateId()),
                TimeSpan.FromSeconds(2));
            Assert.Equal(SpeakerVerificationStatus.Match, aliceResult.Status);
            Assert.Equal("alice", aliceResult.MatchedUserId);

            service.SetCaptureEmbedding(BobEmbedding);
            verifier.OnIdentityCapture(CreateFrame(1, 9600, speech, descriptor.FrontendFingerprint));
            SpeakerVerificationResult bobResult = await verifier.WaitForDecisionAsync(
                new SpeakerEvidenceQuery(SpeakerVerificationPurpose.SingleTalk, 1, 9600, 19200, InputComplete: true, CandidateId: verifier.NewCandidateId()),
                TimeSpan.FromSeconds(2));

            Assert.Equal(SpeakerVerificationStatus.Match, bobResult.Status);
            Assert.Equal("bob", bobResult.MatchedUserId);
            Assert.False(bobResult.UsedRecentSpeakerPrior);
        }
        finally
        {
            await verifier.StopAsync();
        }
    }

    [Fact]
    public void SpeakerVerifier_TryGetConditioningEmbedding_ReturnsPerUserNormalizedEmbeddings()
    {
        using var service = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
        IdentityCaptureDescriptor descriptor = CreateDescriptor();
        SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(
            service,
            new VoiceAssistantSpeakerOptions(),
            SampleRate,
            1,
            new SpeakerPurposeSet(false, true, true));
        EnrolledSpeakerRecord[] enrolled =
        [
            CreateEnrolledRecord(new AssistantUserProfile("alice", "Alice"), descriptor, AliceEmbedding),
            CreateEnrolledRecord(new AssistantUserProfile("bob", "Bob"), descriptor, BobEmbedding),
        ];

        using var verifier = new SpeakerVerifier(service, policy, enrolled, descriptor, NullLogger.Instance, TimeProvider.System);

        Assert.True(verifier.TryGetConditioningEmbedding("alice", out ReadOnlyMemory<float> aliceCond));
        Assert.True(verifier.TryGetConditioningEmbedding("bob", out ReadOnlyMemory<float> bobCond));
        Assert.False(verifier.TryGetConditioningEmbedding("charlie", out ReadOnlyMemory<float> missingCond));
        Assert.True(missingCond.IsEmpty);
        Assert.True(SpeakerEmbeddingMath.CosineSimilarity(aliceCond.Span, AliceEmbedding) > 0.999f);
        Assert.True(SpeakerEmbeddingMath.CosineSimilarity(bobCond.Span, BobEmbedding) > 0.999f);
        Assert.True(MathF.Abs(SpeakerEmbeddingMath.CosineSimilarity(aliceCond.Span, bobCond.Span)) < 0.01f);
    }

    [Fact]
    public async Task SpeakerVerifier_EchoDominatedOtherUser_DoesNotPolluteRealSpeakerMargin()
    {
        using var service = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
        IdentityCaptureDescriptor descriptor = CreateDescriptor();
        var options = new VoiceAssistantSpeakerOptions
        {
            MinSpeechDuration = TimeSpan.FromMilliseconds(400),
            Thresholds = new(2.00f),
            CompetitorMargin = 2.00f,
        };
        SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(service, options, SampleRate, 1, new SpeakerPurposeSet(false, true, false));
        float[] ttsCompetitor = FakeSpeakerService.Normalize([0.65f, 0.7599f, 0f, 0f]);
        EnrolledSpeakerRecord[] enrolled =
        [
            CreateEnrolledRecord(new AssistantUserProfile("alice", "Alice"), descriptor, AliceEmbedding),
            CreateEnrolledRecord(new AssistantUserProfile("bob", "Bob"), descriptor, BobEmbedding),
        ];

        using var verifier = new SpeakerVerifier(service, policy, enrolled, descriptor, NullLogger.Instance, TimeProvider.System);
        verifier.Start();
        try
        {
            Assert.True(verifier.Competitors.ObservePrototype(ttsCompetitor));
            verifier.SetPlaybackActive(true);
            float[] mixedTest = FakeSpeakerService.Normalize([0.92f, 0.3919f, 0f, 0f]);
            service.SetCaptureEmbedding(mixedTest);

            float[] speech = CreateSpeechSamples(8000, 0.25f);
            verifier.OnIdentityCapture(CreateFrame(1, 0, speech, descriptor.FrontendFingerprint, renderRms: 0.15f));
            verifier.ObserveNearEndQuality(new ResolvedNearEndQuality(1, 0, 8000, 0.90f, IsNearEndSpeech: true, IsEchoLike: false));

            SpeakerVerificationResult result = await verifier.WaitForDecisionAsync(
                new SpeakerEvidenceQuery(SpeakerVerificationPurpose.BargeInCommand, 1, 0, 8000, InputComplete: true, CandidateId: verifier.NewCandidateId()),
                TimeSpan.FromSeconds(2));

            Assert.Equal(SpeakerVerificationStatus.Match, result.Status);
            Assert.Equal("alice", result.MatchedUserId);
            Assert.Null(result.RunnerUpUserId);
            Assert.True(float.IsNaN(result.MarginZ));
        }
        finally
        {
            await verifier.StopAsync();
        }
    }

    [Fact]
    public async Task SpeakerRegistryStore_CaseInsensitiveUserIdCollision_ThrowsWithoutOverwritingExistingProfile()
    {
        string registryDir = CreateTempDir("case-collision");
        var clock = new ManualTimeProvider();
        try
        {
            using var speaker = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
            IdentityCaptureDescriptor descriptor = CreateDescriptor();
            var aliceUpper = new AssistantUserProfile("Alice", "Alice Upper");
            EnrolledSpeakerRecord upperRec = CreateEnrolledRecord(aliceUpper, descriptor, AliceEmbedding);
            var upperProfile = new SpeakerProfile("Alice", clock.GetUtcNow(), SpeakerProfileStore.DescribeProvider(speaker), [upperRec.Variant]);
            await SpeakerRegistryStore.UpsertUserAsync(registryDir, speaker, aliceUpper, upperProfile, clock);

            var lowerUser = new AssistantUserProfile("alice", "Alice Lower");
            EnrolledSpeakerRecord lowerRec = CreateEnrolledRecord(lowerUser, descriptor, BobEmbedding);
            var lowerProfile = new SpeakerProfile("alice", clock.GetUtcNow(), SpeakerProfileStore.DescribeProvider(speaker), [lowerRec.Variant]);

            await Assert.ThrowsAsync<InvalidOperationException>(
                () => SpeakerRegistryStore.UpsertUserAsync(registryDir, speaker, lowerUser, lowerProfile, clock));

            IReadOnlyList<EnrolledSpeakerRecord> loaded = SpeakerRegistryStore.LoadEnrolledSpeakers(
                registryDir,
                speaker,
                descriptor,
                [SpeakerPurposeBank.CleanNearEnd]);
            EnrolledSpeakerRecord only = Assert.Single(loaded);
            Assert.Equal("Alice", only.User.UserId);
            Assert.Equal("Alice Upper", only.User.DisplayName);
        }
        finally
        {
            DeleteDirSafe(registryDir);
        }
    }

    [Fact]
    public async Task SpeakerProfileStore_SaveLoadRoundTrip_NullEntries_AndOverflowFailClosed()
    {
        using var service = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
        IdentityCaptureDescriptor descriptor = CreateDescriptor();
        var clock = new ManualTimeProvider();
        SpeakerProfileVariant variant = CreateVariant(descriptor);
        var profile = new SpeakerProfile("owner", clock.GetUtcNow(), SpeakerProfileStore.DescribeProvider(service), [variant]);

        string tempDir = CreateTempDir("profile-store");
        string profilePath = Path.Combine(tempDir, "owner-profile.json");
        try
        {
            await SpeakerProfileStore.SaveAsync(service, profilePath, profile, clock);
            SpeakerProfile loaded = SpeakerProfileStore.Load(service, profilePath, expectedSpeakerId: "owner");
            SpeakerProfileVariant matched = SpeakerProfileStore.RequireVariant(loaded, descriptor, [SpeakerPurposeBank.CleanNearEnd], profilePath);
            Assert.Equal(variant.VariantId, matched.VariantId);

            IdentityCaptureDescriptor wrongDescriptor = IdentityCaptureDescriptor.Create(SampleRate, 1, SampleFormat.Float32, true, true, "OtherAec");
            Assert.Throws<InvalidOperationException>(() =>
                SpeakerProfileStore.RequireVariant(loaded, wrongDescriptor, [SpeakerPurposeBank.CleanNearEnd], profilePath));

            string nullVariantPath = Path.Combine(tempDir, "null-variant.json");
            string providerJson =
                $"{{\"serviceId\":\"FakeSpeakerService\",\"serviceType\":\"{service.GetType().FullName}\","
                + "\"sampleRate\":16000,\"embeddingDimension\":4,\"chunkSamples\":1280,\"stepSamples\":320}";
            await File.WriteAllTextAsync(
                nullVariantPath,
                $"{{\"formatVersion\":9,\"schema\":\"speaker-profile-v4\",\"speakerId\":\"owner\",\"provider\":{providerJson},\"variants\":[null]}}");
            Assert.Throws<InvalidDataException>(() => SpeakerProfileStore.Load(service, nullVariantPath, expectedSpeakerId: "owner"));

            string overflowPath = Path.Combine(tempDir, "overflow.json");
            string overflowProvider =
                $"{{\"serviceId\":\"FakeSpeakerService\",\"serviceType\":\"{service.GetType().FullName}\","
                + "\"sampleRate\":16000,\"embeddingDimension\":1073741825,\"chunkSamples\":1280,\"stepSamples\":320}";
            await File.WriteAllTextAsync(
                overflowPath,
                $"{{\"formatVersion\":9,\"schema\":\"speaker-profile-v4\",\"speakerId\":\"owner\",\"provider\":{overflowProvider},"
                + "\"variants\":[{\"variantId\":\"v1\",\"frontendFingerprint\":\"fp\",\"tapId\":\"t\","
                + "\"banks\":{\"cleanNearEnd\":{\"centroid\":\"AAAAAA==\",\"prototypes\":[]}}}]}}");
            Assert.Throws<InvalidDataException>(() => SpeakerProfileStore.Load(service, overflowPath, expectedSpeakerId: "owner"));
        }
        finally
        {
            DeleteDirSafe(tempDir);
        }
    }

    [Fact]
    public void SpeakerDecisionPolicy_ConfirmSpeechRuns_UsesPerPurposeThresholdsAndFailsClosedOnMissingCohort()
    {
        using var speaker = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
        SpeakerPrototypeBank bank = CreateOwnerBank();
        var options = new VoiceAssistantSpeakerOptions
        {
            Thresholds = new VoiceAssistantSpeakerThresholds(2.80f, 3.60f, 1.60f),
            MinSpeechDuration = TimeSpan.FromMilliseconds(400),
        };
        float[] speechRun = CreateSpeechSamples(SampleRate * 2, 0.25f);

        speaker.SetCaptureEmbedding([0.99f, 0.08f, 0f, 0f]);
        SpeakerDecisionPolicy.ConfirmationEvaluation cleanResult = SpeakerOfflineEvaluator.ConfirmSpeechRuns(
            speaker,
            bank,
            [speechRun],
            options,
            isDoubleTalkContext: false);
        SpeakerDecisionPolicy.ConfirmationEvaluation dtResult = SpeakerOfflineEvaluator.ConfirmSpeechRuns(
            speaker,
            bank,
            [speechRun],
            options,
            isDoubleTalkContext: true);
        Assert.True(cleanResult.Passed);
        Assert.Equal(1.60f, cleanResult.Threshold, precision: 5);
        Assert.Equal(3.60f, dtResult.Threshold, precision: 5);

        speaker.SetCaptureEmbedding(Impostor);
        SpeakerDecisionPolicy.ConfirmationEvaluation impostorResult = SpeakerOfflineEvaluator.ConfirmSpeechRuns(speaker, bank, [speechRun], options);
        Assert.False(impostorResult.Passed);
        Assert.True(impostorResult.Score < 0f);

        speaker.CohortPath = null;
        Assert.Throws<InvalidOperationException>(() => SpeakerDecisionPolicy.ValidateCohort(speaker, options));
        Assert.Throws<InvalidOperationException>(() => SpeakerOfflineEvaluator.ConfirmSpeechRuns(speaker, bank, [speechRun], options));
    }

    [Fact]
    public async Task Tier2LinearAecTap_DuringPlaybackDoubleTalk_RoutesConvergedLinearResidualToStreamingEncoder()
    {
        float[] ownerEmb = FakeSpeakerService.Normalize([1f, 0f, 0f, 0f]);
        float[] distortedEmb = FakeSpeakerService.Normalize([0f, 1f, 0f, 0f]);

        using var speakerService = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4)
        {
            StepEmbeddingSelector = span =>
            {
                double energy = 0;
                for (int i = 0; i < span.Length; i++)
                    energy += (double)span[i] * span[i];
                return Math.Sqrt(energy / Math.Max(1, span.Length)) >= 0.25 ? ownerEmb : distortedEmb;
            },
        };
        var descriptor = new IdentityCaptureDescriptor("identity-test", SampleRate, 1, "aec", "ns", "none", "fp-linear-test");
        var options = new VoiceAssistantSpeakerOptions { MinSpeechDuration = TimeSpan.FromMilliseconds(400), Thresholds = new(1.60f) };
        var speakerTuning = new SpeakerTuning { HighConfidenceThreshold = 2.40f };
        SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(
            speakerService,
            options,
            SampleRate,
            1,
            new SpeakerPurposeSet(false, true, true),
            tuning: speakerTuning);
        var cleanBank = new SpeakerPrototypeBank(ownerEmb, [new SpeakerPrototype("c1", ownerEmb, 1f), new SpeakerPrototype("c2", ownerEmb, 1f)]);
        var dtBank = new SpeakerPrototypeBank(ownerEmb, [new SpeakerPrototype("d1", ownerEmb, 1f), new SpeakerPrototype("d2", ownerEmb, 1f)]);
        var variant = new SpeakerProfileVariant(
            "v1",
            descriptor.FrontendFingerprint,
            descriptor.TapId,
            DateTimeOffset.UtcNow,
            new Dictionary<SpeakerPurposeBank, SpeakerPrototypeBank>
            {
                [SpeakerPurposeBank.CleanNearEnd] = cleanBank,
                [SpeakerPurposeBank.DoubleTalkNearEnd] = dtBank,
            },
            SpeakerProfileQuality.Empty);

        using var verifier = new SpeakerVerifier(
            speakerService,
            policy,
            [new EnrolledSpeakerRecord(new AssistantUserProfile("owner", "Owner"), variant)],
            descriptor,
            NullLogger.Instance,
            TimeProvider.System);
        Assert.True(verifier.TryGetConditioningEmbedding("owner", out ReadOnlyMemory<float> conditioningEmbedding));
        Assert.Equal(4, conditioningEmbedding.Length);

        verifier.Start();
        try
        {
            verifier.SetPlaybackActive(true);
            const int totalSamples = 8000;
            const int hop = 320;
            float[] distortedAfterAec = CreateTone(totalSamples, amplitude: 0.11f, frequencyHz: 420f);
            float[] cleanLinearResidual = CreateTone(totalSamples, amplitude: 0.50f, frequencyHz: 420f);
            float[] renderTone = CreateTone(totalSamples, amplitude: 0.15f, frequencyHz: 250f);

            for (int off = 0; off < totalSamples; off += hop)
            {
                int len = Math.Min(hop, totalSamples - off);
                long seq = off / hop + 1;
                verifier.ObserveLinearAecAudio(1, off, off + len, cleanLinearResidual.AsSpan(off, len), isConverged: true);
                verifier.ObserveNearEndQuality(new ResolvedNearEndQuality(1, off, off + len, 0.95f, IsNearEndSpeech: true, IsEchoLike: false));
                var captureFrame = new IdentityCaptureFrame(
                    new CaptureRange(1, seq, seq, off, off + len, seq),
                    SampleRate,
                    1,
                    distortedAfterAec.AsMemory(off, len),
                    HasDiscontinuity: false,
                    descriptor.FrontendFingerprint,
                    RenderAudio: renderTone.AsMemory(off, len),
                    RenderRms: 0.10f);
                verifier.OnIdentityCapture(in captureFrame);
            }

            SpeakerVerificationResult dtResult = await verifier.WaitForDecisionAsync(
                new SpeakerEvidenceQuery(
                    SpeakerVerificationPurpose.BargeInCommand,
                    1,
                    0,
                    totalSamples,
                    InputComplete: true,
                    CandidateId: verifier.NewCandidateId()),
                TimeSpan.FromSeconds(2));
            Assert.Equal(SpeakerVerificationStatus.Match, dtResult.Status);
            Assert.True(speakerService.DualBatch2CallCount >= 1);

            verifier.SetPlaybackActive(false);
            var stCapture = new IdentityCaptureFrame(
                new CaptureRange(1, 2, 2, totalSamples, totalSamples * 2, 0),
                SampleRate,
                1,
                distortedAfterAec,
                HasDiscontinuity: false,
                descriptor.FrontendFingerprint);
            verifier.OnIdentityCapture(in stCapture);
            SpeakerVerificationResult stResult = await verifier.WaitForDecisionAsync(
                new SpeakerEvidenceQuery(
                    SpeakerVerificationPurpose.SingleTalk,
                    1,
                    totalSamples,
                    totalSamples * 2,
                    InputComplete: true,
                    CandidateId: verifier.NewCandidateId()),
                TimeSpan.FromSeconds(2));
            Assert.Equal(SpeakerVerificationStatus.Mismatch, stResult.Status);
        }
        finally
        {
            await verifier.StopAsync();
        }
    }

    [Fact]
    public async Task SpeakerVerifier_WaitForDecision_WakesOnAudioThreshold_HonorsInjectedClock_AndHandlesShort360msUtterance()
    {
        // 1. Wakes on audio threshold & handles 360ms short command.
        using var service = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4, threshold: 0.65f);
        service.SetCaptureEmbedding([1f, 0f, 0f, 0f]);
        var options = new VoiceAssistantSpeakerOptions { MinSpeechDuration = TimeSpan.FromMilliseconds(500) };
        var tuning = new SpeakerTuning { EarlyExitMinSpeechMs = 280 };
        SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(service, options, SampleRate, 1, new SpeakerPurposeSet(false, false, true), tuning: tuning);
        IdentityCaptureDescriptor descriptor = CreateDescriptor();
        SpeakerProfileVariant variant = CreateVariant(descriptor);

        using var verifier = new SpeakerVerifier(
            service,
            policy,
            [new EnrolledSpeakerRecord(new AssistantUserProfile("owner", "Owner"), variant)],
            descriptor,
            NullLogger.Instance,
            TimeProvider.System);
        verifier.Start();
        try
        {
            Task signalBeforeAudio = verifier.EvidenceChanged;
            float[] frame10ms = CreateSpeechSamples(160, 0.25f);
            for (int i = 0; i < 6; i++)
                verifier.OnIdentityCapture(CreateFrame(1, i * 160L, frame10ms, descriptor.FrontendFingerprint));
            Assert.False(signalBeforeAudio.IsCompleted);

            var shortQuery = new SpeakerEvidenceQuery(
                SpeakerVerificationPurpose.SingleTalk,
                1,
                0,
                5760,
                InputComplete: true,
                CandidateId: verifier.NewCandidateId());
            Task<SpeakerVerificationResult> waitTask = verifier.WaitForDecisionAsync(shortQuery, TimeSpan.FromSeconds(2));
            Assert.False(waitTask.IsCompleted);

            for (int i = 6; i < 36; i++)
                verifier.OnIdentityCapture(CreateFrame(1, i * 160L, frame10ms, descriptor.FrontendFingerprint));

            SpeakerVerificationResult result = await waitTask.WaitAsync(TimeSpan.FromSeconds(2));
            Assert.Equal(SpeakerVerificationStatus.Match, result.Status);
            Assert.True(service.ChunkCallCount >= 1);
        }
        finally
        {
            await verifier.StopAsync();
        }

        // 2. WaitForDecisionAsync honors injected TimeProvider (virtual 10s timeout fires immediately on Advance).
        var clock = new SteppingTimeProvider();
        using var timedVerifier = new SpeakerVerifier(
            service,
            policy,
            [new EnrolledSpeakerRecord(new AssistantUserProfile("owner", "Owner"), variant)],
            descriptor,
            NullLogger.Instance,
            clock);
        timedVerifier.Start();
        try
        {
            float[] partial = CreateSpeechSamples(1600, 0.25f);
            timedVerifier.OnIdentityCapture(CreateFrame(1, 0, partial, descriptor.FrontendFingerprint));
            var query = new SpeakerEvidenceQuery(
                SpeakerVerificationPurpose.SingleTalk,
                1,
                0,
                8000,
                InputComplete: false,
                CandidateId: timedVerifier.NewCandidateId());
            Task<SpeakerVerificationResult> waitTask = timedVerifier.WaitForDecisionAsync(query, TimeSpan.FromSeconds(10));
            await clock.WaitForPendingTimerAsync();
            Assert.False(waitTask.IsCompleted);

            await clock.AdvanceUntilCompletedAsync(waitTask, TimeSpan.FromSeconds(5), maxSteps: 6);
            SpeakerVerificationResult result = await waitTask.WaitAsync(TimeSpan.FromSeconds(2));
            Assert.Equal(SpeakerVerificationStatus.Unavailable, result.Status);
            Assert.Equal(SpeakerVerificationReason.InferenceTimeout, result.Reason);
        }
        finally
        {
            await timedVerifier.StopAsync();
        }
    }

    [Fact]
    public async Task SpeakerVerifier_EvaluateIncompleteInput_DoesNotFlushPartialChunks()
    {
        using var encoder = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4, chunkSamples: 1920, stepSamples: 320);
        encoder.SetCaptureEmbedding(OwnerBase);
        IdentityCaptureDescriptor descriptor = CreateDescriptor();
        var options = new VoiceAssistantSpeakerOptions { MinSpeechDuration = TimeSpan.FromMilliseconds(400), Thresholds = new(1.6f) };
        SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(encoder, options, SampleRate, 1, new SpeakerPurposeSet(false, false, true));
        SpeakerProfileVariant variant = CreateVariant(descriptor);

        using var verifier = new SpeakerVerifier(
            encoder,
            policy,
            [new EnrolledSpeakerRecord(new AssistantUserProfile("owner", "Owner"), variant)],
            descriptor,
            NullLogger.Instance,
            TimeProvider.System);
        verifier.Start();
        try
        {
            SpeakerCandidateId candidateId = verifier.NewCandidateId();
            float[] hop = CreateTone(320, 0.25f, 440f);
            for (int i = 0; i < 3; i++)
            {
                verifier.OnIdentityCapture(CreateFrame(1, i * 320L, hop, descriptor.FrontendFingerprint));
                var query = new SpeakerEvidenceQuery(
                    SpeakerVerificationPurpose.SingleTalk,
                    1,
                    0,
                    (i + 1) * 320L,
                    InputComplete: false,
                    CandidateId: candidateId);
                Assert.Equal(SpeakerVerificationStatus.Pending, verifier.Evaluate(in query).Status);
            }

            Assert.False(verifier.HasPendingBackgroundWork);
            Assert.Equal(0, encoder.ChunkCallCount);

            var finalQuery = new SpeakerEvidenceQuery(SpeakerVerificationPurpose.SingleTalk, 1, 0, 960L, InputComplete: true, CandidateId: candidateId);
            SpeakerVerificationResult finalResult = await verifier.WaitForDecisionAsync(finalQuery, TimeSpan.FromSeconds(2));
            Assert.Equal(1, encoder.ChunkCallCount);
            Assert.Equal(SpeakerVerificationStatus.InsufficientEvidence, finalResult.Status);
            Assert.Equal(SpeakerVerificationReason.InsufficientSpeech, finalResult.Reason);
        }
        finally
        {
            await verifier.StopAsync();
        }
    }

    [Theory]
    [InlineData(0.10f, false, 0.0f, true)]
    [InlineData(0.001f, false, 0.0f, false)]
    [InlineData(0.10f, true, 0.20f, true)]
    [InlineData(0.10f, true, 0.90f, false)]
    public void NearEndQualityRing_RenderActiveAndDtdResolution_AppliesFailClosedEchoMask(
        float renderRms,
        bool recordDtd,
        float nearEndProb,
        bool expectedEchoMasked)
    {
        var ring = new NearEndQualityRing(capacitySamples: 10240, frameSamples: 160);
        ring.StampRender(streamEpoch: 1, startSample: 0, endSampleExclusive: 320, renderRms: renderRms);
        if (recordDtd)
        {
            var quality = new ResolvedNearEndQuality(1, 0, 320, nearEndProb, IsNearEndSpeech: nearEndProb >= 0.55f, IsEchoLike: nearEndProb < 0.35f);
            ring.RecordNearEndQuality(in quality, hasStream: true, currentEpoch: 1, retainedStart: 0);
        }

        Assert.True(ring.TryGetFrameMeta(streamEpoch: 1, sample: 0, out NearEndQualityRing.FrameMeta meta));
        Assert.Equal(expectedEchoMasked, NearEndQualityRing.IsEchoMasked(in meta, minNearEndProbability: 0.50f, renderActiveRms: 0.01f));
    }

    [Fact]
    public async Task RenderAwareDetector_48kHzStereoInput_EnqueuesLinearAecHopsAndLaneMapsContiguously()
    {
        const uint sampleRate = 48000;
        const uint channels = 2;
        const uint framesPerHop = 960;
        const int sourceSamplesPerHop = (int)(framesPerHop * channels);

        using var dtd = new DeterministicDtdService(nearEnd: false, probability: 0.05f) { SkipFirstFrame = false };
        var bargeInTuning = new BargeInTuning { EnableLinearAecFrontend = true, EnableLinearAecForSpeakerVerification = true };
        using var detector = new RenderAwarePlaybackBargeInDetector(
            new VoiceAssistantBargeInOptions(),
            dtd,
            TimeProvider.System,
            enableLinearAecForSpeaker: true,
            tuning: bargeInTuning);

        using var encoder = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
        SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(
            encoder,
            new VoiceAssistantSpeakerOptions(),
            SampleRate,
            1,
            new SpeakerPurposeSet(false, true, false));
        var competitorBank = new SpeakerCompetitorBank(maxPrototypes: 4);
        var diagnostics = new SpeakerVerificationDiagnostics(NullLogger.Instance, TimeProvider.System);
        using var lane = new StreamingSpeakerLane(encoder, policy, competitorBank, diagnostics, TimeProvider.System, NullLogger.Instance);
        lane.Start();
        lane.PlaybackActive = true;

        try
        {
            float[] renderStream = GenerateLcg(sourceSamplesPerHop * 65, 9001UL, 0.25f);
            var micStream = new float[renderStream.Length];
            for (int i = 288; i < micStream.Length; i++)
                micStream[i] = 0.55f * renderStream[i - 288];

            var hopScratch = new float[320];
            int totalHops = 0;
            int convergedHops = 0;
            int unconvergedHops = 0;
            long lastEnd = -1;

            float[] primaryHop = CreateTone(320, 0.25f, 440f);
            for (int h = 0; h < 65; h++)
            {
                var primaryFrame = new IdentityCaptureFrame(
                    new CaptureRange(1, h + 1, h + 1, h * 320L, (h + 1) * 320L, h + 1),
                    SampleRate,
                    1,
                    primaryHop,
                    HasDiscontinuity: false,
                    "fp-48k",
                    ReadOnlyMemory<float>.Empty,
                    0.1f);
                lane.AppendPrimaryFrame(in primaryFrame, out _, out _, out _);

                long start = (long)h * sourceSamplesPerHop;
                long ticks = (h + 1) * TimeSpan.TicksPerMillisecond * 20;
                var frame = new DuplexAudioFrame(
                    h + 1,
                    ticks,
                    sampleRate,
                    channels,
                    framesPerHop,
                    CaptureProcessed: true,
                    renderStream.AsMemory(h * sourceSamplesPerHop, sourceSamplesPerHop),
                    micStream.AsMemory(h * sourceSamplesPerHop, sourceSamplesPerHop),
                    micStream.AsMemory(h * sourceSamplesPerHop, sourceSamplesPerHop),
                    micStream.AsMemory(h * sourceSamplesPerHop, sourceSamplesPerHop),
                    StreamEpoch: 1,
                    StartSample: start);
                detector.Push(
                    in frame,
                    new RenderDelayHint(3, ticks, IsStable: true),
                    decisionEnabled: true,
                    echoLearningEnabled: true,
                    qualityObservationEnabled: true);

                while (detector.TryDequeueLinearAecHop(hopScratch, out long epoch, out long hopStart, out long hopEnd, out bool isConverged))
                {
                    totalHops++;
                    Assert.Equal(1L, epoch);
                    Assert.Equal(sourceSamplesPerHop, hopEnd - hopStart);
                    if (lastEnd >= 0)
                        Assert.Equal(lastEnd, hopStart);
                    lastEnd = hopEnd;
                    if (isConverged)
                        convergedHops++;
                    else
                        unconvergedHops++;
                    lane.RecordLinearAecAudio(epoch, hopStart, hopEnd, hopScratch, isConverged);
                }
            }

            Assert.True(totalHops >= 60);
            Assert.True(unconvergedHops > 0);
            Assert.True(convergedHops > 0);
            Assert.True(detector.GetSnapshot().LinearAecMainActive);
            StreamingSpeakerLane.Bounds bounds = lane.GetBounds();
            Assert.True(bounds.HasLinearStream);
            Assert.Equal(1L, bounds.StreamEpoch);
        }
        finally
        {
            await lane.StopAsync();
        }
    }

    private static async Task WaitUntilIdleAsync(SpeakerVerifier verifier)
    {
        DateTime deadline = DateTime.UtcNow.AddSeconds(2);
        while (verifier.HasPendingBackgroundWork)
        {
            Assert.True(DateTime.UtcNow < deadline, "Timed out waiting for streaming speaker lane to drain.");
            await Task.Delay(5);
        }
    }

    private static SpeakerPrototypeBank CreateOwnerBank()
        => new(OwnerBase, [new SpeakerPrototype("p1", OwnerProto1, 0.98f), new SpeakerPrototype("p2", OwnerProto2, 0.98f)]);

    private static SpeakerPrototypeBank CreateBank(float[] centroid)
    {
        float[] p1 = FakeSpeakerService.Normalize([centroid[0] + 0.05f, centroid[1] + 0.02f, centroid[2], centroid[3]]);
        float[] p2 = FakeSpeakerService.Normalize([centroid[0] + 0.05f, centroid[1] - 0.02f, centroid[2], centroid[3]]);
        return new SpeakerPrototypeBank(centroid, [new SpeakerPrototype("p1", p1, 0.98f), new SpeakerPrototype("p2", p2, 0.98f)]);
    }

    private static IdentityCaptureDescriptor CreateDescriptor()
        => IdentityCaptureDescriptor.Create(
            SampleRate,
            1,
            SampleFormat.Float32,
            highPassFilterEnabled: false,
            captureProcessorEnabled: false,
            captureProcessorId: null);

    private static SpeakerProfileVariant CreateVariant(IdentityCaptureDescriptor descriptor)
    {
        SpeakerPrototypeBank bank = CreateOwnerBank();
        var banks = new Dictionary<SpeakerPurposeBank, SpeakerPrototypeBank>
        {
            [SpeakerPurposeBank.CleanNearEnd] = bank,
            [SpeakerPurposeBank.DoubleTalkNearEnd] = bank,
        };
        return new SpeakerProfileVariant("v1", descriptor.FrontendFingerprint, descriptor.TapId, DateTimeOffset.UtcNow, banks, SpeakerProfileQuality.Empty);
    }

    private static EnrolledSpeakerRecord CreateEnrolledRecord(AssistantUserProfile user, IdentityCaptureDescriptor descriptor, float[] embedding)
    {
        SpeakerPrototypeBank bank = CreateBank(embedding);
        var banks = new Dictionary<SpeakerPurposeBank, SpeakerPrototypeBank>
        {
            [SpeakerPurposeBank.CleanNearEnd] = bank,
            [SpeakerPurposeBank.DoubleTalkNearEnd] = bank,
        };
        var variant = new SpeakerProfileVariant(
            "v1",
            descriptor.FrontendFingerprint,
            descriptor.TapId,
            DateTimeOffset.UtcNow,
            banks,
            SpeakerProfileQuality.Empty);
        return new EnrolledSpeakerRecord(user, variant);
    }

    private static float[] CreateSpeechSamples(int count, float amplitude)
    {
        var samples = new float[count];
        for (int i = 0; i < count; i++)
            samples[i] = amplitude * MathF.Sin(2f * MathF.PI * 300f * i / SampleRate);
        return samples;
    }

    private static float[] CreateTone(int count, float amplitude, float frequencyHz)
    {
        var samples = new float[count];
        for (int i = 0; i < count; i++)
            samples[i] = amplitude * MathF.Sin(2f * MathF.PI * frequencyHz * i / SampleRate);
        return samples;
    }

    private static float[] GenerateLcg(int count, ulong seed, float amplitude)
    {
        var data = new float[count];
        ulong state = seed;
        for (int i = 0; i < count; i++)
        {
            state = unchecked(state * 6364136223846793005UL + 1442695040888963407UL);
            float u = ((state >> 40) / (float)(1UL << 24)) * 2f - 1f;
            data[i] = u * amplitude;
        }

        return data;
    }

    [Fact]
    public void StreamingSpeakerLane_SecondCreateStateThrows_DisposesFirstStateWithoutLeak()
    {
        using var service = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4) { ThrowOnCreateStateCallNumber = 2 };
        var options = new VoiceAssistantSpeakerOptions();
        SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(service, options, SampleRate, 1, new SpeakerPurposeSet(false, true, false));
        var competitors = new SpeakerCompetitorBank(2, SampleRate, SampleRate / 2, 0.02f);
        var diagnostics = new SpeakerVerificationDiagnostics(NullLogger.Instance, new ManualTimeProvider());

        Assert.Throws<InvalidOperationException>(
            () => new StreamingSpeakerLane(service, policy, competitors, diagnostics, new ManualTimeProvider(), NullLogger.Instance));
        Assert.Equal(1, service.DisposedStateCount);
    }

    private static IdentityCaptureFrame CreateFrame(long streamEpoch, long startSample, float[] audio, string fingerprint, float renderRms = 0f)
        => new(
            new CaptureRange(streamEpoch, 1, 1, startSample, startSample + audio.Length, TimestampTicks: 1),
            SampleRate,
            1,
            audio,
            HasDiscontinuity: false,
            fingerprint,
            RenderRms: renderRms);

    private static string CreateTempDir(string prefix)
    {
        string path = Path.Combine(AppContext.BaseDirectory, "tmp-tests", $"vbx-{prefix}-{Guid.NewGuid():N}");
        Directory.CreateDirectory(path);
        return path;
    }

    private static void DeleteDirSafe(string path)
    {
        try
        {
            if (Directory.Exists(path))
                Directory.Delete(path, recursive: true);
        }
        catch
        {
        }
    }
}