using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Composition.Configuration;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.Speaker.Controllers;
using VoiceBox.Assistant.Modules.Speaker.Diagnostics;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;
using VoiceBox.Assistant.Modules.Speaker.Profiles;
using VoiceBox.Assistant.Modules.Speaker.State;
using VoiceBox.Assistant.Modules.Speaker.Streaming;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Core.Services.AudioService.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class SpeakerScoringAndVerifierTests
{
    private static readonly float[] OwnerBase = FakeSpeakerService.Normalize([1f, 0f, 0f, 0f]);
    private static readonly float[] OwnerProto1 = FakeSpeakerService.Normalize([0.99f, 0.14f, 0f, 0f]);
    private static readonly float[] OwnerProto2 = FakeSpeakerService.Normalize([0.99f, -0.14f, 0f, 0f]);
    private static readonly float[] OwnerDoubleTalk = FakeSpeakerService.Normalize([0.70f, 0.71f, 0f, 0f]);
    private static readonly float[] OwnerWakeup = FakeSpeakerService.Normalize([0.70f, 0f, 0.71f, 0f]);
    private static readonly float[] TtsCompetitor = FakeSpeakerService.Normalize([0f, 0f, 1f, 0f]);
    private static readonly float[] Impostor = FakeSpeakerService.Normalize([0f, 0f, 0f, 1f]);

    [Fact]
    public void SpeakerScoringBackend_EchoDominanceHardRejectsAndDurationWeightsLlr()
    {
        SpeakerPrototypeBank bank = CreateOwnerBank();
        SpeakerDecisionPolicy.ScoringPolicy scoring = CreateDefaultScoringPolicy();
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
        using var service = new FakeSpeakerService(sampleRate: 16000, embeddingSize: 4);
        service.SetCaptureEmbedding([0.55f, 0f, 0.835f, 0f]);

        SpeakerCaptureDescriptor descriptor = CreateDescriptor();
        var options = new VoiceAssistantSpeakerOptions
        {
            MinSpeechDuration = TimeSpan.FromMilliseconds(400),
            Thresholds = new(1.60f),
        };
        var speakerTuning = new SpeakerTuning
        {
            HighConfidenceThreshold = 2.40f,
            IndeterminateScoreMargin = 0.40f,
        };

        SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(
            service,
            options,
            16000,
            1,
            new SpeakerPurposeSet(false, true, false),
            tuning: speakerTuning);
        SpeakerProfileVariant variant = CreateVariant(descriptor);

        using var verifier = new SpeakerVerifier(service, policy, [new EnrolledSpeakerRecord(new AssistantUserProfile("owner", "Owner"), variant)], descriptor, NullLogger.Instance);
        verifier.Start();
        try
        {
            float[] speech = CreateSpeechSamples(8000, amplitude: 0.25f);
            verifier.OnSpeakerCapture(CreateFrame(streamEpoch: 1, startSample: 0, speech, descriptor.FrontendFingerprint));

            var query = new SpeakerEvidenceQuery(SpeakerVerificationPurpose.BargeInCommand, 1, 0, 8000, InputComplete: true, CandidateId: verifier.NewCandidateId());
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
        using var service = new FakeSpeakerService(sampleRate: 16000, embeddingSize: 4);
        service.SetCaptureEmbedding(Impostor);

        SpeakerCaptureDescriptor descriptor = CreateDescriptor();
        var options = new VoiceAssistantSpeakerOptions
        {
            MinSpeechDuration = TimeSpan.FromMilliseconds(400),
            Thresholds = new(1.60f),
        };
        var speakerTuning = new SpeakerTuning { HighConfidenceThreshold = 2.40f };

        SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(
            service,
            options,
            16000,
            1,
            new SpeakerPurposeSet(false, false, true),
            tuning: speakerTuning);
        SpeakerProfileVariant variant = CreateVariant(descriptor);

        using var verifier = new SpeakerVerifier(service, policy, [new EnrolledSpeakerRecord(new AssistantUserProfile("owner", "Owner"), variant)], descriptor, NullLogger.Instance);
        verifier.Start();
        try
        {
            float[] speech = CreateSpeechSamples(9600, amplitude: 0.25f);
            verifier.OnSpeakerCapture(CreateFrame(streamEpoch: 1, startSample: 0, speech, descriptor.FrontendFingerprint));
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
        var timeline = new Modules.Wakeup.Models.WakeupPreRollTimeline(preRollSamples: 0, sampleRate: 16000, channels: 1, speakerLeadInMs: 100);
        var range = new CaptureRange(StreamEpoch: 1, 1, 1, StartSample: 1000, EndSampleExclusive: 9000, TimestampTicks: 1);
        timeline.SetOrigin(in range);
        timeline.AdvancePreRollFloor(captureEndSample: 9000);

        var wakeup = new Core.Services.WakeupService.Models.WakeupEventArgs("你好小智", 95, 50, 300, 100);
        long wakeStart = timeline.ComputeWakeStartCaptureSample(wakeup);
        long candidateStart = timeline.ComputeCandidateStartCaptureSample(wakeStart);

        Assert.True(wakeStart >= timeline.WakeDetectorStartCaptureSample);
        Assert.True(candidateStart >= timeline.WakeDetectorStartCaptureSample);
        Assert.True(candidateStart < 9000);
    }

    [Fact]
    public async Task SpeakerVerifier_SameEpochBackwardTimelineJump_InvalidatesPriorAndOldGeneration()
    {
        using var service = new FakeSpeakerService(sampleRate: 16000, embeddingSize: 4);
        service.SetCaptureEmbedding(OwnerBase);

        SpeakerCaptureDescriptor descriptor = CreateDescriptor();
        var options = new VoiceAssistantSpeakerOptions
        {
            MinSpeechDuration = TimeSpan.FromMilliseconds(400),
            Thresholds = new(1.60f),
        };
        var speakerTuning = new SpeakerTuning { HighConfidenceThreshold = 2.25f };

        SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(
            service,
            options,
            16000,
            1,
            new SpeakerPurposeSet(false, true, false),
            tuning: speakerTuning);
        SpeakerProfileVariant variant = CreateVariant(descriptor);

        using var verifier = new SpeakerVerifier(service, policy, [new EnrolledSpeakerRecord(new AssistantUserProfile("owner", "Owner"), variant)], descriptor, NullLogger.Instance);
        verifier.Start();
        try
        {
            float[] speech = CreateSpeechSamples(8000, amplitude: 0.25f);
            verifier.OnSpeakerCapture(CreateFrame(streamEpoch: 1, startSample: 0, speech, descriptor.FrontendFingerprint));

            var ownerQuery = new SpeakerEvidenceQuery(SpeakerVerificationPurpose.BargeInCommand, 1, 0, 8000, InputComplete: true, CandidateId: verifier.NewCandidateId());
            SpeakerVerificationResult firstResult = await verifier.WaitForDecisionAsync(ownerQuery, TimeSpan.FromSeconds(2));
            Assert.Equal(SpeakerVerificationStatus.Match, firstResult.Status);

            service.SetCaptureEmbedding(Impostor);
            verifier.OnSpeakerCapture(CreateFrame(streamEpoch: 1, startSample: 0, speech, descriptor.FrontendFingerprint));

            var impostorQuery = new SpeakerEvidenceQuery(SpeakerVerificationPurpose.BargeInCommand, 1, 0, 8000, InputComplete: true, CandidateId: verifier.NewCandidateId());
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
        using var service = new FakeSpeakerService(sampleRate: 16000, embeddingSize: 4);
        var options = new VoiceAssistantSpeakerOptions();
        SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(service, options, 16000, 1, new SpeakerPurposeSet(false, true, false));
        var competitors = new SpeakerCompetitorBank(maxPrototypes: 2, sampleRate: 16000, windowSamples: 8000, renderActiveRms: 0.02f);
        var diagnostics = new SpeakerVerificationDiagnostics(NullLogger.Instance);
        using var lane = new StreamingSpeakerLane(service, policy, competitors, diagnostics, NullLogger.Instance);
        lane.Start();
        try
        {
            float[] renderChunk = CreateSpeechSamples(8000, amplitude: 0.25f);

            competitors.ObserveRender(streamEpoch: 1, renderChunk, renderRms: float.NaN, playbackActive: true, lane);
            await Task.Delay(30);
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
        string tempDir = Path.Combine(AppContext.BaseDirectory, "tmp-tests", $"vbx-asnorm-test-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        string cohortPath = Path.Combine(tempDir, "cohort.bin");
        try
        {
            var rng = new Random(2026);
            var cohortVectors = new List<float[]>(24);
            for (int i = 0; i < 24; i++)
                cohortVectors.Add(FakeSpeakerService.Normalize([(float)(rng.NextDouble() * 2 - 1), (float)(rng.NextDouble() * 2 - 1), (float)(rng.NextDouble() * 2 - 1), (float)(rng.NextDouble() * 2 - 1)]));
            SpeakerAsNormCohort.SaveBinary(cohortPath, SpeakerAsNormCohort.CreateFromVectors("unit-cohort-24", digest, defaultTopK: 8, cohortVectors), useFloat16: true);

            using var service = new FakeSpeakerService(sampleRate: 16000, embeddingSize: 4)
            {
                ModelId = "voicebox_stream_sv_fl12m_v1",
                ModelDigest = digest,
                CohortPath = null,
            };
            SpeakerCaptureDescriptor descriptor = CreateDescriptor();
            SpeakerProfileVariant variant = CreateVariant(descriptor);
            EnrolledSpeakerRecord[] enrolled = [new EnrolledSpeakerRecord(new AssistantUserProfile("owner", "Owner"), variant)];

            var options = new VoiceAssistantSpeakerOptions { AsNormCohortPath = cohortPath };
            SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(service, options, 16000, 1, new SpeakerPurposeSet(false, false, true));

            service.ModelDigest = "0000000000000000000000000000000000000000000000000000000000000000";
            Assert.Throws<InvalidOperationException>(() => new SpeakerVerifier(service, policy, enrolled, descriptor, NullLogger.Instance));

            service.ModelDigest = digest;
            VoiceAssistantSpeakerOptions missingOptions = VoiceAssistantOptionsCloner.Clone(options);
            missingOptions.AsNormCohortPath = Path.Combine(tempDir, "does-not-exist.bin");
            Assert.Throws<InvalidOperationException>(() => new SpeakerVerifier(
                service,
                SpeakerDecisionPolicy.Create(service, missingOptions, 16000, 1, new SpeakerPurposeSet(false, false, true)),
                enrolled,
                descriptor,
                NullLogger.Instance));

            VoiceAssistantSpeakerOptions noCohortOptions = VoiceAssistantOptionsCloner.Clone(options);
            noCohortOptions.AsNormCohortPath = null;
            Assert.Throws<InvalidOperationException>(() => new SpeakerVerifier(
                service,
                SpeakerDecisionPolicy.Create(service, noCohortOptions, 16000, 1, new SpeakerPurposeSet(false, false, true)),
                enrolled,
                descriptor,
                NullLogger.Instance));

            var highMinStdTuning = new SpeakerTuning { AsNormMinStd = 0.99f };
            Assert.Throws<InvalidOperationException>(() => new SpeakerVerifier(
                service,
                SpeakerDecisionPolicy.Create(service, options, 16000, 1, new SpeakerPurposeSet(false, false, true), tuning: highMinStdTuning),
                enrolled,
                descriptor,
                NullLogger.Instance));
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
        SpeakerDecisionPolicy.ScoringPolicy scoring = CreateDefaultScoringPolicy();
        SpeakerAsNormCohort cohort = TestSpeakerCohort.GetOrCreate(4);
        Assert.True(cohort.TryComputeBankStats(bank, 0, scoring.AsNormMinStd, out SpeakerAsNormCohort.BankStats? bankStats));

        var badStats = new SpeakerAsNormCohort.Stats(0.1f, 0.2f, "other-cohort-version");
        SpeakerWindowScore invalidScore = SpeakerScorer.Score(OwnerBase, in badStats, bank, bankStats!, cohort, -2.0f, 0.40f, scoring, null, 0.5f, float.NaN, false);
        Assert.False(invalidScore.IsFinite);
        Assert.False(invalidScore.IsMatch(-2.0f));
        Assert.False(invalidScore.IsRejected(1.60f, 0.40f));
    }

    [Fact]
    public void SpeakerScoringBackend_HighTtsDampingZero_StillAppliesUnrescuedPenalty()
    {
        SpeakerPrototypeBank bank = CreateOwnerBank();
        SpeakerDecisionPolicy.ScoringPolicy scoring = CreateDefaultScoringPolicy();
        SpeakerAsNormCohort cohort = TestSpeakerCohort.GetOrCreate(4);
        Assert.True(cohort.TryComputeBankStats(bank, 0, scoring.AsNormMinStd, out SpeakerAsNormCohort.BankStats? bankStats));

        float[] corrCompetitor = FakeSpeakerService.Normalize([0.60f, 0f, 0.80f, 0f]);
        var competitors = new SpeakerCompetitorBank(maxPrototypes: 4);
        competitors.ObservePrototype(corrCompetitor);
        float[] testVec = FakeSpeakerService.Normalize([0.84f, 0f, 0.5426f, 0f]);
        Assert.True(cohort.TryComputeStats(testVec, 0, scoring.AsNormMinStd, out SpeakerAsNormCohort.Stats testStats));

        SpeakerWindowScore withoutCompetitor = SpeakerScorer.Score(testVec, in testStats, bank, bankStats!, cohort, 1.00f, 0.40f, scoring, null, 0.5f, 0.8f, true);
        SpeakerWindowScore withCompetitor = SpeakerScorer.Score(testVec, in testStats, bank, bankStats!, cohort, 1.00f, 0.40f, scoring, competitors.Snapshot, 0.5f, 0.8f, true);

        Assert.False(withCompetitor.IsEchoDominated);
        Assert.True(withCompetitor.Reported < withoutCompetitor.Reported);
    }

    [Fact]
    public async Task SpeakerVerifier_RecentOwnerPrior_PausesDecayDuringPlaybackAndClearsOnImpostorMismatch()
    {
        using var service = new FakeSpeakerService(sampleRate: 16000, embeddingSize: 4);
        service.SetCaptureEmbedding(OwnerBase);

        SpeakerCaptureDescriptor descriptor = CreateDescriptor();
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
            16000,
            1,
            new SpeakerPurposeSet(false, true, true),
            tuning: speakerTuning);
        using var verifier = new SpeakerVerifier(service, policy, [new EnrolledSpeakerRecord(new AssistantUserProfile("owner", "Owner"), variant)], descriptor, NullLogger.Instance);
        verifier.Start();
        try
        {
            float[] speech = CreateSpeechSamples(8000, amplitude: 0.25f);
            verifier.OnSpeakerCapture(CreateFrame(1, 0, speech, descriptor.FrontendFingerprint));
            SpeakerVerificationResult firstResult = await verifier.WaitForDecisionAsync(
                new SpeakerEvidenceQuery(SpeakerVerificationPurpose.SingleTalk, 1, 0, 8000, InputComplete: true, CandidateId: verifier.NewCandidateId()),
                TimeSpan.FromSeconds(2));
            Assert.Equal(SpeakerVerificationStatus.Match, firstResult.Status);

            // 3s of active playback pauses prior decay.
            verifier.SetPlaybackActive(true);
            float[] playbackChunk = CreateSpeechSamples(8000, amplitude: 0.02f);
            for (int i = 1; i <= 6; i++)
                verifier.OnSpeakerCapture(CreateFrame(1, i * 8000L, playbackChunk, descriptor.FrontendFingerprint));
            verifier.SetPlaybackActive(false);

            service.SetCaptureEmbedding(borderlineVector);
            long shortStart = 7 * 8000L;
            verifier.OnSpeakerCapture(CreateFrame(1, shortStart, speech, descriptor.FrontendFingerprint));
            SpeakerVerificationResult shortResult = await verifier.WaitForDecisionAsync(
                new SpeakerEvidenceQuery(SpeakerVerificationPurpose.SingleTalk, 1, shortStart, shortStart + 8000, InputComplete: true, CandidateId: verifier.NewCandidateId()),
                TimeSpan.FromSeconds(2));
            Assert.Equal(SpeakerVerificationStatus.Match, shortResult.Status);

            // Explicit non-echo impostor clears prior immediately.
            service.SetCaptureEmbedding(Impostor);
            long impStart = 8 * 8000L;
            verifier.OnSpeakerCapture(CreateFrame(1, impStart, speech, descriptor.FrontendFingerprint));
            SpeakerVerificationResult impResult = await verifier.WaitForDecisionAsync(
                new SpeakerEvidenceQuery(SpeakerVerificationPurpose.SingleTalk, 1, impStart, impStart + 8000, InputComplete: true, CandidateId: verifier.NewCandidateId()),
                TimeSpan.FromSeconds(2));
            Assert.Equal(SpeakerVerificationStatus.Mismatch, impResult.Status);

            service.SetCaptureEmbedding(borderlineVector);
            long afterStart = 9 * 8000L;
            verifier.OnSpeakerCapture(CreateFrame(1, afterStart, speech, descriptor.FrontendFingerprint));
            SpeakerVerificationResult afterResult = await verifier.WaitForDecisionAsync(
                new SpeakerEvidenceQuery(SpeakerVerificationPurpose.SingleTalk, 1, afterStart, afterStart + 8000, InputComplete: true, CandidateId: verifier.NewCandidateId()),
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
        using var service = new FakeSpeakerService(sampleRate: 16000, embeddingSize: 4);
        SpeakerCaptureDescriptor descriptor = CreateDescriptor();

        var banks = new Dictionary<SpeakerPurposeBank, SpeakerPrototypeBank>
        {
            [SpeakerPurposeBank.CleanNearEnd] = CreateBank(OwnerBase),
            [SpeakerPurposeBank.DoubleTalkNearEnd] = CreateBank(OwnerDoubleTalk),
            [SpeakerPurposeBank.WakeupPhrase] = CreateBank(OwnerWakeup),
        };
        var variant = new SpeakerProfileVariant("v1", descriptor.FrontendFingerprint, descriptor.TapId, DateTimeOffset.UtcNow, banks, SpeakerProfileQuality.Empty);

        string tempPath = Path.Combine(AppContext.BaseDirectory, "tmp-tests", $"vbx-dualbank-{Guid.NewGuid():N}.json");
        try
        {
            var profile = new SpeakerProfile("owner", DateTimeOffset.UtcNow, SpeakerProfileStore.DescribeProvider(service), [variant]);
            await SpeakerProfileStore.SaveAsync(service, tempPath, profile);
            SpeakerProfile reloaded = SpeakerProfileStore.Load(service, tempPath, expectedSpeakerId: "owner");
            SpeakerProfileVariant reloadedVariant = SpeakerProfileStore.RequireVariant(reloaded, descriptor, [SpeakerPurposeBank.CleanNearEnd, SpeakerPurposeBank.DoubleTalkNearEnd], tempPath);
            Assert.True(reloadedVariant.TryGetBank(SpeakerPurposeBank.WakeupPhrase, out SpeakerPrototypeBank? reloadedWakeup));
            Assert.NotNull(reloadedWakeup);

            SpeakerAsNormCohort cohort = TestSpeakerCohort.GetOrCreate(4);
            Assert.True(cohort.TryComputeBankStats(banks[SpeakerPurposeBank.CleanNearEnd], 0, 1e-3f, out SpeakerAsNormCohort.BankStats? cleanStats));
            Assert.True(cohort.TryComputeBankStats(banks[SpeakerPurposeBank.DoubleTalkNearEnd], 0, 1e-3f, out SpeakerAsNormCohort.BankStats? dtStats));
            Assert.True(cohort.TryComputeBankStats(banks[SpeakerPurposeBank.WakeupPhrase], 0, 1e-3f, out SpeakerAsNormCohort.BankStats? wkStats));
            Assert.True(cohort.TryComputeStats(OwnerBase, 0, 1e-3f, out SpeakerAsNormCohort.Stats cleanTestStats));
            Assert.True(cohort.TryComputeStats(OwnerWakeup, 0, 1e-3f, out SpeakerAsNormCohort.Stats wkTestStats));
            float crossDtZ = SpeakerScorer.ScoreAsNorm(OwnerBase, banks[SpeakerPurposeBank.DoubleTalkNearEnd], dtStats!, in cleanTestStats, false, 1e-3f, out _).ConsensusZ;
            float selfCleanZ = SpeakerScorer.ScoreAsNorm(OwnerBase, banks[SpeakerPurposeBank.CleanNearEnd], cleanStats!, in cleanTestStats, false, 1e-3f, out _).ConsensusZ;
            float crossCleanZ = SpeakerScorer.ScoreAsNorm(OwnerWakeup, banks[SpeakerPurposeBank.CleanNearEnd], cleanStats!, in wkTestStats, false, 1e-3f, out _).ConsensusZ;
            float selfWakeupZ = SpeakerScorer.ScoreAsNorm(OwnerWakeup, banks[SpeakerPurposeBank.WakeupPhrase], wkStats!, in wkTestStats, false, 1e-3f, out _).ConsensusZ;
            float strictThreshold = 0.5f * (Math.Max(crossDtZ, crossCleanZ) + Math.Min(selfCleanZ, selfWakeupZ));

            var options = new VoiceAssistantSpeakerOptions
            {
                MinSpeechDuration = TimeSpan.FromMilliseconds(400),
                Thresholds = new(strictThreshold),
            };
            var speakerTuning = new SpeakerTuning { HighConfidenceThreshold = strictThreshold + 0.80f };

            SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(
                service,
                options,
                16000,
                1,
                new SpeakerPurposeSet(true, true, false),
                tuning: speakerTuning);
            using var verifier = new SpeakerVerifier(service, policy, [new EnrolledSpeakerRecord(new AssistantUserProfile("owner", "Owner"), reloadedVariant)], descriptor, NullLogger.Instance);
            verifier.Start();
            try
            {
                float[] speech = CreateSpeechSamples(8000, amplitude: 0.25f);

                service.SetCaptureEmbedding(OwnerBase);
                verifier.OnSpeakerCapture(CreateFrame(1, 0, speech, descriptor.FrontendFingerprint));
                SpeakerVerificationResult bargeInResult = await verifier.WaitForDecisionAsync(
                    new SpeakerEvidenceQuery(SpeakerVerificationPurpose.BargeInCommand, 1, 0, 8000, InputComplete: true, CandidateId: verifier.NewCandidateId()),
                    TimeSpan.FromSeconds(2));
                Assert.Equal(SpeakerVerificationStatus.Match, bargeInResult.Status);

                service.SetCaptureEmbedding(OwnerWakeup);
                verifier.OnSpeakerCapture(CreateFrame(1, 8000, speech, descriptor.FrontendFingerprint));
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
            try { File.Delete(tempPath); } catch { }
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
            corrupt[0] = (byte)'V'; corrupt[1] = (byte)'B'; corrupt[2] = (byte)'X'; corrupt[3] = (byte)'C';
            corrupt[4] = 1; corrupt[5] = 0;
            corrupt[6] = 1; corrupt[7] = 0;
            corrupt[8] = 0xFF; corrupt[9] = 0xFF; corrupt[10] = 0xFF; corrupt[11] = 0xFF;
            File.WriteAllBytes(tempPath, corrupt);

            Assert.False(SpeakerAsNormCohort.TryLoad(tempPath, 4, null, out SpeakerAsNormCohort? loaded, out string? error));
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
            try { File.Delete(tempPath); } catch { }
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

    private static SpeakerCaptureDescriptor CreateDescriptor()
        => SpeakerCaptureDescriptor.Create(16000, 1, SampleFormat.Float32, highPassFilterEnabled: false, captureProcessorEnabled: false, captureProcessorId: null);

    private static SpeakerProfileVariant CreateVariant(SpeakerCaptureDescriptor descriptor)
    {
        SpeakerPrototypeBank bank = CreateOwnerBank();
        var banks = new Dictionary<SpeakerPurposeBank, SpeakerPrototypeBank>
        {
            [SpeakerPurposeBank.CleanNearEnd] = bank,
            [SpeakerPurposeBank.DoubleTalkNearEnd] = bank,
        };
        return new SpeakerProfileVariant("v1", descriptor.FrontendFingerprint, descriptor.TapId, DateTimeOffset.UtcNow, banks, SpeakerProfileQuality.Empty);
    }

    private static SpeakerDecisionPolicy.ScoringPolicy CreateDefaultScoringPolicy()
        => SpeakerDecisionPolicy.ScoringPolicy.CreateDefault();

    private static float[] CreateSpeechSamples(int count, float amplitude)
    {
        var samples = new float[count];
        for (int i = 0; i < count; i++)
            samples[i] = amplitude * MathF.Sin(2f * MathF.PI * 300f * i / 16000f);
        return samples;
    }

    private static SpeakerCaptureFrame CreateFrame(long streamEpoch, long startSample, float[] audio, string fingerprint, float renderRms = 0f)
        => new(new CaptureRange(streamEpoch, 1, 1, startSample, startSample + audio.Length, TimestampTicks: 1), 16000, 1, audio, HasDiscontinuity: false, fingerprint, RenderRms: renderRms);
}
