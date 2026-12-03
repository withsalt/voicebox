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
