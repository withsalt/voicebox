using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.Speaker.Buffering;
using VoiceBox.Assistant.Modules.Speaker.Controllers;
using VoiceBox.Assistant.Modules.Speaker.Evidence;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;
using VoiceBox.Assistant.Modules.Speaker.Profiles;
using VoiceBox.Assistant.Modules.Speaker.State;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Core.Services.AudioService.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class SpeakerPhase1OptimizationTests
{
    private static readonly float[] OwnerClean = FakeSpeakerService.Normalize([1f, 0f, 0f, 0f]);
    private static readonly float[] OwnerDoubleTalk = FakeSpeakerService.Normalize([0.70f, 0.71f, 0f, 0f]);
    private static readonly float[] OwnerWakeup = FakeSpeakerService.Normalize([0.70f, 0f, 0.71f, 0f]);
    private static readonly float[] EchoResidual = FakeSpeakerService.Normalize([0f, 0f, 0f, 1f]);
    private static readonly float[] DryRender = FakeSpeakerService.Normalize([0f, 0.40f, 0.9165f, 0f]);

    [Fact]
    public void SpeakerFeatureCache_ReusesCachedFramesAcrossOverlappingWindowsAndCalibratesChannelMean()
    {
        using var featureService = new FakeSpeakerFeatureService(sampleRate: 16000, embeddingSize: 4, windowSamples: 8000, hopSamples: 3200, featureDim: 8);
        var timeline = new SpeakerAudioTimelineBuffer(capacitySamples: 32000, sampleRate: 16000);
        float[] cleanSpeech = CreateSpeechSamples(11200, amplitude: 0.25f);
        Assert.True(timeline.Append(CreateFrame(streamEpoch: 1, startSample: 0, cleanSpeech, "fp", renderRms: 0f)));

        var cache = new SpeakerFeatureCache(featureService, timeline.Capacity);
        var buffer = new float[128 * featureService.FeatureDim];

        // First window [0, 8000): (8000 - 400) / 160 + 1 = 48 frames.
        Assert.True(cache.TryExtractContiguousFeatures(timeline, 1, 0, 8000, updateChannelMean: true, 0.01f, 0.02f, buffer, out int firstFrames, out _));
        Assert.Equal(48, firstFrames);
        Assert.Equal(48, featureService.ComputedFrameCount);
        Assert.Equal(48, cache.CalibratedChannelFrames);

        // Overlapping window [3200, 11200): 28 overlapped frames come from cache; only 20 new frames are computed.
        Assert.True(cache.TryExtractContiguousFeatures(timeline, 1, 3200, 11200, updateChannelMean: true, 0.01f, 0.02f, buffer, out int secondFrames, out _));
        Assert.Equal(48, secondFrames);
        Assert.Equal(68, featureService.ComputedFrameCount);
        Assert.Equal(68, cache.CalibratedChannelFrames);

        // Channel mean is calibrated (>= 20 clean frames) and scales shrinkage reference proportionally up to 100 frames.
        var channelMean = new float[featureService.FeatureDim];
        Assert.True(cache.TryGetChannelMean(channelMean, baseShrinkageReferenceFrames: 100f, out float effectiveShrinkage));
        Assert.Equal(68f, effectiveShrinkage, precision: 2);
        Assert.All(channelMean, static v => Assert.True(v > 0f));

        // Feature-space compaction selects only kept frames without recomputing already-cached frames.
        byte[] flags = new byte[70];
        for (int i = 0; i < 10; i++)
            flags[i] = SpeakerSpeechCompactor.FrameFlagKeep;
        for (int i = 30; i < 40; i++)
            flags[i] = SpeakerSpeechCompactor.FrameFlagKeep;
        Assert.True(cache.TryExtractCompactedFeatures(
            timeline,
            1,
            0,
            11200,
            flags,
            framesToSkip: 0,
            maxOutputFrames: 32,
            false,
            0.01f,
            0.02f,
            buffer,
            out int compactedFrames,
            out _));
        Assert.Equal(20, compactedFrames);
        Assert.Equal(68, featureService.ComputedFrameCount);

        // Same-epoch backward jump must invalidate cached FBank frames and channel mean so stale audio is never reused.
        float firstFeatureBeforeReset = buffer[0];
        float[] louderAudio = CreateSpeechSamples(8000, amplitude: 0.80f);
        Assert.True(timeline.Append(CreateFrame(streamEpoch: 1, startSample: 0, louderAudio, "fp", renderRms: 0f), out _, out _, out bool timelineReset));
        Assert.True(timelineReset);
        Assert.True(cache.TryExtractContiguousFeatures(timeline, 1, 0, 8000, updateChannelMean: true, 0.01f, 0.02f, buffer, out int afterResetFrames, out _));
        Assert.Equal(48, afterResetFrames);
        Assert.Equal(68 + 48, featureService.ComputedFrameCount);
        Assert.Equal(48, cache.CalibratedChannelFrames);
        Assert.True(buffer[0] > firstFeatureBeforeReset + 0.2f);
    }

    [Fact]
    public async Task SpeakerVerifier_FeatureService_UsesIncrementalFeatureExtractionAndShrinkageCmn()
    {
        using var featureService = new FakeSpeakerFeatureService(
            sampleRate: 16000,
            embeddingSize: 4,
            windowSamples: 4000,
            hopSamples: 1600,
            threshold: 0.65f,
            featureDim: 8);
        featureService.SetCaptureEmbedding(OwnerClean);

        SpeakerCaptureDescriptor descriptor = CreateDescriptor();
        var options = new VoiceAssistantSpeakerOptions();
        options.Confirmation.Enable = true;
        options.Confirmation.WindowCount = 2;
        options.Confirmation.RequiredMatches = 2;
        options.Confirmation.MinimumSpeechMs = 150;
        options.Confirmation.Threshold = 1.60f;
        options.Confirmation.HighConfidenceThreshold = 2.40f;
        options.Scoring.CmnShrinkageReferenceSeconds = 1.0f;

        SpeakerVerificationPolicy policy = SpeakerVerificationPolicy.Create(featureService, options, 16000, 1, new SpeakerPurposeSet(false, false, true));
        OwnerSpeakerProfileVariant variant = CreateVariant(descriptor, OwnerClean, OwnerClean);

        using var verifier = new SpeakerVerifier(featureService, policy, variant, descriptor, NullLogger.Instance);
        verifier.Start();
        try
        {
            float[] speech = CreateSpeechSamples(7200, amplitude: 0.25f);
            verifier.OnSpeakerCapture(CreateFrame(streamEpoch: 1, startSample: 0, speech, descriptor.FrontendFingerprint));

            var query = new SpeakerEvidenceQuery(
                SpeakerVerificationPurpose.SingleTalk,
                StreamEpoch: 1,
                CandidateStartSample: 0,
                CandidateEndSampleExclusive: 7200,
                InputComplete: true,
                CandidateId: verifier.NewCandidateId());

            SpeakerVerificationResult result = await verifier.WaitForDecisionAsync(query, TimeSpan.FromSeconds(2));
            Assert.Equal(SpeakerVerificationStatus.Match, result.Status);
            Assert.Equal(0, featureService.WaveformExtractCallCount);
            Assert.True(featureService.FeatureExtractCallCount >= 1);
            Assert.Equal(featureService.FeatureDim, featureService.LastChannelMeanLength);
            Assert.True(featureService.LastCmnShrinkageFrames > 0f);
        }
        finally
        {
            await verifier.StopAsync();
        }
    }

    [Fact]
    public void SpeakerDecisionPolicy_DoubleTalkLeadingEchoRecoveryAndPrematureMismatchGuard()
    {
        var policy = new SpeakerPurposePolicy(1.60f, 2.25f, 0.40f, 3, 2, 3200, TimeSpan.FromMilliseconds(500), 16000, AllowStrongUpstreamOneVote: true);
        var rangeA = new SpeakerSampleRange(0, 4000);
        var rangeB = new SpeakerSampleRange(2000, 6000);
        var rangeC = new SpeakerSampleRange(4000, 8000);
        var hiScore = new SpeakerWindowScore(2.86f, 3.05f, 2.95f, 2.95f, 3.0f, 0.10f, 3.00f, IsEchoDominated: false);
        var matchScore = new SpeakerWindowScore(1.82f, 2.00f, 1.92f, 1.92f, 1.4f, 0.15f, 1.98f, IsEchoDominated: false);
        var rejectScore = new SpeakerWindowScore(-1.30f, -1.10f, -1.20f, -1.20f, -2.0f, 0.20f, -1.25f, IsEchoDominated: false);

        var progress = new SpeakerCandidateProgress(
            false,
            false,
            4000,
            true,
            2,
            3,
            8000,
            false,
            StrongUpstreamEvidence: true,
            false,
            SpeakerSampleRange.Empty,
            4000);

        // 1. Leading echo window (HasEchoDominatedEvidence = true), followed by a clean high-confidence window (LatestScoredEchoDominated = false).
        var leadingEchoThenHi = new SpeakerEvidenceSummary(
            MatchedWindows: 1,
            RejectedWindows: 1,
            AmbiguousWindows: 0,
            MissingWindows: 0,
            IneligibleWindows: 0,
            FailedWindows: 0,
            HasBestScore: true,
            BestWindowScore: hiScore,
            HasLatestScoredWindow: true,
            LatestScoredMatched: true,
            LatestScoredHighConfidence: true,
            LatestScoredRange: rangeB,
            FirstMatchedRange: rangeB,
            LatestMatchedRange: rangeB,
            FirstRejectedRange: rangeA,
            LatestRejectedRange: rangeA,
            NextMissingWindow: SpeakerSampleRange.Empty,
            LatestFailureReason: SpeakerVerificationReason.None,
            LatestEvaluatedWindowStartSample: 2000,
            HasEchoDominatedEvidence: true,
            LatestScoredEchoDominated: false);
        SpeakerEvaluationDecision hiDecision = SpeakerDecisionPolicy.Decide(
            in progress,
            in leadingEchoThenHi,
            policy,
            SpeakerPurposeCompletionMode.SlidingRealtime);
        Assert.Equal(SpeakerVerificationStatus.Match, hiDecision.Status);
        Assert.Equal(SpeakerVerificationReason.HighConfidenceMatch, hiDecision.Reason);

        // 2. Leading echo window + clean echo-masked CompactedNearEnd match with StrongUpstreamEvidence -> StrongUpstreamMatch.
        var compactedMatch = new SpeakerCompactedObservation(
            SpeakerCompactedObservationState.Scored,
            rangeB,
            SpeakerInferenceMode.CompactedNearEnd,
            4000,
            matchScore,
            IsMatch: true,
            IsHighConfidence: false,
            IsRejected: false,
            SpeakerVerificationReason.None,
            HasEchoMasking: true);
        var leadingEchoWithCompacted = leadingEchoThenHi with
        {
            MatchedWindows = 0,
            BestWindowScore = matchScore,
            LatestScoredMatched = false,
            LatestScoredHighConfidence = false,
            Compacted = compactedMatch,
        };
        SpeakerEvaluationDecision strongDecision = SpeakerDecisionPolicy.Decide(
            in progress,
            in leadingEchoWithCompacted,
            policy,
            SpeakerPurposeCompletionMode.SlidingRealtime);
        Assert.Equal(SpeakerVerificationStatus.Match, strongDecision.Status);
        Assert.Equal(SpeakerVerificationReason.StrongUpstreamMatch, strongDecision.Reason);

        // 3. Two clean matched windows after a leading echo window -> MajorityMatch.
        var leadingEchoThenMajority = leadingEchoThenHi with
        {
            MatchedWindows = 2,
            BestWindowScore = matchScore,
            LatestScoredHighConfidence = false,
            FirstMatchedRange = rangeB,
            LatestMatchedRange = rangeC,
            LatestScoredRange = rangeC,
        };
        var noStrongProgress = progress with { StrongUpstreamEvidence = false };
        SpeakerEvaluationDecision majDecision = SpeakerDecisionPolicy.Decide(
            in noStrongProgress,
            in leadingEchoThenMajority,
            policy,
            SpeakerPurposeCompletionMode.SlidingRealtime);
        Assert.Equal(SpeakerVerificationStatus.Match, majDecision.Status);
        Assert.Equal(SpeakerVerificationReason.MajorityMatch, majDecision.Reason);

        // 4. Premature MajorityMismatch is guarded while SpeechSufficient is false and candidate is not exhausted.
        var insufficientSpeechProgress = noStrongProgress with { SpeechSufficient = false, SpeechSamples = 1600 };
        var twoRejects = new SpeakerEvidenceSummary(
            0, 2, 0, 0, 0, 0, true, rejectScore, true, false, false, rangeB,
            SpeakerSampleRange.Empty, SpeakerSampleRange.Empty, rangeA, rangeB,
            SpeakerSampleRange.Empty, SpeakerVerificationReason.None, 2000);
        SpeakerEvaluationDecision waitDecision = SpeakerDecisionPolicy.Decide(
            in insufficientSpeechProgress,
            in twoRejects,
            policy,
            SpeakerPurposeCompletionMode.SlidingRealtime);
        Assert.Equal(SpeakerEvaluationDecisionKind.WaitForAudio, waitDecision.Kind);
        Assert.Equal(SpeakerVerificationStatus.Pending, waitDecision.Status);

        // 5. Non-echo impostor rejection (HasEchoDominatedEvidence = false, RejectedWindows = 1) must NOT be bypassed by HighConfidenceMatch.
        var nonEchoRejectThenHi = leadingEchoThenHi with { HasEchoDominatedEvidence = false };
        SpeakerEvaluationDecision blockedHc = SpeakerDecisionPolicy.Decide(
            in noStrongProgress,
            in nonEchoRejectThenHi,
            policy,
            SpeakerPurposeCompletionMode.SlidingRealtime);
        Assert.NotEqual(SpeakerVerificationStatus.Match, blockedHc.Status);
    }

    [Fact]
    public async Task RecentOwnerMatchState_PausesDecayDuringPlaybackAndClearsOnImpostorMismatch()
    {
        using var service = new FakeSpeakerService(sampleRate: 16000, embeddingSize: 4, windowSamples: 4000, hopSamples: 2000, threshold: 0.65f);
        service.SetCaptureEmbedding(OwnerClean);

        SpeakerCaptureDescriptor descriptor = CreateDescriptor();
        OwnerSpeakerProfileVariant variant = CreateVariant(descriptor, OwnerClean, OwnerClean);
        float[] borderlineVector = FakeSpeakerService.Normalize([0.74f, 0.6726f, 0f, 0f]);
        SpeakerAsNormCohort cohort = TestSpeakerCohort.GetOrCreate(4);
        Assert.True(cohort.TryComputeBankStats(variant.Banks[SpeakerPurposeBank.CleanNearEnd], 0, 1e-3f, out SpeakerAsNormBankStats? cleanStats));
        Assert.True(cohort.TryComputeStats(borderlineVector, 0, 1e-3f, out SpeakerAsNormStats borderlineStats));
        float borderlineZ = SpeakerAsNormScorer.Score(borderlineVector, variant.Banks[SpeakerPurposeBank.CleanNearEnd], cleanStats!, in borderlineStats, false, 1e-3f).ConsensusZ;

        var options = new VoiceAssistantSpeakerOptions();
        options.Confirmation.Enable = true;
        options.Confirmation.WindowCount = 3;
        options.Confirmation.RequiredMatches = 2;
        options.Confirmation.MinimumSpeechMs = 150;
        options.Confirmation.Threshold = borderlineZ + 0.15f;
        options.Confirmation.HighConfidenceThreshold = borderlineZ + 1.00f;
        options.Confirmation.RecentOwnerPriorMs = 1000; // Short 1s prior window to test playback pause cleanly.
        options.Scoring.ShortUtterancePriorThresholdRelaxation = 0.40f;

        SpeakerVerificationPolicy policy = SpeakerVerificationPolicy.Create(service, options, 16000, 1, new SpeakerPurposeSet(false, true, true));

        using var verifier = new SpeakerVerifier(service, policy, variant, descriptor, NullLogger.Instance);
        verifier.Start();
        try
        {
            // Step 1: Clean owner match at [0, 4000) establishes recent owner prior.
            float[] speech = CreateSpeechSamples(4000, amplitude: 0.25f);
            verifier.OnSpeakerCapture(CreateFrame(streamEpoch: 1, startSample: 0, speech, descriptor.FrontendFingerprint));
            var firstQuery = new SpeakerEvidenceQuery(
                SpeakerVerificationPurpose.SingleTalk,
                StreamEpoch: 1,
                CandidateStartSample: 0,
                CandidateEndSampleExclusive: 4000,
                InputComplete: true,
                CandidateId: verifier.NewCandidateId());
            SpeakerVerificationResult firstResult = await verifier.WaitForDecisionAsync(firstQuery, TimeSpan.FromSeconds(2));
            Assert.Equal(SpeakerVerificationStatus.Match, firstResult.Status);

            // Step 2: 3 seconds of active TTS playback (3x longer than 1s RecentOwnerPriorMs) pauses prior decay.
            verifier.SetPlaybackActive(true);
            float[] playbackChunk = CreateSpeechSamples(4000, amplitude: 0.02f);
            for (int i = 1; i <= 12; i++)
                verifier.OnSpeakerCapture(CreateFrame(streamEpoch: 1, startSample: i * 4000L, playbackChunk, descriptor.FrontendFingerprint));
            verifier.SetPlaybackActive(false);

            // Step 3: Short owner utterance with borderline AS-Norm Z-score (< base threshold, >= relaxed by recent-owner prior).
            service.SetCaptureEmbedding(borderlineVector);
            long shortStart = 13 * 4000L;
            verifier.OnSpeakerCapture(CreateFrame(streamEpoch: 1, startSample: shortStart, speech, descriptor.FrontendFingerprint));
            var shortOwnerQuery = new SpeakerEvidenceQuery(
                SpeakerVerificationPurpose.SingleTalk,
                StreamEpoch: 1,
                CandidateStartSample: shortStart,
                CandidateEndSampleExclusive: shortStart + 4000,
                InputComplete: true,
                CandidateId: verifier.NewCandidateId());
            SpeakerVerificationResult shortResult = await verifier.WaitForDecisionAsync(shortOwnerQuery, TimeSpan.FromSeconds(2));
            Assert.Equal(SpeakerVerificationStatus.Match, shortResult.Status);
            Assert.True(shortResult.UsedRecentOwnerPrior);

            // Step 4: Explicit non-echo impostor mismatch must immediately invalidate the prior.
            service.SetCaptureEmbedding(EchoResidual);
            long impostorStart = 14 * 4000L;
            verifier.OnSpeakerCapture(CreateFrame(streamEpoch: 1, startSample: impostorStart, speech, descriptor.FrontendFingerprint));
            var impostorQuery = new SpeakerEvidenceQuery(
                SpeakerVerificationPurpose.SingleTalk,
                StreamEpoch: 1,
                CandidateStartSample: impostorStart,
                CandidateEndSampleExclusive: impostorStart + 4000,
                InputComplete: true,
                CandidateId: verifier.NewCandidateId());
            SpeakerVerificationResult impostorResult = await verifier.WaitForDecisionAsync(impostorQuery, TimeSpan.FromSeconds(2));
            Assert.Equal(SpeakerVerificationStatus.Mismatch, impostorResult.Status);

            // Step 5: Same borderline vector immediately afterwards can NO LONGER match because prior was cleared.
            service.SetCaptureEmbedding(borderlineVector);
            long afterImpostorStart = 15 * 4000L;
            verifier.OnSpeakerCapture(CreateFrame(streamEpoch: 1, startSample: afterImpostorStart, speech, descriptor.FrontendFingerprint));
            var afterImpostorQuery = new SpeakerEvidenceQuery(
                SpeakerVerificationPurpose.SingleTalk,
                StreamEpoch: 1,
                CandidateStartSample: afterImpostorStart,
                CandidateEndSampleExclusive: afterImpostorStart + 4000,
                InputComplete: true,
                CandidateId: verifier.NewCandidateId());
            SpeakerVerificationResult afterImpostorResult = await verifier.WaitForDecisionAsync(afterImpostorQuery, TimeSpan.FromSeconds(2));
            Assert.NotEqual(SpeakerVerificationStatus.Match, afterImpostorResult.Status);
            Assert.False(afterImpostorResult.UsedRecentOwnerPrior);
        }
        finally
        {
            await verifier.StopAsync();
        }
    }

    [Fact]
    public async Task SpeakerVerifier_DualBankScoringAndWakeupPhraseBankRoundTrip()
    {
        using var service = new FakeSpeakerService(sampleRate: 16000, embeddingSize: 4, windowSamples: 4000, hopSamples: 2000, threshold: 0.65f);
        SpeakerCaptureDescriptor descriptor = CreateDescriptor();

        // Build a variant with distinct CleanNearEnd, DoubleTalkNearEnd, and optional WakeupPhrase banks.
        var banks = new Dictionary<SpeakerPurposeBank, SpeakerPrototypeBank>
        {
            [SpeakerPurposeBank.CleanNearEnd] = CreateBank(OwnerClean),
            [SpeakerPurposeBank.DoubleTalkNearEnd] = CreateBank(OwnerDoubleTalk),
            [SpeakerPurposeBank.WakeupPhrase] = CreateBank(OwnerWakeup),
        };
        var variant = new OwnerSpeakerProfileVariant(
            "v1",
            descriptor.FrontendFingerprint,
            descriptor.TapId,
            DateTimeOffset.UtcNow,
            banks,
            OwnerSpeakerProfileQuality.Empty);

        // Verify SpeakerProfileStore round-trips WakeupPhrase JSON cleanly.
        string tempPath = Path.Combine(Path.GetTempPath(), $"vbx-phase1-profile-{Guid.NewGuid():N}.json");
        try
        {
            var profile = new OwnerSpeakerProfile(
                OwnerSpeakerProfile.OwnerSpeakerId,
                DateTimeOffset.UtcNow,
                SpeakerProfileStore.DescribeProvider(service),
                [variant]);
            await SpeakerProfileStore.SaveAsync(service, tempPath, profile);
            OwnerSpeakerProfile reloaded = SpeakerProfileStore.Load(service, tempPath);
            OwnerSpeakerProfileVariant reloadedVariant = SpeakerProfileStore.RequireVariant(
                reloaded,
                descriptor,
                [SpeakerPurposeBank.CleanNearEnd, SpeakerPurposeBank.DoubleTalkNearEnd],
                tempPath);
            Assert.True(reloadedVariant.TryGetBank(SpeakerPurposeBank.WakeupPhrase, out SpeakerPrototypeBank? reloadedWakeup));
            Assert.NotNull(reloadedWakeup);

            SpeakerAsNormCohort cohort = TestSpeakerCohort.GetOrCreate(4);
            Assert.True(cohort.TryComputeBankStats(banks[SpeakerPurposeBank.CleanNearEnd], 0, 1e-3f, out SpeakerAsNormBankStats? cleanStats));
            Assert.True(cohort.TryComputeBankStats(banks[SpeakerPurposeBank.DoubleTalkNearEnd], 0, 1e-3f, out SpeakerAsNormBankStats? dtStats));
            Assert.True(cohort.TryComputeBankStats(banks[SpeakerPurposeBank.WakeupPhrase], 0, 1e-3f, out SpeakerAsNormBankStats? wkStats));
            Assert.True(cohort.TryComputeStats(OwnerClean, 0, 1e-3f, out SpeakerAsNormStats ownerCleanTestStats));
            Assert.True(cohort.TryComputeStats(OwnerWakeup, 0, 1e-3f, out SpeakerAsNormStats ownerWakeupTestStats));
            float crossDtZ = SpeakerAsNormScorer.Score(OwnerClean, banks[SpeakerPurposeBank.DoubleTalkNearEnd], dtStats!, in ownerCleanTestStats, false, 1e-3f).ConsensusZ;
            float selfCleanZ = SpeakerAsNormScorer.Score(OwnerClean, banks[SpeakerPurposeBank.CleanNearEnd], cleanStats!, in ownerCleanTestStats, false, 1e-3f).ConsensusZ;
            float crossCleanZ = SpeakerAsNormScorer.Score(OwnerWakeup, banks[SpeakerPurposeBank.CleanNearEnd], cleanStats!, in ownerWakeupTestStats, false, 1e-3f).ConsensusZ;
            float selfWakeupZ = SpeakerAsNormScorer.Score(OwnerWakeup, banks[SpeakerPurposeBank.WakeupPhrase], wkStats!, in ownerWakeupTestStats, false, 1e-3f).ConsensusZ;
            float strictThreshold = 0.5f * (Math.Max(crossDtZ, crossCleanZ) + Math.Min(selfCleanZ, selfWakeupZ));
            Assert.True(strictThreshold > crossDtZ && strictThreshold > crossCleanZ);
            Assert.True(strictThreshold < selfCleanZ && strictThreshold < selfWakeupZ);

            var options = new VoiceAssistantSpeakerOptions();
            options.Confirmation.Enable = true;
            options.Confirmation.WindowCount = 1;
            options.Confirmation.RequiredMatches = 1;
            options.Confirmation.MinimumSpeechMs = 150;
            options.Confirmation.Threshold = strictThreshold;
            options.Confirmation.HighConfidenceThreshold = strictThreshold + 0.80f;

            SpeakerVerificationPolicy policy = SpeakerVerificationPolicy.Create(service, options, 16000, 1, new SpeakerPurposeSet(true, true, false));
            using var verifier = new SpeakerVerifier(service, policy, reloadedVariant, descriptor, NullLogger.Instance);
            verifier.Start();
            try
            {
                float[] speech = CreateSpeechSamples(4000, amplitude: 0.25f);

                // BargeInCommand matches against CleanNearEnd secondary bank in AS-Norm Z-score space even though DoubleTalkNearEnd misses the strict threshold.
                service.SetCaptureEmbedding(OwnerClean);
                verifier.OnSpeakerCapture(CreateFrame(streamEpoch: 1, startSample: 0, speech, descriptor.FrontendFingerprint));
                var bargeInQuery = new SpeakerEvidenceQuery(
                    SpeakerVerificationPurpose.BargeInCommand,
                    1,
                    0,
                    4000,
                    InputComplete: true,
                    CandidateId: verifier.NewCandidateId());
                SpeakerVerificationResult bargeInResult = await verifier.WaitForDecisionAsync(bargeInQuery, TimeSpan.FromSeconds(2));
                Assert.Equal(SpeakerVerificationStatus.Match, bargeInResult.Status);

                // Wakeup matches against optional WakeupPhrase bank in AS-Norm Z-score space even though CleanNearEnd misses the strict threshold.
                service.SetCaptureEmbedding(OwnerWakeup);
                verifier.OnSpeakerCapture(CreateFrame(streamEpoch: 1, startSample: 4000, speech, descriptor.FrontendFingerprint));
                SpeakerVerificationResult wakeupResult = await verifier.WaitForDecisionAsync(
                    new SpeakerEvidenceQuery(SpeakerVerificationPurpose.Wakeup, 1, 4000, 8000, InputComplete: true, CandidateId: verifier.NewCandidateId()),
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
    public async Task SpeakerVerifier_EchoCompetitorLearningAndPlaybackGatedPrefetch()
    {
        // 1. SpeakerCompetitorBank partitions acoustic-echo slots separately from dry-render slots.
        var bank = new SpeakerCompetitorBank(maxPrototypes: 4);
        Assert.True(bank.ObservePrototype(EchoResidual, isAcousticEcho: true));
        Assert.True(bank.ObservePrototype(DryRender, isAcousticEcho: false));
        Assert.True(bank.ObservePrototype([0f, 1f, 0f, 0f], isAcousticEcho: false));
        Assert.True(bank.ObservePrototype([0.6f, 0.8f, 0f, 0f], isAcousticEcho: false));
        // Dry render overflow evicts only old dry-render entries, never EchoResidual.
        Assert.Contains(bank.Snapshot.Prototypes, p => SpeakerEmbeddingMath.CosineSimilarity(p, EchoResidual) > 0.99f);

        // 2. End-to-end CompetitorEcho learning from timeline & playback-gated prefetch suppression.
        using var service = new FakeSpeakerService(sampleRate: 16000, embeddingSize: 4, windowSamples: 4000, hopSamples: 2000, threshold: 0.65f);
        service.SetCaptureEmbedding(EchoResidual);

        SpeakerCaptureDescriptor descriptor = CreateDescriptor();
        var options = new VoiceAssistantSpeakerOptions();
        options.Confirmation.Enable = true;
        options.Confirmation.WindowCount = 1;
        options.Confirmation.RequiredMatches = 1;
        options.Confirmation.MinimumSpeechMs = 150;

        SpeakerVerificationPolicy policy = SpeakerVerificationPolicy.Create(service, options, 16000, 1, new SpeakerPurposeSet(false, true, false));
        OwnerSpeakerProfileVariant variant = CreateVariant(descriptor, OwnerClean, OwnerClean);

        using var verifier = new SpeakerVerifier(service, policy, variant, descriptor, NullLogger.Instance);
        verifier.Start();
        try
        {
            verifier.SetPlaybackActive(true);

            // Feed 8000 samples (500ms) of residual echo during active playback WITHOUT DTD near-end speech.
            // Playback-gated prefetch must NOT schedule raw-window prefetch jobs on bare RMS.
            float[] echoAudio = CreateSpeechSamples(8000, amplitude: 0.20f);
            verifier.OnSpeakerCapture(CreateFrame(streamEpoch: 1, startSample: 0, echoAudio, descriptor.FrontendFingerprint, renderRms: 0.15f));
            await Task.Delay(80);
            Assert.Equal(0, service.ExtractCallCount);

            // Feed pure-echo DTD qualities covering 8000 samples (500ms) -> triggers CompetitorEcho learning into CompetitorBank!
            for (int f = 0; f < 25; f++)
            {
                verifier.ObserveNearEndQuality(new SpeakerNearEndFrameQuality(
                    StreamEpoch: 1,
                    StartSample: f * 320L,
                    EndSampleExclusive: (f + 1) * 320L,
                    NearEndProbability: 0.05f,
                    IsNearEndSpeech: false,
                    IsEchoLike: true));
            }

            DateTime deadline = DateTime.UtcNow.AddSeconds(2);
            while (true)
            {
                Task update = verifier.EvidenceChanged;
                if (verifier.Competitors.Snapshot.IsUsable)
                    break;
                TimeSpan remaining = deadline - DateTime.UtcNow;
                Assert.True(remaining > TimeSpan.Zero, "Expected CompetitorEcho job to populate competitor bank.");
                await update.WaitAsync(remaining);
            }

            Assert.Contains(verifier.Competitors.Snapshot.Prototypes, p => SpeakerEmbeddingMath.CosineSimilarity(p, EchoResidual) > 0.99f);

            // Now DTD reports near-end speech starting at 8000 -> playback prefetch gate opens without back-filling pre-onset echo windows.
            verifier.ObserveNearEndQuality(new SpeakerNearEndFrameQuality(1, 8000, 8320, 0.95f, IsNearEndSpeech: true, IsEchoLike: false));
            float[] nearEndAudio = CreateSpeechSamples(4000, amplitude: 0.25f);
            verifier.OnSpeakerCapture(CreateFrame(streamEpoch: 1, startSample: 8000, nearEndAudio, descriptor.FrontendFingerprint, renderRms: 0.15f));

            deadline = DateTime.UtcNow.AddSeconds(2);
            while (true)
            {
                Task update = verifier.EvidenceChanged;
                if (verifier.Cache.TryGet(1, 8000, 12000, out _))
                    break;
                TimeSpan remaining = deadline - DateTime.UtcNow;
                Assert.True(remaining > TimeSpan.Zero, "Expected DTD near-end speech to open playback prefetch.");
                await update.WaitAsync(remaining);
            }

            // Pre-onset echo window [4000, 8000) must NOT have been prefetched.
            Assert.False(verifier.Cache.TryGet(1, 4000, 8000, out _));
        }
        finally
        {
            await verifier.StopAsync();
        }
    }

    [Fact]
    public void SessionOwnerPrototypeBank_TetheredAdaptationCapsDriftAndResetsCleanly()
    {
        SpeakerAsNormCohort cohort = TestSpeakerCohort.GetOrCreate(4);
        var session = new SessionOwnerPrototypeBank(enabled: true, OwnerClean, cohort, topKOverride: 0, minStd: 1e-3f);
        Assert.Null(session.TetheredCentroid);

        // Even after repeated observations shifted slightly off OwnerClean, tethered centroid stays anchored (>= 0.90 to enrolled).
        float[] drifted = FakeSpeakerService.Normalize([0.85f, 0.5268f, 0f, 0f]);
        for (int i = 0; i < 10; i++)
            session.ObserveHighConfidenceOwner(streamEpoch: 1, drifted);

        Assert.True(session.TryGetTetheredCentroid(streamEpoch: 1, out float[] tethered, out SpeakerAsNormStats tetheredStats));
        Assert.True(tetheredStats.IsValid);
        Assert.Equal(cohort.CohortVersion, tetheredStats.CohortVersion);
        Assert.Null(session.GetTetheredCentroid(streamEpoch: 2));
        float simToEnrolled = SpeakerEmbeddingMath.CosineSimilarity(tethered, OwnerClean);
        float simToDrifted = SpeakerEmbeddingMath.CosineSimilarity(tethered, drifted);
        Assert.True(simToEnrolled > 0.95f);
        Assert.True(simToDrifted > SpeakerEmbeddingMath.CosineSimilarity(OwnerClean, drifted));

        session.ResetIfEpoch(streamEpoch: 2);
        Assert.NotNull(session.GetTetheredCentroid(streamEpoch: 1));
        session.ResetIfEpoch(streamEpoch: 1);
        Assert.Null(session.GetTetheredCentroid(streamEpoch: 1));
        Assert.Null(session.TetheredCentroid);
    }

    [Fact]
    public void SpeakerFeatureCache_EnrolledChannelMeanPrior_PreWarmsFirstWindowAndSurvivesResetAndGap()
    {
        using var featureService = new FakeSpeakerFeatureService(sampleRate: 16000, embeddingSize: 4, windowSamples: 8000, hopSamples: 3200, featureDim: 8);
        var timeline = new SpeakerAudioTimelineBuffer(capacitySamples: 32000, sampleRate: 16000);
        float[] prior = [-12.5f, -10.0f, -8.25f, -6.5f, -5.0f, -4.25f, -3.5f, -2.0f];
        var cache = new SpeakerFeatureCache(featureService, timeline.Capacity, prior, enrolledPriorWeightFrames: 100f);
        Assert.True(cache.HasEnrolledPrior);

        // Before any live frames: prior alone already warms Shrinkage CMN with full maturity.
        var meanOut = new float[featureService.FeatureDim];
        Assert.True(cache.TryGetChannelMean(meanOut, baseShrinkageReferenceFrames: 100f, out float shrinkageBeforeLive));
        Assert.Equal(100f, shrinkageBeforeLive, precision: 2);
        Assert.Equal(prior, meanOut);

        // Utterance 1 (48 frames): posterior blends 100-frame prior with 48 live frames instead of degenerating to mu_seg.
        float[] cleanSpeech = CreateSpeechSamples(8000, amplitude: 0.25f);
        Assert.True(timeline.Append(CreateFrame(streamEpoch: 1, startSample: 0, cleanSpeech, "fp", renderRms: 0f)));
        var feats = new float[48 * featureService.FeatureDim];
        Assert.True(cache.TryExtractContiguousFeatures(timeline, 1, 0, 8000, updateChannelMean: true, 0.01f, 0.02f, feats, out int frames, out _));
        Assert.Equal(48, frames);
        Assert.Equal(48, cache.CalibratedChannelFrames);
        Assert.True(cache.TryGetChannelMean(meanOut, baseShrinkageReferenceFrames: 100f, out float shrinkageAfterFirst));
        Assert.Equal(100f, shrinkageAfterFirst, precision: 2);
        // Mean must lie strictly between prior[0] (-12.5) and live frame feature (~0.28).
        Assert.InRange(meanOut[0], prior[0] + 0.5f, feats[0] - 0.5f);

        // Stream reset / timeline gap clears live frames to 0 while keeping immutable device prior intact.
        cache.Reset();
        Assert.Equal(0, cache.CalibratedChannelFrames);
        Assert.True(cache.TryGetChannelMean(meanOut, baseShrinkageReferenceFrames: 100f, out _));
        Assert.Equal(prior, meanOut);

        // Backward jump in timeline resets live state while preserving enrolled prior.
        Assert.True(timeline.Append(CreateFrame(streamEpoch: 1, startSample: 0, cleanSpeech, "fp", renderRms: 0f), out _, out _, out bool timelineReset));
        Assert.True(timelineReset);
        Assert.True(cache.TryExtractContiguousFeatures(timeline, 1, 0, 8000, updateChannelMean: false, 0.01f, 0.02f, feats, out _, out _));
        Assert.Equal(0, cache.CalibratedChannelFrames);
        Assert.True(cache.TryGetChannelMean(meanOut, baseShrinkageReferenceFrames: 100f, out _));
        Assert.Equal(prior, meanOut);
    }

    [Fact]
    public async Task SpeakerVerifier_ChannelMeanPrior_GatedByPhysicalCaptureDeviceAndRoundTripsUnnormalized()
    {
        using var featureService = new FakeSpeakerFeatureService(sampleRate: 16000, embeddingSize: 4, windowSamples: 4000, hopSamples: 1600, threshold: 0.65f, featureDim: 8);
        featureService.SetCaptureEmbedding(OwnerClean);

        SpeakerCaptureDescriptor deviceA = SpeakerCaptureDescriptor.Create(16000, 1, SampleFormat.Float32, false, false, null, captureDeviceId: "WASAPI:USB-Mic-A");
        SpeakerCaptureDescriptor deviceB = SpeakerCaptureDescriptor.Create(16000, 1, SampleFormat.Float32, false, false, null, captureDeviceId: "WASAPI:Headset-B");
        SpeakerCaptureDescriptor unknownDevice = SpeakerCaptureDescriptor.Create(16000, 1, SampleFormat.Float32, false, false, null, captureDeviceId: null);

        // Unnormalized negative log-mel mean (L2 norm != 1).
        float[] enrolledPrior = [-14.0f, -12.0f, -10.0f, -8.0f, -6.0f, -4.0f, -2.0f, -1.0f];
        var variant = CreateVariant(deviceA, OwnerClean, OwnerClean) with
        {
            ChannelMeanFbank = enrolledPrior,
            CaptureDeviceId = deviceA.CaptureDeviceId,
            ChannelMeanFrameCount = 500,
        };

        // Round-trip through SpeakerProfileStore preserves unnormalized FBank mean & CaptureDeviceId.
        string tempPath = Path.Combine(Path.GetTempPath(), $"vbx-chmean-{Guid.NewGuid():N}.json");
        try
        {
            var profile = new OwnerSpeakerProfile(OwnerSpeakerProfile.OwnerSpeakerId, DateTimeOffset.UtcNow, SpeakerProfileStore.DescribeProvider(featureService), [variant]);
            await SpeakerProfileStore.SaveAsync(featureService, tempPath, profile);
            OwnerSpeakerProfile reloaded = SpeakerProfileStore.Load(featureService, tempPath);
            OwnerSpeakerProfileVariant reloadedVariant = SpeakerProfileStore.RequireVariant(reloaded, deviceA, [SpeakerPurposeBank.CleanNearEnd], tempPath);
            Assert.Equal(enrolledPrior, reloadedVariant.ChannelMeanFbank);
            Assert.Equal(deviceA.CaptureDeviceId, reloadedVariant.CaptureDeviceId);
            Assert.Equal(500, reloadedVariant.ChannelMeanFrameCount);

            var options = new VoiceAssistantSpeakerOptions();
            options.Confirmation.Enable = true;
            options.Confirmation.WindowCount = 1;
            options.Confirmation.RequiredMatches = 1;
            options.Confirmation.MinimumSpeechMs = 150;
            options.Scoring.EnableChannelMeanPrior = true;
            options.Scoring.ChannelMeanPriorWeightFrames = 100f;
            SpeakerVerificationPolicy policy = SpeakerVerificationPolicy.Create(featureService, options, 16000, 1, new SpeakerPurposeSet(false, false, true));

            // 1. Matching physical device -> pre-warming enabled, cold-start first window receives blended negative prior mean.
            using (var matchingVerifier = new SpeakerVerifier(featureService, policy, reloadedVariant, deviceA, NullLogger.Instance))
            {
                Assert.True(matchingVerifier.HasEnrolledChannelMeanPrior);
                matchingVerifier.Start();
                try
                {
                    matchingVerifier.OnSpeakerCapture(CreateFrame(1, 0, CreateSpeechSamples(4000, 0.25f), deviceA.FrontendFingerprint));
                    SpeakerVerificationResult res = await matchingVerifier.WaitForDecisionAsync(
                        new SpeakerEvidenceQuery(SpeakerVerificationPurpose.SingleTalk, 1, 0, 4000, InputComplete: true, CandidateId: matchingVerifier.NewCandidateId()),
                        TimeSpan.FromSeconds(2));
                    Assert.Equal(SpeakerVerificationStatus.Match, res.Status);
                    Assert.NotNull(featureService.LastChannelMean);
                    Assert.True(featureService.LastChannelMean![0] < -5f);
                }
                finally { await matchingVerifier.StopAsync(); }
            }

            // 2. Different physical device -> pre-warming automatically disabled, falls back to dynamic live mean (> 0 for fake service).
            using (var mismatchedVerifier = new SpeakerVerifier(featureService, policy, reloadedVariant, deviceB, NullLogger.Instance))
            {
                Assert.False(mismatchedVerifier.HasEnrolledChannelMeanPrior);
                mismatchedVerifier.Start();
                try
                {
                    mismatchedVerifier.OnSpeakerCapture(CreateFrame(1, 0, CreateSpeechSamples(4000, 0.25f), deviceB.FrontendFingerprint));
                    SpeakerVerificationResult res = await mismatchedVerifier.WaitForDecisionAsync(
                        new SpeakerEvidenceQuery(SpeakerVerificationPurpose.SingleTalk, 1, 0, 4000, InputComplete: true, CandidateId: mismatchedVerifier.NewCandidateId()),
                        TimeSpan.FromSeconds(2));
                    Assert.Equal(SpeakerVerificationStatus.Match, res.Status);
                    Assert.NotNull(featureService.LastChannelMean);
                    Assert.True(featureService.LastChannelMean![0] > 0f);
                }
                finally { await mismatchedVerifier.StopAsync(); }
            }

            // 3. Unknown physical device -> pre-warming disabled cleanly.
            using (var unknownVerifier = new SpeakerVerifier(featureService, policy, reloadedVariant, unknownDevice, NullLogger.Instance))
                Assert.False(unknownVerifier.HasEnrolledChannelMeanPrior);
        }
        finally
        {
            try { File.Delete(tempPath); } catch { }
        }
    }

    private static SpeakerPrototypeBank CreateBank(float[] centroid)
    {
        float[] p1 = FakeSpeakerService.Normalize([centroid[0] + 0.05f, centroid[1] + 0.02f, centroid[2], centroid[3]]);
        float[] p2 = FakeSpeakerService.Normalize([centroid[0] + 0.05f, centroid[1] - 0.02f, centroid[2], centroid[3]]);
        return new SpeakerPrototypeBank(centroid, [new SpeakerPrototype("p1", p1, 0.98f), new SpeakerPrototype("p2", p2, 0.98f)]);
    }

    private static SpeakerCaptureDescriptor CreateDescriptor()
        => SpeakerCaptureDescriptor.Create(
            16000,
            1,
            SampleFormat.Float32,
            highPassFilterEnabled: false,
            captureProcessorEnabled: false,
            captureProcessorId: null);

    private static OwnerSpeakerProfileVariant CreateVariant(SpeakerCaptureDescriptor descriptor, float[] clean, float[] doubleTalk)
    {
        var banks = new Dictionary<SpeakerPurposeBank, SpeakerPrototypeBank>
        {
            [SpeakerPurposeBank.CleanNearEnd] = CreateBank(clean),
            [SpeakerPurposeBank.DoubleTalkNearEnd] = CreateBank(doubleTalk),
        };
        return new OwnerSpeakerProfileVariant(
            "v1",
            descriptor.FrontendFingerprint,
            descriptor.TapId,
            DateTimeOffset.UtcNow,
            banks,
            OwnerSpeakerProfileQuality.Empty);
    }

    private static float[] CreateSpeechSamples(int count, float amplitude)
    {
        var samples = new float[count];
        for (int i = 0; i < count; i++)
            samples[i] = amplitude * MathF.Sin(2f * MathF.PI * 300f * i / 16000f);
        return samples;
    }

    private static SpeakerCaptureFrame CreateFrame(long streamEpoch, long startSample, float[] audio, string fingerprint, float renderRms = 0f)
        => new(
            new CaptureRange(streamEpoch, 1, 1, startSample, startSample + audio.Length, TimestampTicks: 1),
            16000,
            1,
            audio,
            HasDiscontinuity: false,
            fingerprint,
            RenderRms: renderRms);
}
