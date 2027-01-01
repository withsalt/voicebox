using System.Buffers.Binary;
using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.Extensions.Options;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Capabilities.Speaker.Controllers;
using VoiceBox.Assistant.Capabilities.Speaker.Models;
using VoiceBox.Assistant.Capabilities.Speaker.Policies;
using VoiceBox.Assistant.Capabilities.Speaker.Profiles;
using VoiceBox.Assistant.Capabilities.Speaker.Streaming;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.CoreDomain.Configuration;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Core.Onnx;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.SpeakerService;
using VoiceBox.Core.Services.SpeakerService.Models;
using VoiceBox.Speaker.Streaming;
using VoiceBox.Speaker.Streaming.Internal;
using VoiceBox.Speaker.Streaming.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class StreamingSpeakerEngineTests
{
    private const int SampleRate = 16000;
    private static readonly float[] OwnerEmb = FakeSpeakerService.Normalize([1f, 0f, 0f, 0f]);
    private static readonly float[] OwnerP1 = FakeSpeakerService.Normalize([0.99f, 0.14f, 0f, 0f]);
    private static readonly float[] OwnerP2 = FakeSpeakerService.Normalize([0.99f, -0.14f, 0f, 0f]);
    private static readonly float[] ImpostorEmb = FakeSpeakerService.Normalize([0f, 0f, 0f, 1f]);

    [Theory]
    [InlineData(0, 0, 0)]
    [InlineData(399, 0, 0)]
    [InlineData(400, 1, 0)]
    [InlineData(559, 1, 0)]
    [InlineData(560, 2, 1)]
    [InlineData(879, 3, 1)]
    [InlineData(880, 4, 2)]
    [InlineData(1280, 6, 3)]
    [InlineData(1520, 8, 4)]
    public void StatelessKaldiFbank_CountFramesAndSteps_MatchesSnipEdgesContract(int samples, int expectedFrames, int expectedSteps)
    {
        Assert.Equal(expectedFrames, StatelessKaldiFbank.CountFrames(samples));
        Assert.Equal(expectedSteps, StatelessKaldiFbank.CountSteps(samples));
    }

    [Fact]
    public void StatelessKaldiFbank_NonFinitePcmSamples_SanitizesToFiniteNormalizedFbankWithoutPoisoning()
    {
        var fbank = new StatelessKaldiFbank();
        float[] pcm = CreateSine(1280, 0.25f);
        pcm[10] = float.NaN;
        pcm[100] = float.PositiveInfinity;
        pcm[450] = float.NegativeInfinity;

        var mean = new float[80];
        var std = new float[80];
        Array.Fill(std, 1f);
        int frames = StatelessKaldiFbank.CountFrames(pcm.Length);
        var normed = new float[frames * 80];
        var rms = new float[frames / 2];

        fbank.ComputeNormalizedFrames(pcm, frames, mean, std, stdFloor: 0.1f, clampVal: 5f, normed, rms);

        for (int i = 0; i < normed.Length; i++)
        {
            Assert.True(float.IsFinite(normed[i]), $"Non-finite FBank value at index {i}: {normed[i]}");
            Assert.InRange(normed[i], -5f, 5f);
        }

        for (int i = 0; i < rms.Length; i++)
            Assert.True(float.IsFinite(rms[i]) && rms[i] >= 0f);
    }

    [Fact]
    public void StreamingSpeakerHeadProjector_AndStreamingIntervalPooler_NonUniformPositiveWeights_MatchBitForBit()
    {
        const int frameDim = 8;
        const int outDim = 4;
        const int fbankDim = 80;
        const int steps = 12;
        const float uniformFloor = 0.1f;

        string headPath = Path.Combine(AppContext.BaseDirectory, "tmp-tests", $"vbx-head-test-{Guid.NewGuid():N}.bin");
        Directory.CreateDirectory(Path.GetDirectoryName(headPath)!);
        try
        {
            WriteSyntheticHeadBin(headPath, frameDim * 2, outDim, fbankDim);
            StreamingSpeakerHeadProjector head = StreamingSpeakerHeadProjector.Load(headPath, frameDim, outDim, fbankDim);

            var rng = new Random(12345);
            var h = new float[steps * frameDim];
            var w = new float[steps * frameDim];
            for (int i = 0; i < h.Length; i++)
            {
                h[i] = (float)(rng.NextDouble() * 4.0 - 2.0);
                w[i] = MathF.Exp((float)(rng.NextDouble() * 6.0 - 3.0));
            }

            var offlineEmb = new float[outDim];
            var onlineEmb = new float[outDim];
            var adapter = new HeadProjectorTestEncoder(head, uniformFloor);

            Assert.True(head.PoolAndProject(h, w, steps, ReadOnlySpan<float>.Empty, uniformFloor, offlineEmb));
            Assert.True(SpeakerIntervalPooler.PoolAndProject(adapter, h, w, steps, onlineEmb));

            float cos = SpeakerEmbeddingMath.CosineSimilarity(offlineEmb, onlineEmb);
            float maxDiff = 0f;
            for (int i = 0; i < outDim; i++)
                maxDiff = Math.Max(maxDiff, Math.Abs(offlineEmb[i] - onlineEmb[i]));
            Assert.True(cos > 0.999999f, $"Expected ASTP parity cosine > 0.999999, got {cos:F7}");
            Assert.True(maxDiff < 1e-6f, $"Expected ASTP max abs diff < 1e-6, got {maxDiff:E3}");

            Assert.False(head.PoolAndProject(h, w, steps, new float[steps - 1], uniformFloor, offlineEmb));
        }
        finally
        {
            try { File.Delete(headPath); }
            catch { }
        }
    }

    [Fact]
    public void StreamingSpeakerHeadProjector_InvalidOrTruncatedBinary_FailsClosed()
    {
        string path = Path.Combine(AppContext.BaseDirectory, "tmp-tests", $"vbx-head-bad-{Guid.NewGuid():N}.bin");
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        try
        {
            File.WriteAllBytes(path, [1, 2, 3, 4]);
            Assert.Throws<InvalidDataException>(() => StreamingSpeakerHeadProjector.Load(path, 512, 256, 80));

            byte[] badMagic = new byte[24];
            BinaryPrimitives.WriteUInt32LittleEndian(badMagic.AsSpan(0, 4), 0x12345678u);
            File.WriteAllBytes(path, badMagic);
            Assert.Throws<InvalidDataException>(() => StreamingSpeakerHeadProjector.Load(path, 512, 256, 80));
        }
        finally
        {
            try { File.Delete(path); }
            catch { }
        }
    }

    [Fact]
    public void SpeakerIntervalPooler_NonUniformPositiveWeights_MatchesExactMaskedAstpFormula()
    {
        const int dim = 8;
        const int steps = 12;
        using var encoder = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: dim);
        var rng = new Random(12345);
        var h = new float[steps * dim];
        var w = new float[steps * dim];
        for (int i = 0; i < h.Length; i++)
        {
            h[i] = (float)(rng.NextDouble() * 4.0 - 2.0);
            w[i] = MathF.Exp((float)(rng.NextDouble() * 6.0 - 3.0));
        }

        var pooled = new float[dim];
        Assert.True(SpeakerIntervalPooler.PoolAndProject(encoder, h, w, steps, pooled));

        double uniformFloor = encoder.AttentionUniformFloor;
        double attScale = 1.0 - uniformFloor;
        var expected = new float[dim];
        for (int d = 0; d < dim; d++)
        {
            double wMean = 0;
            for (int t = 0; t < steps; t++)
                wMean += w[t * dim + d];
            wMean = Math.Max(1e-6, wMean / steps);

            double uSum = 0, mean = 0;
            for (int t = 0; t < steps; t++)
            {
                double u = attScale * (w[t * dim + d] / wMean) + uniformFloor;
                uSum += u;
                mean += u * h[t * dim + d];
            }

            expected[d] = (float)(mean / Math.Max(1e-6, uSum));
        }

        Assert.True(SpeakerEmbeddingMath.TryNormalizeInPlace(expected));
        Assert.True(SpeakerEmbeddingMath.CosineSimilarity(expected, pooled) > 0.999999f);
    }

    [Fact]
    public void VoiceAssistantSpeakerThresholds_Constructors_AssignExpectedFields()
    {
        var empty = new VoiceAssistantSpeakerThresholds();
        var single = new VoiceAssistantSpeakerThresholds(2.50f);
        var triple = new VoiceAssistantSpeakerThresholds(2.80f, 3.40f, 3.00f);

        Assert.Null(empty.Wakeup);
        Assert.Null(empty.BargeIn);
        Assert.Null(empty.SingleTalk);

        Assert.Equal(2.50f, single.Wakeup);
        Assert.Equal(2.50f, single.BargeIn);
        Assert.Equal(2.50f, single.SingleTalk);

        Assert.Equal(2.80f, triple.Wakeup);
        Assert.Equal(3.40f, triple.BargeIn);
        Assert.Equal(3.00f, triple.SingleTalk);
    }

    [Fact]
    public void SpeakerDecisionPolicy_PerPurposeThresholds_IsolatePurposesAndValidateHighConfidence()
    {
        using var service = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
        var options = new VoiceAssistantSpeakerOptions { Thresholds = new VoiceAssistantSpeakerThresholds(2.80f, 3.40f, null) };

        SpeakerDecisionPolicy implicitHighPolicy = SpeakerDecisionPolicy.Create(service, options, SampleRate, 1, new SpeakerPurposeSet(true, true, true));

        Assert.Equal(
            VoiceAssistantSpeakerOptions.DefaultThreshold,
            implicitHighPolicy.GetConfirmation(SpeakerVerificationPurpose.SingleTalk).Threshold,
            precision: 5);
        Assert.Equal(3.80f, implicitHighPolicy.GetConfirmation(SpeakerVerificationPurpose.SingleTalk).HighConfidenceThreshold, precision: 5);
        Assert.Equal(3.40f, implicitHighPolicy.GetConfirmation(SpeakerVerificationPurpose.BargeInCommand).Threshold, precision: 5);
        Assert.Equal(4.20f, implicitHighPolicy.GetConfirmation(SpeakerVerificationPurpose.BargeInCommand).HighConfidenceThreshold, precision: 5);
        Assert.Equal(2.80f, implicitHighPolicy.GetConfirmation(SpeakerVerificationPurpose.Wakeup).Threshold, precision: 5);
        Assert.Equal(3.60f, implicitHighPolicy.GetConfirmation(SpeakerVerificationPurpose.Wakeup).HighConfidenceThreshold, precision: 5);

        var explicitHighTuning = new SpeakerTuning { HighConfidenceThreshold = 3.90f };
        SpeakerDecisionPolicy explicitHighPolicy = SpeakerDecisionPolicy.Create(
            service,
            options,
            SampleRate,
            1,
            new SpeakerPurposeSet(true, true, true),
            tuning: explicitHighTuning);

        Assert.Equal(3.90f, explicitHighPolicy.GetConfirmation(SpeakerVerificationPurpose.SingleTalk).HighConfidenceThreshold, precision: 5);
        Assert.Equal(3.90f, explicitHighPolicy.GetConfirmation(SpeakerVerificationPurpose.BargeInCommand).HighConfidenceThreshold, precision: 5);
        Assert.Equal(3.90f, explicitHighPolicy.GetConfirmation(SpeakerVerificationPurpose.Wakeup).HighConfidenceThreshold, precision: 5);

        var belowMaxTuning = new SpeakerTuning { HighConfidenceThreshold = 3.40f };
        Assert.Throws<InvalidOperationException>(() => SpeakerDecisionPolicy.Create(
            service,
            options,
            SampleRate,
            1,
            new SpeakerPurposeSet(true, true, true),
            tuning: belowMaxTuning));

        options.Thresholds = options.Thresholds with { BargeIn = 25.0f };
        Assert.Throws<InvalidOperationException>(
            () => SpeakerDecisionPolicy.Create(service, options, SampleRate, 1, new SpeakerPurposeSet(true, true, true)));
    }

    [Fact]
    public void StreamingFrameRing_CollectMatchingSlots_EnforcesExactStepSupportEndAndGenerationBarrier()
    {
        const int dim = 4;
        var ring = new StreamingFrameRing(capacitySteps: 32, frameEmbeddingDim: dim, stepSamples: 320, stepSupportSamples: 560);
        var h1 = new float[3 * dim];
        var w1 = new float[3 * dim];
        var q1 = new float[] { 0.8f, 0.8f, 0.8f };
        var rms1 = new float[] { 0.2f, 0.2f, 0.2f };
        ring.AppendSteps(streamEpoch: 1, resetGen: 1, firstStepStartSample: 0, stepCount: 3, h1, w1, q1, rms1);

        Span<int> slots = stackalloc int[16];
        int exact3 = ring.CollectMatchingSlots(1, 0, 1200, slots, out int genExact, out int totalExact);
        int exact2 = ring.CollectMatchingSlots(1, 0, 1199, slots, out _, out _);

        Assert.Equal(3, exact3);
        Assert.Equal(1, genExact);
        Assert.Equal(3, totalExact);
        Assert.Equal(2, exact2);

        var h2 = new float[2 * dim];
        var w2 = new float[2 * dim];
        var q2 = new float[] { 0.9f, 0.9f };
        var rms2 = new float[] { 0.3f, 0.3f };
        ring.AppendSteps(streamEpoch: 1, resetGen: 2, firstStepStartSample: 1280, stepCount: 2, h2, w2, q2, rms2);

        int barrierCount = ring.CollectMatchingSlots(1, 0, 2240, slots, out int anchorGen, out int totalAcross);
        Assert.Equal(2, anchorGen);
        Assert.Equal(5, totalAcross);
        Assert.Equal(2, barrierCount);
        Assert.Equal(1280, ring.GetStepStartSample(slots[0]));
        Assert.Equal(1600, ring.GetStepStartSample(slots[1]));
    }

    [Theory]
    [InlineData(300, 0.80f, 0.85f, 4.20f, nameof(SpeakerVerificationStatus.Match), nameof(SpeakerVerificationReason.HighConfidenceMatch))]
    [InlineData(300, 0.25f, 0.85f, 4.20f, nameof(SpeakerVerificationStatus.Pending), nameof(SpeakerVerificationReason.CollectingCandidate))]
    [InlineData(300, float.NaN, 0.85f, 4.20f, nameof(SpeakerVerificationStatus.Pending), nameof(SpeakerVerificationReason.CollectingCandidate))]
    [InlineData(300, 0.80f, 0.20f, 4.20f, nameof(SpeakerVerificationStatus.Pending), nameof(SpeakerVerificationReason.CollectingCandidate))]
    [InlineData(300, 0.80f, 0.85f, 3.40f, nameof(SpeakerVerificationStatus.Pending), nameof(SpeakerVerificationReason.CollectingCandidate))]
    [InlineData(460, 0.80f, 0.85f, 3.55f, nameof(SpeakerVerificationStatus.Match), nameof(SpeakerVerificationReason.HighConfidenceMatch))]
    public void ProgressiveDecisionPolicy_PathA_300To400msEarlyExit_EnforcesQualityRawCosineAndAdaptiveZ(
        int speechMs,
        float meanQ,
        float rawCos,
        float scoreZ,
        string expectedStatus,
        string expectedReason)
    {
        SpeakerDecisionPolicy.PurposePolicy policy = CreatePurposePolicy();
        SpeakerDecisionPolicy.ScoringPolicy scoring = SpeakerDecisionPolicy.ScoringPolicy.CreateDefault();
        var fullScore = new SpeakerWindowScore(scoreZ, scoreZ + 0.10f, scoreZ + 0.05f, scoreZ + 0.05f, LogLikelihoodRatio: 2.0f, RawCosineScore: rawCos);
        var input = new SpeakerDecisionPolicy.DecisionInput(
            SpeakerVerificationPurpose.SingleTalk,
            InputComplete: false,
            RingCaughtUp: true,
            HasFocusInterval: false,
            StrongUpstreamEvidence: false,
            HasRecentSpeakerPrior: false,
            EffectiveSpeechSamples: speechMs * SampleRate / 1000,
            TotalActiveSpeechSamples: speechMs * SampleRate / 1000,
            EchoMaskedSteps: 0,
            MeanQualityQ: meanQ,
            HasEvidenceRange: true,
            EvidenceStartSample: 0,
            EvidenceEndSampleExclusive: speechMs * SampleRate / 1000,
            HasFullScore: true,
            FullScore: fullScore,
            HasHalfSplit: false,
            Half1Score: default,
            Half2Score: default,
            EffectiveMatchThreshold: policy.Threshold);

        SpeakerDecisionEngine.DecideCore(
            in input,
            policy,
            scoring,
            out SpeakerVerificationStatus status,
            out SpeakerVerificationReason reason,
            out _,
            out _,
            out _,
            out _);
        Assert.Equal(expectedStatus, status.ToString());
        Assert.Equal(expectedReason, reason.ToString());
    }

    [Fact]
    public void ProgressiveDecisionPolicy_PathBAndC_EnforcesFailClosedHalfSplitAndBlocksPathCBypass()
    {
        SpeakerDecisionPolicy.PurposePolicy policy = CreatePurposePolicy();
        SpeakerDecisionPolicy.ScoringPolicy scoring = SpeakerDecisionPolicy.ScoringPolicy.CreateDefault();
        var fullScore = new SpeakerWindowScore(2.90f, 3.00f, 2.95f, 2.95f, LogLikelihoodRatio: 1.8f, RawCosineScore: 0.72f);
        var badH1 = new SpeakerWindowScore(-1.10f, -0.90f, -1.00f, -1.00f, LogLikelihoodRatio: -3.0f, RawCosineScore: 0.15f);
        var strongH2 = new SpeakerWindowScore(3.60f, 3.90f, 3.80f, 3.80f, LogLikelihoodRatio: 3.5f, RawCosineScore: 0.88f);
        var goodH1 = new SpeakerWindowScore(2.40f, 2.60f, 2.50f, 2.50f, LogLikelihoodRatio: 1.0f, RawCosineScore: 0.68f);

        var singleTalkSpliced = new SpeakerDecisionPolicy.DecisionInput(
            SpeakerVerificationPurpose.SingleTalk,
            InputComplete: true,
            RingCaughtUp: true,
            HasFocusInterval: false,
            StrongUpstreamEvidence: false,
            HasRecentSpeakerPrior: false,
            EffectiveSpeechSamples: 11200,
            TotalActiveSpeechSamples: 11200,
            EchoMaskedSteps: 0,
            MeanQualityQ: 0.85f,
            HasEvidenceRange: true,
            EvidenceStartSample: 0,
            EvidenceEndSampleExclusive: 11200,
            HasFullScore: true,
            FullScore: fullScore,
            HasHalfSplit: true,
            Half1Score: badH1,
            Half2Score: strongH2,
            EffectiveMatchThreshold: policy.Threshold);

        SpeakerDecisionEngine.DecideCore(
            in singleTalkSpliced,
            policy,
            scoring,
            out SpeakerVerificationStatus singleStatus,
            out SpeakerVerificationReason singleReason,
            out _,
            out _,
            out _,
            out _);
        Assert.Equal(SpeakerVerificationStatus.Mismatch, singleStatus);
        Assert.Equal(SpeakerVerificationReason.MajorityMismatch, singleReason);

        SpeakerDecisionPolicy.DecisionInput priorInput = singleTalkSpliced with { HasRecentSpeakerPrior = true };
        SpeakerDecisionEngine.DecideCore(in priorInput, policy, scoring, out SpeakerVerificationStatus priorStatus, out _, out _, out _, out _, out _);
        Assert.Equal(SpeakerVerificationStatus.Mismatch, priorStatus);
        SpeakerDecisionPolicy.DecisionInput kwsInput = singleTalkSpliced with { StrongUpstreamEvidence = true };
        SpeakerDecisionEngine.DecideCore(in kwsInput, policy, scoring, out SpeakerVerificationStatus kwsStatus, out _, out _, out _, out _, out _);
        Assert.Equal(SpeakerVerificationStatus.Mismatch, kwsStatus);

        SpeakerDecisionPolicy.DecisionInput missingInput = singleTalkSpliced with { HasHalfSplit = false, Half1Score = default, Half2Score = default };
        SpeakerDecisionEngine.DecideCore(
            in missingInput,
            policy,
            scoring,
            out SpeakerVerificationStatus missingStatus,
            out SpeakerVerificationReason missingReason,
            out _,
            out _,
            out _,
            out _);
        Assert.Equal(SpeakerVerificationStatus.InsufficientEvidence, missingStatus);
        Assert.Equal(SpeakerVerificationReason.AmbiguousEvidence, missingReason);

        SpeakerDecisionPolicy.DecisionInput cleanInput = singleTalkSpliced with { Half1Score = goodH1 };
        SpeakerDecisionEngine.DecideCore(in cleanInput, policy, scoring, out SpeakerVerificationStatus cleanStatus, out _, out _, out _, out _, out _);
        Assert.Equal(SpeakerVerificationStatus.Match, cleanStatus);
        SpeakerDecisionPolicy.DecisionInput bargeInInput = singleTalkSpliced with { Purpose = SpeakerVerificationPurpose.BargeInCommand };
        SpeakerDecisionEngine.DecideCore(in bargeInInput, policy, scoring, out SpeakerVerificationStatus bargeInStatus, out _, out _, out _, out _, out _);
        Assert.Equal(SpeakerVerificationStatus.Match, bargeInStatus);
    }

    [Fact]
    public async Task SpeakerVerifier_EchoMaskedPureEchoAndTailSupportEcho_RejectsAsEchoDominatedMismatch()
    {
        using var service = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
        service.SetCaptureEmbedding(OwnerEmb);
        IdentityCaptureDescriptor descriptor = IdentityCaptureDescriptor.Create(SampleRate, 1, SampleFormat.Float32, false, true, "TestAec");
        var options = new VoiceAssistantSpeakerOptions { MinSpeechDuration = TimeSpan.FromMilliseconds(400) };
        SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(service, options, SampleRate, 1, new SpeakerPurposeSet(false, true, false));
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
            verifier.SetPlaybackActive(true);
            const int totalSamples = 8000;
            for (int f = 0; f < totalSamples / 320; f++)
            {
                long start = f * 320L;
                verifier.ObserveNearEndQuality(new ResolvedNearEndQuality(1, start + 320, start + 560, 0.04f, IsNearEndSpeech: false, IsEchoLike: true));
            }

            float[] echoAudio = CreateSine(totalSamples, 0.25f);
            var range = new CaptureRange(1, 1, 1, 0, totalSamples, 1);
            var frame = new IdentityCaptureFrame(range, SampleRate, 1, echoAudio, false, descriptor.FrontendFingerprint, RenderRms: 0.15f);
            verifier.OnIdentityCapture(in frame);

            var query = new SpeakerEvidenceQuery(
                SpeakerVerificationPurpose.BargeInCommand,
                1,
                0,
                totalSamples,
                InputComplete: true,
                CandidateId: verifier.NewCandidateId());
            SpeakerVerificationResult result = await verifier.WaitForDecisionAsync(query, TimeSpan.FromSeconds(2));

            Assert.Equal(SpeakerVerificationStatus.Mismatch, result.Status);
            Assert.Equal(SpeakerVerificationReason.EchoDominatedMismatch, result.Reason);
        }
        finally
        {
            await verifier.StopAsync();
        }
    }

    [Fact]
    public async Task SpeakerVerifier_SameEpochBackwardJumpWithStaleLinearAec_DoesNotReusePreJumpOwnerEmbeddings()
    {
        using var service = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
        service.SetCaptureEmbedding(OwnerEmb);
        service.SetLinearAecEmbedding(OwnerEmb);

        IdentityCaptureDescriptor descriptor = IdentityCaptureDescriptor.Create(SampleRate, 1, SampleFormat.Float32, false, true, "TestAec");
        var options = new VoiceAssistantSpeakerOptions { MinSpeechDuration = TimeSpan.FromMilliseconds(400) };
        SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(service, options, SampleRate, 1, new SpeakerPurposeSet(false, true, false));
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
            verifier.SetPlaybackActive(true);
            const int total = 8000;
            float[] speech = CreateSine(total, 0.25f);
            for (int off = 0; off < total; off += 320)
            {
                var r = new CaptureRange(1, 1, 1, off, off + 320, 1);
                var f = new IdentityCaptureFrame(r, SampleRate, 1, speech.AsMemory(off, 320), false, descriptor.FrontendFingerprint, RenderRms: 0.12f);
                verifier.OnIdentityCapture(in f);
                verifier.ObserveLinearAecAudio(1, off, off + 320, speech.AsSpan(off, 320), isConverged: true);
            }

            verifier.ObserveNearEndQuality(new ResolvedNearEndQuality(1, 0, total, 0.95f, IsNearEndSpeech: true, IsEchoLike: false));

            var ownerQ = new SpeakerEvidenceQuery(
                SpeakerVerificationPurpose.BargeInCommand,
                1,
                0,
                total,
                InputComplete: true,
                CandidateId: verifier.NewCandidateId());
            SpeakerVerificationResult ownerRes = await verifier.WaitForDecisionAsync(ownerQ, TimeSpan.FromSeconds(2));
            Assert.Equal(SpeakerVerificationStatus.Match, ownerRes.Status);

            service.SetCaptureEmbedding(ImpostorEmb);
            service.SetLinearAecEmbedding(ImpostorEmb);
            var jumpRange = new CaptureRange(1, 1, 1, 0, total, 1);
            var jumpFrame = new IdentityCaptureFrame(jumpRange, SampleRate, 1, speech, false, descriptor.FrontendFingerprint, RenderRms: 0.12f);
            verifier.OnIdentityCapture(in jumpFrame);
            verifier.ObserveNearEndQuality(new ResolvedNearEndQuality(1, 0, total, 0.95f, IsNearEndSpeech: true, IsEchoLike: false));

            var impostorQ = new SpeakerEvidenceQuery(
                SpeakerVerificationPurpose.BargeInCommand,
                1,
                0,
                total,
                InputComplete: true,
                CandidateId: verifier.NewCandidateId());
            SpeakerVerificationResult impRes = await verifier.WaitForDecisionAsync(impostorQ, TimeSpan.FromSeconds(2));
            Assert.NotEqual(SpeakerVerificationStatus.Match, impRes.Status);
            Assert.Equal(SpeakerVerificationStatus.Mismatch, impRes.Status);
        }
        finally
        {
            await verifier.StopAsync();
        }
    }

    [Fact]
    public async Task SpeakerVerifier_StalledWorkerWithLiveAudioArriving_TriggersBoundedInferenceDeadline()
    {
        using var gate = new ManualResetEventSlim(false);
        using var service = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
        service.SetCaptureEmbedding(OwnerEmb);
        service.OnProcessChunk = _ => gate.Wait(TimeSpan.FromSeconds(5));

        var fakeClock = new ManualTimeProvider();
        IdentityCaptureDescriptor descriptor = IdentityCaptureDescriptor.Create(SampleRate, 1, SampleFormat.Float32, false, false, "TestAec");
        var options = new VoiceAssistantSpeakerOptions();
        var speakerTuning = new SpeakerTuning { InferenceTimeoutMs = 150 };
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
            fakeClock);
        verifier.Start();
        try
        {
            var session = new SpeakerCandidateSession(verifier, fakeClock);
            float[] chunk = CreateSine(1600, 0.25f);
            var r1 = new CaptureRange(1, 1, 1, 0, 1600, 1);
            var f1 = new IdentityCaptureFrame(r1, SampleRate, 1, chunk, false, descriptor.FrontendFingerprint);
            verifier.OnIdentityCapture(in f1);

            long gen = session.UpsertAnchored(new SpeakerCandidateAnchor(SpeakerVerificationPurpose.BargeInCommand, 1, 0, 1600));
            Assert.True(session.TryEvaluate(gen, out SpeakerCandidateEvaluation eval1));
            Assert.Equal(SpeakerVerificationReason.WaitingForInference, eval1.Result.Reason);

            fakeClock.Advance(TimeSpan.FromMilliseconds(100));
            var r2 = new CaptureRange(1, 1, 1, 1600, 3200, 1);
            var f2 = new IdentityCaptureFrame(r2, SampleRate, 1, chunk, false, descriptor.FrontendFingerprint);
            verifier.OnIdentityCapture(in f2);
            Assert.True(session.TryExtendRange(gen, 1, 3200, hasDiscontinuity: false, out _));
            Assert.True(session.TryEvaluate(gen, out SpeakerCandidateEvaluation eval2));
            Assert.Equal(SpeakerVerificationStatus.Pending, eval2.Result.Status);

            fakeClock.Advance(TimeSpan.FromMilliseconds(60));
            Assert.True(session.TryEvaluate(gen, out SpeakerCandidateEvaluation eval3));
            Assert.Equal(SpeakerVerificationStatus.Unavailable, eval3.Result.Status);
            Assert.Equal(SpeakerVerificationReason.InferenceTimeout, eval3.Result.Reason);
        }
        finally
        {
            gate.Set();
            await verifier.StopAsync();
        }
    }

    [Fact]
    public async Task SpeakerVerifier_LinearAecUnconverges_FallsBackToPrimaryStreamWithoutCrossGenPooling()
    {
        using var service = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
        service.SetCaptureEmbedding(OwnerEmb);
        service.SetLinearAecEmbedding(ImpostorEmb);

        IdentityCaptureDescriptor descriptor = IdentityCaptureDescriptor.Create(SampleRate, 1, SampleFormat.Float32, false, true, "TestAec");
        var options = new VoiceAssistantSpeakerOptions { MinSpeechDuration = TimeSpan.FromMilliseconds(400) };
        SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(service, options, SampleRate, 1, new SpeakerPurposeSet(false, true, false));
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
            verifier.SetPlaybackActive(true);
            const int half = 4000;
            const int total = 8000;
            float[] speech = CreateSine(total, 0.25f);
            var range = new CaptureRange(1, 1, 1, 0, total, 1);
            var frame = new IdentityCaptureFrame(range, SampleRate, 1, speech, false, descriptor.FrontendFingerprint, RenderRms: 0.12f);
            verifier.OnIdentityCapture(in frame);
            verifier.ObserveNearEndQuality(new ResolvedNearEndQuality(1, 0, total, 0.95f, IsNearEndSpeech: true, IsEchoLike: false));

            verifier.ObserveLinearAecAudio(1, 0, 1600, speech.AsSpan(0, 1600), isConverged: true);
            verifier.ObserveLinearAecAudio(1, 1600, half, speech.AsSpan(1600, half - 1600), isConverged: false);

            var query = new SpeakerEvidenceQuery(
                SpeakerVerificationPurpose.BargeInCommand,
                1,
                0,
                total,
                InputComplete: true,
                CandidateId: verifier.NewCandidateId());
            SpeakerVerificationResult result = await verifier.WaitForDecisionAsync(query, TimeSpan.FromSeconds(2));
            Assert.Equal(SpeakerVerificationStatus.Match, result.Status);
        }
        finally
        {
            await verifier.StopAsync();
        }
    }

    [Fact]
    public async Task SpeakerProfileStore_UnknownDigestAndChunkChange_FailsClosedOnDigestAndAllowsChunkTuning()
    {
        using var service = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4, chunkSamples: 1280, stepSamples: 320)
        {
            ModelDigest = "abcdef0123456789abcdef0123456789",
        };
        var clock = new ManualTimeProvider();
        IdentityCaptureDescriptor descriptor = IdentityCaptureDescriptor.Create(SampleRate, 1, SampleFormat.Float32, false, false, "TestAec");
        SpeakerProfileVariant variant = CreateVariant(descriptor);
        var profile = new SpeakerProfile("owner", clock.GetUtcNow(), SpeakerProfileStore.DescribeProvider(service), [variant]);

        string path = Path.Combine(AppContext.BaseDirectory, "tmp-tests", $"vbx-profile-sec-{Guid.NewGuid():N}.json");
        try
        {
            await SpeakerProfileStore.SaveAsync(service, path, profile, clock);

            using var service120 = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4, chunkSamples: 1920, stepSamples: 320)
            {
                ModelDigest = service.ModelDigest,
            };
            SpeakerProfile loaded = SpeakerProfileStore.Load(service120, path, expectedSpeakerId: "owner");
            Assert.Equal("owner", loaded.SpeakerId);

            string tamperedJson = File.ReadAllText(path).Replace(service.ModelDigest!, "unknown", StringComparison.Ordinal);
            File.WriteAllText(path, tamperedJson);
            Assert.Throws<InvalidDataException>(() => SpeakerProfileStore.Load(service, path));
        }
        finally
        {
            try { File.Delete(path); }
            catch { }
        }
    }

    [Fact]
    public void StreamingSpeakerService_RealModel_30sStreamingBatch2ParityAndFailFastValidation()
    {
        string? modelDir = LocateExportedStreamingSpeakerModelDir();
        Assert.NotNull(modelDir);

        using var service = new StreamingSpeakerService(Options.Create(new StreamingSpeakerOptions
        {
            ModelDirectory = modelDir,
            ExecutionProvider = OnnxExecutionProvider.Cpu,
            ThreadCount = 2,
        }));

        using (IStreamingSpeakerState s = service.CreateState())
        {
            float[] shortChunk = CreateSine(1280, 0.2f);
            Assert.Throws<ArgumentException>(() => service.ProcessChunk(
                shortChunk,
                s,
                new StreamingSpeakerChunkOutput(Span<float>.Empty, Span<float>.Empty, Span<float>.Empty, Span<float>.Empty)));
            Assert.Equal(0, s.BufferedSampleCount);
            Assert.Throws<ArgumentException>(() => service.ProcessDualChunk(
                shortChunk,
                s,
                shortChunk,
                s,
                new StreamingSpeakerChunkOutput(
                    new float[4 * service.FrameEmbeddingDimension],
                    new float[4 * service.FrameEmbeddingDimension],
                    new float[4],
                    new float[4]),
                new StreamingSpeakerChunkOutput(
                    new float[4 * service.FrameEmbeddingDimension],
                    new float[4 * service.FrameEmbeddingDimension],
                    new float[4],
                    new float[4])));
            Assert.Equal(0, s.BufferedSampleCount);
            Assert.Throws<ArgumentException>(() => service.ExtractUtteranceEmbedding(shortChunk, activeStepMask: new float[1]));
            Assert.Throws<ArgumentException>(() => service.ExtractUtteranceEmbedding(shortChunk, deviceResidualPrior: new float[10]));
        }

        const int totalSamples = SampleRate * 30;
        var pcm = new float[totalSamples];
        for (int i = 0; i < totalSamples; i++)
        {
            double t = i / (double)SampleRate;
            pcm[i] = (float)(0.20 * Math.Sin(2 * Math.PI * 220 * t) + 0.10 * Math.Sin(2 * Math.PI * 440 * t) + 0.05 * Math.Sin(2 * Math.PI * 880 * t));
        }

        float[] offlineEmb = service.ExtractUtteranceEmbedding(pcm);
        int maxSteps = totalSamples / service.StepSamples + 4;
        var allH = new float[maxSteps * service.FrameEmbeddingDimension];
        var allW = new float[maxSteps * service.FrameEmbeddingDimension];
        var qBuf = new float[64];
        var rmsBuf = new float[64];
        int totalSteps = 0;
        using (IStreamingSpeakerState state = service.CreateState())
        {
            for (int off = 0; off < totalSamples; off += service.StreamingChunkSamples)
            {
                int len = Math.Min(service.StreamingChunkSamples, totalSamples - off);
                int emitted = service.ProcessChunk(
                    pcm.AsSpan(off, len),
                    state,
                    new StreamingSpeakerChunkOutput(
                        allH.AsSpan(totalSteps * service.FrameEmbeddingDimension),
                        allW.AsSpan(totalSteps * service.FrameEmbeddingDimension),
                        qBuf,
                        rmsBuf));
                totalSteps += emitted;
            }
        }

        var streamedEmb = new float[service.EmbeddingDimension];
        int hwTotal = totalSteps * service.FrameEmbeddingDimension;
        Assert.True(SpeakerIntervalPooler.PoolAndProject(service, allH.AsSpan(0, hwTotal), allW.AsSpan(0, hwTotal), totalSteps, streamedEmb));

        float cos30s = service.CompareEmbeddings(offlineEmb, streamedEmb);
        Assert.True(cos30s > 0.99999f, $"Expected 30s streaming/offline cosine > 0.99999, got {cos30s:F7}");

        const int dualLen = SampleRate * 2;
        var pcmB = new float[dualLen];
        for (int i = 0; i < dualLen; i++)
            pcmB[i] = 0.25f * MathF.Sin(2f * MathF.PI * 330f * i / SampleRate);

        float[] refA = service.ExtractUtteranceEmbedding(pcm.AsSpan(0, dualLen));
        float[] refB = service.ExtractUtteranceEmbedding(pcmB);

        var hA = new float[128 * service.FrameEmbeddingDimension];
        var wA = new float[128 * service.FrameEmbeddingDimension];
        var hB = new float[128 * service.FrameEmbeddingDimension];
        var wB = new float[128 * service.FrameEmbeddingDimension];
        var qBufA = new float[64];
        var rmsBufA = new float[64];
        var qBufB = new float[64];
        var rmsBufB = new float[64];
        int dualSteps = 0;
        using (IStreamingSpeakerState sA = service.CreateState())
        using (IStreamingSpeakerState sB = service.CreateState())
        {
            for (int off = 0; off < dualLen; off += service.PlaybackChunkSamples)
            {
                int len = Math.Min(service.PlaybackChunkSamples, dualLen - off);
                int emitted = service.ProcessDualChunk(
                    pcm.AsSpan(off, len),
                    sA,
                    pcmB.AsSpan(off, len),
                    sB,
                    new StreamingSpeakerChunkOutput(
                        hA.AsSpan(dualSteps * service.FrameEmbeddingDimension),
                        wA.AsSpan(dualSteps * service.FrameEmbeddingDimension),
                        qBufA,
                        rmsBufA),
                    new StreamingSpeakerChunkOutput(
                        hB.AsSpan(dualSteps * service.FrameEmbeddingDimension),
                        wB.AsSpan(dualSteps * service.FrameEmbeddingDimension),
                        qBufB,
                        rmsBufB));
                dualSteps += emitted;
            }
        }

        var dualEmbA = new float[service.EmbeddingDimension];
        var dualEmbB = new float[service.EmbeddingDimension];
        int hwDual = dualSteps * service.FrameEmbeddingDimension;
        Assert.True(SpeakerIntervalPooler.PoolAndProject(service, hA.AsSpan(0, hwDual), wA.AsSpan(0, hwDual), dualSteps, dualEmbA));
        Assert.True(SpeakerIntervalPooler.PoolAndProject(service, hB.AsSpan(0, hwDual), wB.AsSpan(0, hwDual), dualSteps, dualEmbB));

        Assert.True(service.CompareEmbeddings(refA, dualEmbA) > 0.99999f);
        Assert.True(service.CompareEmbeddings(refB, dualEmbB) > 0.99999f);
    }

    [Fact]
    public void StatelessKaldiFbank_RfftAndNormalization_MatchesReferenceDftAndEarlyRmsGate()
    {
        // Arrange: mix active multi-harmonic speech-like audio with silence and near-silence.
        const int totalSamples = 4800; // 300ms = 28 frames
        var pcm = new float[totalSamples];
        var rng = new Random(2027);
        for (int i = 0; i < 2400; i++)
        {
            double t = i / (double)SampleRate;
            pcm[i] = (float)(0.22 * Math.Sin(2 * Math.PI * 240 * t)
                + 0.12 * Math.Sin(2 * Math.PI * 680 * t)
                + 0.06 * Math.Sin(2 * Math.PI * 1950 * t)
                + (rng.NextDouble() - 0.5) * 0.03);
        }
        // Samples [2400..3600) remain silent (0f), [3600..4800) have low-amplitude tone + gentle noise floor.
        for (int i = 3600; i < totalSamples; i++)
            pcm[i] = (float)(0.05 * Math.Sin(2 * Math.PI * 440 * i / SampleRate) + (rng.NextDouble() - 0.5) * 0.005);

        var anchor = new float[80];
        var std = new float[80];
        var invStd = new float[80];
        for (int b = 0; b < 80; b++)
        {
            anchor[b] = -4.5f + b * 0.06f;
            std[b] = 0.05f + (b % 17) * 0.18f;
            invStd[b] = 1f / MathF.Max(std[b], 0.1f);
        }

        var fbank = new StatelessKaldiFbank();
        int frames = StatelessKaldiFbank.CountFrames(totalSamples);
        int steps = frames / 2;
        var actualNorm = new float[frames * 80];
        var actualNormPre = new float[frames * 80];
        var actualRms = new float[steps];
        var actualRmsPre = new float[steps];

        // Act
        fbank.ComputeNormalizedFrames(pcm, frames, anchor, std, stdFloor: 0.1f, clampVal: 5f, actualNorm, actualRms);
        fbank.ComputeNormalizedFramesWithInvStd(pcm, frames, anchor, invStd, clampVal: 5f, actualNormPre, actualRmsPre);

        // Reference scalar 512-pt DFT FBank
        ComputeReferenceNormalizedFbank(pcm, frames, anchor, invStd, clampVal: 5f, out float[] expectedNorm, out float[] expectedRms);

        // Assert: exact parity between overloads and < 1e-4 max diff vs direct reference DFT.
        for (int i = 0; i < actualNorm.Length; i++)
        {
            Assert.Equal(actualNorm[i], actualNormPre[i]);
            float diff = Math.Abs(actualNorm[i] - expectedNorm[i]);
            Assert.True(diff < 1e-4f, $"FBank mismatch at [{i}]: actual={actualNorm[i]}, expected={expectedNorm[i]}, diff={diff:E3}");
        }
        for (int s = 0; s < steps; s++)
        {
            Assert.Equal(actualRms[s], actualRmsPre[s]);
            Assert.True(Math.Abs(actualRms[s] - expectedRms[s]) < 1e-6f);
        }

        // Assert: TryAccumulateDeviceResidual with early RMS gate matches reference active count and sum.
        var actualRes = new double[80];
        var expectedRes = new double[80];
        bool ok = fbank.TryAccumulateDeviceResidual(pcm, minFrameRms: 0.02f, actualRes, out int actualActive);
        int expectedActive = ComputeReferenceDeviceResidual(pcm, frames, minFrameRms: 0.02f, expectedRes);
        Assert.True(ok);
        Assert.Equal(expectedActive, actualActive);
        Assert.True(actualActive < frames, "Silent segment should be gated out.");
        for (int b = 0; b < 80; b++)
            Assert.True(Math.Abs(actualRes[b] - expectedRes[b]) < 1e-3, $"Residual mismatch at bin {b}: {actualRes[b]} vs {expectedRes[b]}");

        // Assert: non-finite anchor values sanitize cleanly to 0 without poisoning finite bins.
        var poisonedAnchor = (float[])anchor.Clone();
        poisonedAnchor[0] = float.NaN;
        poisonedAnchor[15] = float.PositiveInfinity;
        poisonedAnchor[79] = float.NegativeInfinity;
        var poisonedNorm = new float[frames * 80];
        fbank.ComputeNormalizedFramesWithInvStd(pcm, frames, poisonedAnchor, invStd, clampVal: 5f, poisonedNorm, Span<float>.Empty);
        for (int f = 0; f < frames; f++)
        {
            Assert.Equal(0f, poisonedNorm[f * 80 + 0]);
            Assert.Equal(0f, poisonedNorm[f * 80 + 15]);
            Assert.Equal(0f, poisonedNorm[f * 80 + 79]);
            Assert.Equal(actualNorm[f * 80 + 1], poisonedNorm[f * 80 + 1]);
            Assert.Equal(actualNorm[f * 80 + 78], poisonedNorm[f * 80 + 78]);
        }
    }

    [Theory]
    [InlineData(10, 5)]
    [InlineData(16, 4)]
    [InlineData(512, 256)]
    public void StreamingSpeakerHeadProjector_SimdGemvAndMaskedPool_MatchesReferenceAcrossDims(int frameDim, int outDim)
    {
        // Arrange
        const int fbankDim = 80;
        const int steps = 19;
        const float uniformFloor = 0.1f;
        string headPath = Path.Combine(AppContext.BaseDirectory, "tmp-tests", $"vbx-head-parity-{frameDim}-{outDim}-{Guid.NewGuid():N}.bin");
        Directory.CreateDirectory(Path.GetDirectoryName(headPath)!);
        try
        {
            WriteSyntheticHeadBin(headPath, frameDim * 2, outDim, fbankDim);
            StreamingSpeakerHeadProjector head = StreamingSpeakerHeadProjector.Load(headPath, frameDim, outDim, fbankDim);

            var rng = new Random(9001 + frameDim);
            var h = new float[steps * frameDim];
            var w = new float[steps * frameDim];
            var mask = new float[steps];
            for (int i = 0; i < h.Length; i++)
            {
                h[i] = (float)(rng.NextDouble() * 4.0 - 2.0);
                w[i] = MathF.Exp((float)(rng.NextDouble() * 5.0 - 2.5));
            }
            for (int t = 0; t < steps; t++)
                mask[t] = (t % 5) switch { 0 => 0f, 1 => -0.2f, 2 => 1.4f, _ => 0.35f + 0.15f * (t % 4) };

            var actualUnmasked = new float[outDim];
            var actualMasked = new float[outDim];

            // Act
            Assert.True(head.PoolAndProject(h, w, steps, ReadOnlySpan<float>.Empty, uniformFloor, actualUnmasked));
            Assert.True(head.PoolAndProject(h, w, steps, mask, uniformFloor, actualMasked));

            // Reference scalar ASTP + ProjectPooledStats via adapter / scalar formula
            float[] expectedUnmasked = ComputeReferencePoolAndProject(headPath, frameDim, outDim, h, w, steps, ReadOnlySpan<float>.Empty, uniformFloor);
            float[] expectedMasked = ComputeReferencePoolAndProject(headPath, frameDim, outDim, h, w, steps, mask, uniformFloor);

            // Assert
            Assert.True(SpeakerEmbeddingMath.CosineSimilarity(actualUnmasked, expectedUnmasked) > 0.999999f);
            Assert.True(SpeakerEmbeddingMath.CosineSimilarity(actualMasked, expectedMasked) > 0.999999f);
            for (int o = 0; o < outDim; o++)
            {
                Assert.True(Math.Abs(actualUnmasked[o] - expectedUnmasked[o]) < 1e-5f);
                Assert.True(Math.Abs(actualMasked[o] - expectedMasked[o]) < 1e-5f);
            }

            Assert.False(head.PoolAndProject(h, w, int.MaxValue, ReadOnlySpan<float>.Empty, uniformFloor, actualUnmasked));

            // Assert: non-finite mean/std at start, middle, and tail lanes return false cleanly.
            var validMean = new double[frameDim];
            var validStd = new double[frameDim];
            Array.Fill(validStd, 0.5);
            foreach (int badIdx in new[] { 0, frameDim / 2, frameDim - 1 })
            {
                var badMean = (double[])validMean.Clone();
                badMean[badIdx] = double.NaN;
                Assert.False(head.ProjectPooledStats(badMean, validStd, actualUnmasked));

                var badStd = (double[])validStd.Clone();
                badStd[badIdx] = double.PositiveInfinity;
                Assert.False(head.ProjectPooledStats(validMean, badStd, actualUnmasked));
            }
        }
        finally
        {
            try { File.Delete(headPath); }
            catch { }
        }
    }

    [Fact]
    public void StreamingSpeakerHeadProjector_NonFiniteFloatInBinary_ThrowsInvalidDataWithExactIndex()
    {
        // Arrange
        string path = Path.Combine(AppContext.BaseDirectory, "tmp-tests", $"vbx-head-nan-{Guid.NewGuid():N}.bin");
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        try
        {
            WriteSyntheticHeadBin(path, inDim: 32, outDim: 8, fbankDim: 80);
            byte[] bytes = File.ReadAllBytes(path);
            int targetIdx = 19; // inside ln_weight [0..31]
            BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(24 + targetIdx * sizeof(float), 4), BitConverter.SingleToInt32Bits(float.NaN));
            File.WriteAllBytes(path, bytes);

            // Act & Assert
            InvalidDataException ex = Assert.Throws<InvalidDataException>(() => StreamingSpeakerHeadProjector.Load(path, 16, 8, 80));
            Assert.Contains($"[{targetIdx}]", ex.Message, StringComparison.Ordinal);
        }
        finally
        {
            try { File.Delete(path); }
            catch { }
        }
    }

    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    [InlineData(7)]
    [InlineData(8)]
    [InlineData(15)]
    [InlineData(16)]
    [InlineData(256)]
    public void StreamingSpeakerService_CompareEmbeddings_MatchesScalarDoubleAndValidatesNonFinite(int length)
    {
        // Arrange
        string? modelDir = LocateExportedStreamingSpeakerModelDir();
        Assert.NotNull(modelDir);
        using var service = new StreamingSpeakerService(Options.Create(new StreamingSpeakerOptions
        {
            ModelDirectory = modelDir,
            ExecutionProvider = OnnxExecutionProvider.Cpu,
            ThreadCount = 2,
        }));

        var rng = new Random(1337 + length);
        var a = new float[length];
        var b = new float[length];
        double dot = 0, n1 = 0, n2 = 0;
        for (int i = 0; i < length; i++)
        {
            a[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            b[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            dot += (double)a[i] * b[i];
            n1 += (double)a[i] * a[i];
            n2 += (double)b[i] * b[i];
        }
        float expected = Math.Clamp((float)(dot / (Math.Sqrt(n1) * Math.Sqrt(n2))), -1f, 1f);

        // Act
        float actual = service.CompareEmbeddings(a, b);
        float zeroRes = service.CompareEmbeddings(a, new float[length]);
        var negA = a.Select(static v => -v).ToArray();
        float opposite = service.CompareEmbeddings(a, negA);

        // Assert
        Assert.True(Math.Abs(actual - expected) < 1e-6f, $"Cosine mismatch for len={length}: {actual} vs {expected}");
        Assert.Equal(0f, zeroRes);
        Assert.True(Math.Abs(opposite + 1f) < 1e-6f);

        var poisoned = (float[])a.Clone();
        poisoned[length - 1] = float.NaN;
        Assert.Throws<ArgumentException>(() => service.CompareEmbeddings(poisoned, b));
        poisoned[length - 1] = float.PositiveInfinity;
        Assert.Throws<ArgumentException>(() => service.CompareEmbeddings(poisoned, b));
        Assert.Throws<ArgumentException>(() => service.CompareEmbeddings(a, new float[length + 1]));
    }

    [Fact]
    public void StreamingSpeakerService_RealModel_MixedSingleDualLruEvictionDynamicChunksAndZeroStateRepeatability()
    {
        // Arrange
        string? modelDir = LocateExportedStreamingSpeakerModelDir();
        Assert.NotNull(modelDir);
        using var service = new StreamingSpeakerService(Options.Create(new StreamingSpeakerOptions
        {
            ModelDirectory = modelDir,
            ExecutionProvider = OnnxExecutionProvider.Cpu,
            ThreadCount = 2,
        }));

        const int totalSamples = SampleRate * 2; // 2 seconds
        float[] pcmA = CreateHarmonicSignal(totalSamples, baseFreqHz: 210f, seed: 11);
        float[] pcmB = CreateHarmonicSignal(totalSamples, baseFreqHz: 340f, seed: 22);
        float[] pcmC = CreateHarmonicSignal(totalSamples, baseFreqHz: 470f, seed: 33);

        // Verify zero-state offline repeatability before and after streaming calls.
        float[] refA1 = service.ExtractUtteranceEmbedding(pcmA);
        float[] refB = service.ExtractUtteranceEmbedding(pcmB);
        float[] refC = service.ExtractUtteranceEmbedding(pcmC);

        // Act 1: Interleave single-stream (odd & even swaps), batch=2 dual-stream, and dynamic (>16 frames = 240ms) chunks on the same states.
        int dim = service.FrameEmbeddingDimension;
        int maxSteps = totalSamples / service.StepSamples + 4;
        var hA = new float[maxSteps * dim];
        var wA = new float[maxSteps * dim];
        var hB = new float[maxSteps * dim];
        var wB = new float[maxSteps * dim];
        var hC = new float[maxSteps * dim];
        var wC = new float[maxSteps * dim];
        var qBuf = new float[64];
        var rmsBuf = new float[64];

        int stepsA = 0, stepsB = 0, stepsC = 0;
        int[] chunkSchedule = [640, 960, 1280, 3840, 320, 1600, 1920, 2560, 3840]; // 40ms, 60ms, 80ms, 240ms(dyn), 20ms(flush), 100ms, 120ms, 160ms, 240ms(dyn)
        using (IStreamingSpeakerState sA = service.CreateState())
        using (IStreamingSpeakerState sB = service.CreateState())
        using (IStreamingSpeakerState sC = service.CreateState())
        {
            int off = 0;
            int idx = 0;
            while (off < totalSamples)
            {
                int chunkLen = Math.Min(chunkSchedule[idx % chunkSchedule.Length], totalSamples - off);
                if (idx % 3 == 1)
                {
                    // Dual-stream batch=2 on (sA, sB) + solo sC (forces LRU rotation when sA/sB return to single-stream).
                    int eDual = service.ProcessDualChunk(
                        pcmA.AsSpan(off, chunkLen),
                        sA,
                        pcmB.AsSpan(off, chunkLen),
                        sB,
                        new StreamingSpeakerChunkOutput(hA.AsSpan(stepsA * dim), wA.AsSpan(stepsA * dim), qBuf, rmsBuf),
                        new StreamingSpeakerChunkOutput(hB.AsSpan(stepsB * dim), wB.AsSpan(stepsB * dim), qBuf, rmsBuf));
                    stepsA += eDual;
                    stepsB += eDual;

                    int eC = service.ProcessChunk(
                        pcmC.AsSpan(off, chunkLen),
                        sC,
                        new StreamingSpeakerChunkOutput(hC.AsSpan(stepsC * dim), wC.AsSpan(stepsC * dim), qBuf, rmsBuf));
                    stepsC += eC;
                }
                else
                {
                    // Single-stream across all 3 states (forces 2-slot LRU eviction and rebinding).
                    int eA = service.ProcessChunk(
                        pcmA.AsSpan(off, chunkLen),
                        sA,
                        new StreamingSpeakerChunkOutput(hA.AsSpan(stepsA * dim), wA.AsSpan(stepsA * dim), qBuf, rmsBuf));
                    int eB = service.ProcessChunk(
                        pcmB.AsSpan(off, chunkLen),
                        sB,
                        new StreamingSpeakerChunkOutput(hB.AsSpan(stepsB * dim), wB.AsSpan(stepsB * dim), qBuf, rmsBuf));
                    int eC = service.ProcessChunk(
                        pcmC.AsSpan(off, chunkLen),
                        sC,
                        new StreamingSpeakerChunkOutput(hC.AsSpan(stepsC * dim), wC.AsSpan(stepsC * dim), qBuf, rmsBuf));
                    stepsA += eA;
                    stepsB += eB;
                    stepsC += eC;
                }

                off += chunkLen;
                idx++;
            }

            // Act 2: Reset sA after odd/arbitrary chunks and re-stream to verify Reset clears ping-pong state cleanly.
            sA.Reset();
            int resetSteps = 0;
            var hReset = new float[maxSteps * dim];
            var wReset = new float[maxSteps * dim];
            for (int rOff = 0; rOff < totalSamples; rOff += 1280)
            {
                int len = Math.Min(1280, totalSamples - rOff);
                resetSteps += service.ProcessChunk(
                    pcmA.AsSpan(rOff, len),
                    sA,
                    new StreamingSpeakerChunkOutput(hReset.AsSpan(resetSteps * dim), wReset.AsSpan(resetSteps * dim), qBuf, rmsBuf));
            }
            var resetEmb = new float[service.EmbeddingDimension];
            Assert.True(SpeakerIntervalPooler.PoolAndProject(
                service,
                hReset.AsSpan(0, resetSteps * dim),
                wReset.AsSpan(0, resetSteps * dim),
                resetSteps,
                resetEmb));
            Assert.True(service.CompareEmbeddings(refA1, resetEmb) > 0.99999f);
        }

        // Assert 1: All 3 interleaved streams match offline zero-state embeddings.
        var embA = new float[service.EmbeddingDimension];
        var embB = new float[service.EmbeddingDimension];
        var embC = new float[service.EmbeddingDimension];
        Assert.True(SpeakerIntervalPooler.PoolAndProject(service, hA.AsSpan(0, stepsA * dim), wA.AsSpan(0, stepsA * dim), stepsA, embA));
        Assert.True(SpeakerIntervalPooler.PoolAndProject(service, hB.AsSpan(0, stepsB * dim), wB.AsSpan(0, stepsB * dim), stepsB, embB));
        Assert.True(SpeakerIntervalPooler.PoolAndProject(service, hC.AsSpan(0, stepsC * dim), wC.AsSpan(0, stepsC * dim), stepsC, embC));
        Assert.True(service.CompareEmbeddings(refA1, embA) > 0.99999f);
        Assert.True(service.CompareEmbeddings(refB, embB) > 0.99999f);
        Assert.True(service.CompareEmbeddings(refC, embC) > 0.99999f);

        // Assert 2: Offline zero-state extraction remains bit-for-bit identical after streaming interleaved runs.
        float[] refA2 = service.ExtractUtteranceEmbedding(pcmA);
        Assert.Equal(refA1, refA2);

        // Assert 3: Disposed state fails closed without mutating sibling state in ProcessDualChunk.
        using IStreamingSpeakerState liveState = service.CreateState();
        IStreamingSpeakerState disposedState = service.CreateState();
        disposedState.Dispose();
        var dummyH = new float[8 * dim];
        var dummyW = new float[8 * dim];
        var dummyQ = new float[8];
        var dummyRms = new float[8];
        Assert.Throws<ObjectDisposedException>(() => service.ProcessChunk(
            pcmA.AsSpan(0, 160),
            disposedState,
            new StreamingSpeakerChunkOutput(dummyH, dummyW, dummyQ, dummyRms)));
        Assert.Throws<ObjectDisposedException>(() => service.ProcessChunk(
            pcmA.AsSpan(0, 1280),
            disposedState,
            new StreamingSpeakerChunkOutput(dummyH, dummyW, dummyQ, dummyRms)));
        Assert.Throws<ObjectDisposedException>(() => service.ProcessDualChunk(
            pcmA.AsSpan(0, 160),
            liveState,
            pcmB.AsSpan(0, 160),
            disposedState,
            new StreamingSpeakerChunkOutput(dummyH, dummyW, dummyQ, dummyRms),
            new StreamingSpeakerChunkOutput(dummyH, dummyW, dummyQ, dummyRms)));
        Assert.Equal(0, liveState.BufferedSampleCount);
    }

    [Fact]
    public void StreamingSpeakerService_NonIoBindingSessionFactory_MatchesOfflineOnSingleAndDualStreams()
    {
        // Arrange: custom SessionOptionsFactory exercises the non-IoBinding ping-pong and batch=2 paths.
        string? modelDir = LocateExportedStreamingSpeakerModelDir();
        Assert.NotNull(modelDir);
        using var service = new StreamingSpeakerService(Options.Create(new StreamingSpeakerOptions
        {
            ModelDirectory = modelDir,
            SessionOptionsFactory = static () => OnnxSessionFactory.CreateCpu(2),
        }));

        const int totalSamples = SampleRate; // 1 second
        float[] pcmA = CreateHarmonicSignal(totalSamples, baseFreqHz: 250f, seed: 71);
        float[] pcmB = CreateHarmonicSignal(totalSamples, baseFreqHz: 410f, seed: 82);
        float[] refA = service.ExtractUtteranceEmbedding(pcmA);
        float[] refB = service.ExtractUtteranceEmbedding(pcmB);

        int dim = service.FrameEmbeddingDimension;
        int maxSteps = totalSamples / service.StepSamples + 4;
        var hSingle = new float[maxSteps * dim];
        var wSingle = new float[maxSteps * dim];
        var hDualA = new float[maxSteps * dim];
        var wDualA = new float[maxSteps * dim];
        var hDualB = new float[maxSteps * dim];
        var wDualB = new float[maxSteps * dim];
        var qBuf = new float[64];
        var rmsBuf = new float[64];

        // Act: single-stream (exercises InputsA/OutputsB and InputsB/OutputsA alternation) and dual-stream.
        int singleSteps = 0;
        int dualSteps = 0;
        using (IStreamingSpeakerState sSingle = service.CreateState())
        using (IStreamingSpeakerState sA = service.CreateState())
        using (IStreamingSpeakerState sB = service.CreateState())
        {
            for (int off = 0; off < totalSamples; off += 1280)
            {
                int len = Math.Min(1280, totalSamples - off);
                singleSteps += service.ProcessChunk(
                    pcmA.AsSpan(off, len),
                    sSingle,
                    new StreamingSpeakerChunkOutput(hSingle.AsSpan(singleSteps * dim), wSingle.AsSpan(singleSteps * dim), qBuf, rmsBuf));
                dualSteps += service.ProcessDualChunk(
                    pcmA.AsSpan(off, len),
                    sA,
                    pcmB.AsSpan(off, len),
                    sB,
                    new StreamingSpeakerChunkOutput(hDualA.AsSpan(dualSteps * dim), wDualA.AsSpan(dualSteps * dim), qBuf, rmsBuf),
                    new StreamingSpeakerChunkOutput(hDualB.AsSpan(dualSteps * dim), wDualB.AsSpan(dualSteps * dim), qBuf, rmsBuf));
            }
        }

        // Assert
        var embSingle = new float[service.EmbeddingDimension];
        var embDualA = new float[service.EmbeddingDimension];
        var embDualB = new float[service.EmbeddingDimension];
        Assert.True(SpeakerIntervalPooler.PoolAndProject(
            service,
            hSingle.AsSpan(0, singleSteps * dim),
            wSingle.AsSpan(0, singleSteps * dim),
            singleSteps,
            embSingle));
        Assert.True(SpeakerIntervalPooler.PoolAndProject(
            service,
            hDualA.AsSpan(0, dualSteps * dim),
            wDualA.AsSpan(0, dualSteps * dim),
            dualSteps,
            embDualA));
        Assert.True(SpeakerIntervalPooler.PoolAndProject(
            service,
            hDualB.AsSpan(0, dualSteps * dim),
            wDualB.AsSpan(0, dualSteps * dim),
            dualSteps,
            embDualB));
        Assert.True(service.CompareEmbeddings(refA, embSingle) > 0.99999f);
        Assert.True(service.CompareEmbeddings(refA, embDualA) > 0.99999f);
        Assert.True(service.CompareEmbeddings(refB, embDualB) > 0.99999f);
    }

    [Theory]
    [InlineData(-100)]
    [InlineData(0)]
    [InlineData(299)]
    [InlineData(134_217_728)]
    [InlineData(int.MaxValue)]
    public void StreamingSpeakerService_InvalidMinEnrollMs_ThrowsArgumentOutOfRangeBeforeModelLoad(int invalidMinEnrollMs)
    {
        // Arrange: nonexistent ModelDirectory proves validation fails up front before model loading.
        var opts = Options.Create(new StreamingSpeakerOptions
        {
            ModelDirectory = Path.Combine(AppContext.BaseDirectory, $"nonexistent-{Guid.NewGuid():N}"),
            MinEnrollMs = invalidMinEnrollMs,
        });

        // Act & Assert
        Assert.Throws<ArgumentOutOfRangeException>(() => new StreamingSpeakerService(opts));
    }

    [Fact]
    public void StreamingSpeakerService_LargeValidMinEnrollMs_DoesNotOverflowInt32SampleCalculation()
    {
        // Arrange: 150,000 ms (2.5 min) = 2,400,000 samples (valid int32, but 150000 * 16000 overflows int32 if multiplied before dividing).
        string? modelDir = LocateExportedStreamingSpeakerModelDir();
        Assert.NotNull(modelDir);

        // Act
        using var service = new StreamingSpeakerService(Options.Create(new StreamingSpeakerOptions
        {
            ModelDirectory = modelDir,
            MinEnrollMs = 150_000,
            ExecutionProvider = OnnxExecutionProvider.Cpu,
            ThreadCount = 2,
        }));

        // Assert
        ArgumentException ex = Assert.Throws<ArgumentException>(() => service.Enroll("owner", CreateSine(SampleRate, 0.25f)));
        Assert.Contains("2400000", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void StreamingSpeakerService_CrossInstanceState_RejectedByProcessChunkAndProcessDualChunk()
    {
        // Arrange
        string? modelDir = LocateExportedStreamingSpeakerModelDir();
        Assert.NotNull(modelDir);
        using var serviceA = new StreamingSpeakerService(Options.Create(new StreamingSpeakerOptions
        {
            ModelDirectory = modelDir,
            ExecutionProvider = OnnxExecutionProvider.Cpu,
            ThreadCount = 2,
        }));
        using var serviceB = new StreamingSpeakerService(Options.Create(new StreamingSpeakerOptions
        {
            ModelDirectory = modelDir,
            ExecutionProvider = OnnxExecutionProvider.Cpu,
            ThreadCount = 2,
        }));
        using IStreamingSpeakerState stateA = serviceA.CreateState();
        using IStreamingSpeakerState stateB = serviceB.CreateState();
        float[] chunk = CreateSine(1280, 0.25f);
        int dim = serviceA.FrameEmbeddingDimension;
        var h = new float[4 * dim];
        var w = new float[4 * dim];
        var q = new float[4];
        var rms = new float[4];

        // Act & Assert: states created by serviceA must be rejected by serviceB without mutating either state.
        Assert.Throws<ArgumentException>(() => serviceB.ProcessChunk(chunk, stateA, new StreamingSpeakerChunkOutput(h, w, q, rms)));
        Assert.Throws<ArgumentException>(() => serviceB.ProcessDualChunk(
            chunk,
            stateA,
            chunk,
            stateB,
            new StreamingSpeakerChunkOutput(h, w, q, rms),
            new StreamingSpeakerChunkOutput(h, w, q, rms)));
        Assert.Throws<ArgumentException>(() => serviceB.ProcessDualChunk(
            chunk,
            stateB,
            chunk,
            stateA,
            new StreamingSpeakerChunkOutput(h, w, q, rms),
            new StreamingSpeakerChunkOutput(h, w, q, rms)));
        Assert.Equal(0, stateA.BufferedSampleCount);
        Assert.Equal(0, stateB.BufferedSampleCount);

        // Owning service still processes its own state normally.
        int emitted = serviceA.ProcessChunk(chunk, stateA, new StreamingSpeakerChunkOutput(h, w, q, rms));
        Assert.Equal(3, emitted);
        Assert.Equal(320, stateA.BufferedSampleCount);
    }

    [Fact]
    public void StreamingSpeakerHeadProjector_SubnormalOutputNorm_ReturnsFalseInsteadOfNonFiniteEmbedding()
    {
        // Arrange: zero proj_weight + subnormal bias [1e-40f, 0, 0, 0] produces normSq = 1e-80 > 0 in double,
        // whose 1 / sqrt(normSq) = 1e40 overflows float32 to +Infinity.
        const int frameDim = 8;
        const int outDim = 4;
        const int fbankDim = 80;
        string path = Path.Combine(AppContext.BaseDirectory, "tmp-tests", $"vbx-head-subnormal-{Guid.NewGuid():N}.bin");
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        try
        {
            WriteZeroWeightHeadBin(path, frameDim * 2, outDim, fbankDim, firstBias: 1e-40f);
            StreamingSpeakerHeadProjector subnormalHead = StreamingSpeakerHeadProjector.Load(path, frameDim, outDim, fbankDim);
            var mean = new double[frameDim];
            var std = new double[frameDim];
            Array.Fill(std, 0.5);
            var dst = new float[outDim];

            // Act & Assert: subnormal norm must fail closed rather than returning true with Infinity/NaN.
            Assert.False(subnormalHead.ProjectPooledStats(mean, std, dst));

            // Normal positive bias must still project cleanly to unit vector [1, 0, 0, 0].
            WriteZeroWeightHeadBin(path, frameDim * 2, outDim, fbankDim, firstBias: 1e-3f);
            StreamingSpeakerHeadProjector normalHead = StreamingSpeakerHeadProjector.Load(path, frameDim, outDim, fbankDim);
            Assert.True(normalHead.ProjectPooledStats(mean, std, dst));
            Assert.Equal([1f, 0f, 0f, 0f], dst);
        }
        finally
        {
            try { File.Delete(path); }
            catch { }
        }
    }

    [Fact]
    public void StreamingSpeakerModelConfig_AndHeadProjector_OverflowFrameDim_FailClosed()
    {
        // Arrange
        string dir = Path.Combine(AppContext.BaseDirectory, "tmp-tests", $"vbx-overflow-dim-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        string cfgPath = Path.Combine(dir, "config.ini");
        string headPath = Path.Combine(dir, "head.bin");
        try
        {
            File.WriteAllText(
                cfgPath,
                """
                model_id=test_model
                variant=test
                sample_rate=16000
                fbank_bins=80
                fbank_window=povey
                embedding_dim=256
                frame_dim=1073741824
                cache_floats=90960
                step_samples=320
                default_chunk_samples=1280
                att_uniform_floor=0.1
                cmvn_clamp=5.0
                cmvn_std_floor=0.1
                """);
            WriteSyntheticHeadBin(headPath, inDim: 16, outDim: 4, fbankDim: 80);

            // Act & Assert
            Assert.Throws<InvalidDataException>(() => StreamingSpeakerModelConfig.Load(cfgPath));
            Assert.Throws<ArgumentOutOfRangeException>(() => StreamingSpeakerHeadProjector.Load(headPath, 1_073_741_824, 4, 80));
            Assert.Throws<ArgumentOutOfRangeException>(() => StreamingSpeakerHeadProjector.Load(headPath, 0, 4, 80));
        }
        finally
        {
            try { Directory.Delete(dir, recursive: true); }
            catch { }
        }
    }

    [Theory]
    [InlineData(float.NaN)]
    [InlineData(float.PositiveInfinity)]
    public void StatelessKaldiFbank_TryAccumulateDeviceResidual_NonFiniteMinRms_FailsClosedOnSilenceAndSpeech(float minFrameRms)
    {
        // Arrange
        var fbank = new StatelessKaldiFbank();
        var silence = new float[1600];
        float[] speech = CreateSine(1600, 0.25f);
        var sum = new double[80];

        // Act
        bool silenceOk = fbank.TryAccumulateDeviceResidual(silence, minFrameRms, sum, out int silenceFrames);
        bool speechOk = fbank.TryAccumulateDeviceResidual(speech, minFrameRms, sum, out int speechFrames);

        // Assert
        Assert.False(silenceOk);
        Assert.Equal(0, silenceFrames);
        Assert.False(speechOk);
        Assert.Equal(0, speechFrames);
        Assert.All(sum, static v => Assert.Equal(0.0, v));
    }

    [Theory]
    [InlineData(2e19f)]
    [InlineData(1e-25f)]
    public void StatelessKaldiFbank_ComputeNormalizedFrames_ExtremeFiniteAmplitude_ProducesFinitePositiveStepRms(float amplitude)
    {
        // Arrange: 2e19f squares to > float.MaxValue in float32; 1e-25f squares to 0 in float32.
        var fbank = new StatelessKaldiFbank();
        var pcm = new float[560];
        Array.Fill(pcm, amplitude);
        var anchor = new float[80];
        var std = new float[80];
        Array.Fill(std, 1f);
        var fbankOut = new float[2 * 80];
        var stepRms = new float[1];

        // Act
        fbank.ComputeNormalizedFrames(pcm, frameCount: 2, anchor, std, stdFloor: 0.1f, clampVal: 5f, fbankOut, stepRms);

        // Assert
        Assert.True(float.IsFinite(stepRms[0]) && stepRms[0] > 0f, $"Expected finite positive stepRms for amplitude={amplitude:E2}, got {stepRms[0]}");
        Assert.InRange(stepRms[0], amplitude * 0.99f, amplitude * 1.01f);
        Assert.All(fbankOut, static v => Assert.True(float.IsFinite(v) && v >= -5f && v <= 5f));
    }

    [Fact]
    public void StreamingSpeakerService_StandaloneFeedAudioAndReset_TracksAudioTimeAndEnrolledSpeaker()
    {
        // Arrange
        string? modelDir = LocateExportedStreamingSpeakerModelDir();
        Assert.NotNull(modelDir);
        using var service = new StreamingSpeakerService(Options.Create(new StreamingSpeakerOptions
        {
            ModelDirectory = modelDir,
            ExecutionProvider = OnnxExecutionProvider.Cpu,
            ThreadCount = 2,
        }));
        float[] enrollAudio = CreateHarmonicSignal(SampleRate * 2, baseFreqHz: 230f, seed: 404);
        service.Enroll("owner", enrollAudio);
        Assert.Contains("owner", service.EnrolledSpeakers);

        var events = new List<SpeakerEventArgs>();
        service.SpeakerVerified += (_, args) => events.Add(args);

        // Act: feed sub-step (320 samples = 20ms, no event) then complete chunk (1280 samples = 80ms -> total 100ms).
        service.FeedAudio(enrollAudio.AsSpan(0, 320));
        Assert.Empty(events);
        service.FeedAudio(enrollAudio.AsSpan(320, 1280));

        // Assert first event reflects cumulative 1600 samples = 0.1s and valid embedding/scores.
        SpeakerEventArgs first = Assert.Single(events);
        Assert.Equal(TimeSpan.FromMilliseconds(100), first.AudioTime);
        Assert.Equal("owner", first.BestSpeaker);
        Assert.True(first.Scores.ContainsKey("owner"));
        Assert.Equal(service.EmbeddingDimension, first.Embedding.Length);
        Assert.All(first.Embedding, static v => Assert.True(float.IsFinite(v)));

        // Reset zeroes timeline; next 1280 samples reports 80ms.
        service.Reset();
        service.FeedAudio(enrollAudio.AsSpan(0, 1280));
        Assert.Equal(2, events.Count);
        Assert.Equal(TimeSpan.FromMilliseconds(80), events[1].AudioTime);

        Assert.True(service.Unenroll("owner"));
        Assert.False(service.Unenroll("owner"));
    }

    private static void WriteZeroWeightHeadBin(string path, int inDim, int outDim, int fbankDim, float firstBias)
    {
        int floatCount = inDim + inDim + outDim * inDim + outDim + fbankDim + fbankDim;
        var bytes = new byte[24 + floatCount * sizeof(float)];
        BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(0, 4), 0x48584256u);
        BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(4, 2), 1);
        BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(8, 4), (uint)inDim);
        BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(12, 4), (uint)outDim);
        BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(16, 4), (uint)fbankDim);

        int pos = 24;
        for (int i = 0; i < inDim; i++)
        {
            BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(pos, 4), BitConverter.SingleToInt32Bits(1f));
            pos += 4;
        }
        pos += inDim * sizeof(float); // ln_bias = 0
        pos += outDim * inDim * sizeof(float); // proj_weight = 0
        BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(pos, 4), BitConverter.SingleToInt32Bits(firstBias));
        File.WriteAllBytes(path, bytes);
    }

    private static float[] CreateHarmonicSignal(int count, float baseFreqHz, int seed)
    {
        var rng = new Random(seed);
        var samples = new float[count];
        for (int i = 0; i < count; i++)
        {
            double t = i / (double)SampleRate;
            samples[i] = (float)(0.20 * Math.Sin(2 * Math.PI * baseFreqHz * t)
                + 0.11 * Math.Sin(2 * Math.PI * baseFreqHz * 2.1 * t)
                + 0.05 * Math.Sin(2 * Math.PI * baseFreqHz * 3.7 * t)
                + (rng.NextDouble() - 0.5) * 0.015);
        }
        return samples;
    }

    private static void ComputeReferenceNormalizedFbank(
        ReadOnlySpan<float> pcm,
        int frames,
        ReadOnlySpan<float> anchor,
        ReadOnlySpan<float> invStd,
        float clampVal,
        out float[] norm,
        out float[] stepRms)
    {
        const int frameLen = 400;
        const int frameShift = 160;
        const int fftSize = 512;
        const int halfFft = fftSize / 2;
        const int numBins = 80;
        const float logFloor = 1.1920929e-7f;

        var win = new float[frameLen];
        double wa = 2.0 * Math.PI / (frameLen - 1);
        for (int i = 0; i < frameLen; i++)
            win[i] = (float)Math.Pow(0.5 - 0.5 * Math.Cos(wa * i), 0.85);

        static float Mel(float hz) => 1127f * MathF.Log(1f + hz / 700f);
        float melLow = Mel(20f);
        float melHigh = Mel(8000f);
        float melDelta = (melHigh - melLow) / (numBins + 1);
        float binWidth = 16000f / fftSize;
        var melW = new float[numBins, halfFft];
        for (int b = 0; b < numBins; b++)
        {
            float left = melLow + b * melDelta;
            float center = melLow + (b + 1) * melDelta;
            float right = melLow + (b + 2) * melDelta;
            for (int j = 0; j < halfFft; j++)
            {
                float m = Mel(binWidth * j);
                if (m > left && m < right)
                    melW[b, j] = m <= center ? (m - left) / (center - left) : (right - m) / (right - center);
            }
        }

        norm = new float[frames * numBins];
        stepRms = new float[frames / 2];
        var x = new float[frameLen];
        var power = new float[halfFft];
        var raw = new float[numBins];
        float prevRmsSq = 0f;

        for (int f = 0; f < frames; f++)
        {
            double sumSq = 0, dcSum = 0;
            for (int j = 0; j < frameLen; j++)
            {
                float s = pcm[f * frameShift + j];
                float v = float.IsFinite(s) ? s : 0f;
                sumSq += (double)v * v;
                float sc = v * 32768f;
                x[j] = sc;
                dcSum += sc;
            }
            float rms = (float)Math.Sqrt(sumSq / frameLen);
            float dc = (float)(dcSum / frameLen);
            for (int j = 0; j < frameLen; j++)
                x[j] -= dc;
            for (int j = frameLen - 1; j >= 1; j--)
                x[j] -= 0.97f * x[j - 1];
            x[0] -= 0.97f * x[0];
            for (int j = 0; j < frameLen; j++)
                x[j] *= win[j];

            for (int k = 0; k < halfFft; k++)
            {
                double re = 0, im = 0;
                double ang = -2.0 * Math.PI * k / fftSize;
                for (int n = 0; n < frameLen; n++)
                {
                    re += x[n] * Math.Cos(ang * n);
                    im += x[n] * Math.Sin(ang * n);
                }
                power[k] = (float)(re * re + im * im);
            }

            float fMean = 0f;
            for (int b = 0; b < numBins; b++)
            {
                float sum = 0f;
                for (int j = 0; j < halfFft; j++)
                    sum += melW[b, j] * power[j];
                raw[b] = MathF.Log(sum > logFloor ? sum : logFloor);
                fMean += raw[b];
            }
            fMean /= numBins;

            for (int b = 0; b < numBins; b++)
            {
                float val = (raw[b] - fMean - anchor[b]) * invStd[b];
                norm[f * numBins + b] = float.IsFinite(val) ? Math.Clamp(val, -clampVal, clampVal) : 0f;
            }

            if ((f & 1) == 0)
                prevRmsSq = rms * rms;
            else
                stepRms[f >> 1] = MathF.Sqrt(0.5f * (prevRmsSq + rms * rms));
        }
    }

    private static int ComputeReferenceDeviceResidual(ReadOnlySpan<float> pcm, int frames, float minFrameRms, Span<double> dstSum)
    {
        var fbank = new StatelessKaldiFbank();
        var raw = new float[80];
        int active = 0;
        for (int f = 0; f < frames; f++)
        {
            fbank.ComputeRawFrame(pcm.Slice(f * 160, 400), raw, out float rms);
            if (!float.IsFinite(rms) || rms < minFrameRms)
                continue;
            double m = 0;
            for (int b = 0; b < 80; b++)
                m += raw[b];
            m /= 80;
            for (int b = 0; b < 80; b++)
                dstSum[b] += raw[b] - m;
            active++;
        }
        return active;
    }

    private static float[] ComputeReferencePoolAndProject(
        string headPath,
        int frameDim,
        int outDim,
        ReadOnlySpan<float> h,
        ReadOnlySpan<float> w,
        int steps,
        ReadOnlySpan<float> mask,
        float uniformFloor)
    {
        int inDim = frameDim * 2;
        byte[] bytes = File.ReadAllBytes(headPath);
        int pos = 24;
        float[] ReadArr(int n)
        {
            var a = new float[n];
            for (int i = 0; i < n; i++) { a[i] = BinaryPrimitives.ReadSingleLittleEndian(bytes.AsSpan(pos, 4)); pos += 4; }
            return a;
        }
        float[] lnW = ReadArr(inDim);
        float[] lnB = ReadArr(inDim);
        float[] projW = ReadArr(outDim * inDim);
        float[] projB = ReadArr(outDim);

        bool hasMask = !mask.IsEmpty;
        double mSum = 0;
        for (int t = 0; t < steps; t++)
            mSum += hasMask ? Math.Clamp(mask[t], 0.0, 1.0) : 1.0;

        var wMean = new double[frameDim];
        for (int t = 0; t < steps; t++)
        {
            double mt = hasMask ? Math.Clamp(mask[t], 0.0, 1.0) : 1.0;
            if (mt <= 0)
                continue;
            for (int d = 0; d < frameDim; d++)
                wMean[d] += mt * w[t * frameDim + d];
        }
        for (int d = 0; d < frameDim; d++)
            wMean[d] = Math.Max(1e-6, wMean[d] / mSum);

        double alpha = 1.0 - uniformFloor;
        var uSum = new double[frameDim];
        var mean = new double[frameDim];
        for (int t = 0; t < steps; t++)
        {
            double mt = hasMask ? Math.Clamp(mask[t], 0.0, 1.0) : 1.0;
            if (mt <= 0)
                continue;
            for (int d = 0; d < frameDim; d++)
            {
                double u = mt * (alpha * (w[t * frameDim + d] / wMean[d]) + uniformFloor);
                uSum[d] += u;
                mean[d] += u * h[t * frameDim + d];
            }
        }
        for (int d = 0; d < frameDim; d++)
        {
            uSum[d] = Math.Max(1e-6, uSum[d]);
            mean[d] /= uSum[d];
        }

        var varAcc = new double[frameDim];
        for (int t = 0; t < steps; t++)
        {
            double mt = hasMask ? Math.Clamp(mask[t], 0.0, 1.0) : 1.0;
            if (mt <= 0)
                continue;
            for (int d = 0; d < frameDim; d++)
            {
                double u = mt * (alpha * (w[t * frameDim + d] / wMean[d]) + uniformFloor);
                double diff = h[t * frameDim + d] - mean[d];
                varAcc[d] += u * diff * diff;
            }
        }

        var x = new float[inDim];
        double sum = 0;
        for (int d = 0; d < frameDim; d++)
        {
            float mf = (float)mean[d];
            float sf = (float)Math.Sqrt(Math.Max(0.0, varAcc[d] / uSum[d]) + 1e-6);
            x[d] = mf;
            x[frameDim + d] = sf;
            sum += mf + sf;
        }
        double mu = sum / inDim;
        double varSum = 0;
        for (int i = 0; i < inDim; i++) { double d = x[i] - mu; varSum += d * d; }
        double invStd = 1.0 / Math.Sqrt(varSum / inDim + 1e-5);
        for (int i = 0; i < inDim; i++)
            x[i] = (float)((x[i] - mu) * invStd) * lnW[i] + lnB[i];

        var emb = new float[outDim];
        double normSq = 0;
        for (int o = 0; o < outDim; o++)
        {
            float v = projB[o];
            for (int i = 0; i < inDim; i++)
                v += projW[o * inDim + i] * x[i];
            emb[o] = v;
            normSq += (double)v * v;
        }
        float invNorm = (float)(1.0 / Math.Sqrt(normSq));
        for (int o = 0; o < outDim; o++)
            emb[o] *= invNorm;
        return emb;
    }

    private static SpeakerDecisionPolicy.PurposePolicy CreatePurposePolicy()
        => new(
            Threshold: 2.50f,
            HighConfidenceThreshold: 3.30f,
            IndeterminateScoreMargin: 0.45f,
            CompetitorMargin: 0.75f,
            HighConfidenceCompetitorMargin: 1.20f,
            MinimumSpeechSamples: 8000,
            EarlyExitMinSpeechSamples: 4480,
            EarlyExitShortDurationMarginZ: 0.70f,
            EarlyExitMinQualityQ: 0.45f,
            EarlyExitMinRawCosine: 0.35f,
            HalfSplitMinSpeechSamples: 9600,
            EarlyRejectMinSpeechSamples: 19200,
            HalfSplitFloorMarginZ: 0.80f,
            InferenceTimeout: TimeSpan.FromMilliseconds(150),
            RecentSpeakerPriorSamples: 480000,
            AllowStrongUpstreamOneVote: true);

    private static SpeakerProfileVariant CreateVariant(IdentityCaptureDescriptor descriptor)
    {
        var bank = new SpeakerPrototypeBank(OwnerEmb, [new SpeakerPrototype("p1", OwnerP1, 0.98f), new SpeakerPrototype("p2", OwnerP2, 0.98f)]);
        var banks = new Dictionary<SpeakerPurposeBank, SpeakerPrototypeBank>
        {
            [SpeakerPurposeBank.CleanNearEnd] = bank,
            [SpeakerPurposeBank.DoubleTalkNearEnd] = bank,
        };
        return new SpeakerProfileVariant(
            "v1",
            descriptor.FrontendFingerprint,
            descriptor.TapId,
            DateTimeOffset.UtcNow,
            banks,
            SpeakerProfileQuality.Empty);
    }

    private static float[] CreateSine(int count, float amplitude)
    {
        var samples = new float[count];
        for (int i = 0; i < count; i++)
            samples[i] = amplitude * MathF.Sin(2f * MathF.PI * 300f * i / SampleRate);
        return samples;
    }

    private static void WriteSyntheticHeadBin(string path, int inDim, int outDim, int fbankDim)
    {
        int floatCount = inDim + inDim + outDim * inDim + outDim + fbankDim + fbankDim;
        var bytes = new byte[24 + floatCount * sizeof(float)];
        BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(0, 4), 0x48584256u);
        BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(4, 2), 1);
        BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(8, 4), (uint)inDim);
        BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(12, 4), (uint)outDim);
        BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(16, 4), (uint)fbankDim);

        var rng = new Random(7);
        int pos = 24;
        for (int i = 0; i < floatCount; i++)
        {
            float v = (float)(rng.NextDouble() * 0.6 - 0.3);
            if (i < inDim)
                v = 1f + v * 0.2f;
            BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(pos, 4), BitConverter.SingleToInt32Bits(v));
            pos += 4;
        }

        File.WriteAllBytes(path, bytes);
    }

    private static string? LocateExportedStreamingSpeakerModelDir()
    {
        DirectoryInfo? dir = new(AppContext.BaseDirectory);
        while (dir is not null)
        {
            string candidate = Path.Combine(dir.FullName, "src", "Components", "VoiceBox.Speaker.Streaming", "runtimes", "models", "speaker", "streaming");
            if (File.Exists(Path.Combine(candidate, "stream_sv_encoder.onnx")))
                return candidate;
            dir = dir.Parent;
        }

        return null;
    }

    private sealed class HeadProjectorTestEncoder(StreamingSpeakerHeadProjector head, float uniformFloor) : IStreamingSpeakerService
    {
        public int EmbeddingDimension => head.OutDim;
        public int SampleRate => 16000;
        public float Threshold => 0.5f;
        public int StreamingWindowSamples => 1280;
        public int StreamingHopSamples => 320;
        public int FeatureDimension => head.FbankDim;
        public int FrameEmbeddingDimension => head.FrameDim;
        public int CacheFloatCount => 16;
        public int FrameLengthSamples => 400;
        public int FrameShiftSamples => 160;
        public int StepSamples => 320;
        public int StreamingChunkSamples => 1280;
        public int PlaybackChunkSamples => 1280;
        public float AttentionUniformFloor => uniformFloor;
        public IReadOnlyCollection<string> EnrolledSpeakers => Array.Empty<string>();
        public event EventHandler<SpeakerEventArgs>? SpeakerVerified;
        public IStreamingSpeakerState CreateState() => throw new NotSupportedException();

        public int ProcessChunk(
            ReadOnlySpan<float> pcmSamples,
            IStreamingSpeakerState state,
            StreamingSpeakerChunkOutput output,
            ReadOnlySpan<float> deviceResidualPrior = default) => throw new NotSupportedException();

        public int ProcessDualChunk(
            ReadOnlySpan<float> pcmStream0,
            IStreamingSpeakerState state0,
            ReadOnlySpan<float> pcmStream1,
            IStreamingSpeakerState state1,
            StreamingSpeakerChunkOutput output0,
            StreamingSpeakerChunkOutput output1,
            ReadOnlySpan<float> deviceResidualPrior = default) => throw new NotSupportedException();

        public bool ProjectPooledStats(ReadOnlySpan<double> mean, ReadOnlySpan<double> std, Span<float> dstEmbedding)
            => head.ProjectPooledStats(mean, std, dstEmbedding);

        public float[] ExtractUtteranceEmbedding(
            ReadOnlySpan<float> pcmSamples,
            ReadOnlySpan<float> activeStepMask = default,
            ReadOnlySpan<float> deviceResidualPrior = default) => throw new NotSupportedException();

        public bool TryAccumulateDeviceResidual(ReadOnlySpan<float> pcmSamples, float minFrameRms, Span<double> dstResidualSum, out int frameCount)
            => throw new NotSupportedException();

        public float[] ExtractEmbedding(ReadOnlySpan<float> samples) => throw new NotSupportedException();

        public float CompareEmbeddings(ReadOnlySpan<float> embedding1, ReadOnlySpan<float> embedding2)
            => SpeakerEmbeddingMath.CosineSimilarity(embedding1, embedding2);

        public float Verify(ReadOnlySpan<float> samples1, ReadOnlySpan<float> samples2) => throw new NotSupportedException();
        public void Enroll(string speakerName, ReadOnlySpan<float> samples) { }
        public bool Unenroll(string speakerName) => false;
        public void FeedAudio(ReadOnlySpan<float> samples) => _ = SpeakerVerified;
        public void Reset() { }
        public void Dispose() { }
    }
}
