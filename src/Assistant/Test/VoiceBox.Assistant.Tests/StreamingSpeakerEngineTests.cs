using System.Buffers.Binary;
using System.Diagnostics;
using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.Extensions.Options;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Composition.Builder;
using VoiceBox.Assistant.Composition.Exceptions;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.Speaker.Controllers;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;
using VoiceBox.Assistant.Modules.Speaker.Profiles;
using VoiceBox.Assistant.Modules.Speaker.Streaming;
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

/// <summary>
/// Black-box behavioral tests for the 4-layer native causal streaming speaker verification engine:
/// 1. Exact 20ms step support-end <c>320k+560</c> alignment, tail support echo masking, and 0%-overlap H1/H2.
/// 2. <c>(StreamEpoch, ResetGen)</c> generation barriers (same-epoch backward jump &amp; forward gap isolation).
/// 3. <see cref="StatelessKaldiFbank"/> geometry, NaN sanitization, and <see cref="StreamingSpeakerHeadProjector"/>
///    exact ASTP parity with <see cref="SpeakerIntervalPooler"/> under non-uniform positive weights.
/// 4. <see cref="SpeakerDecisionPolicy"/> Path A/B/C/D, fail-closed missing H1/H2, and Path C H1/H2 guard.
/// 5. Fail-closed <see cref="SpeakerProfileStore"/> unknown digest, <c>VBX-COMP-014</c> conditioning guard,
///    stalled-worker inference deadline timeout, and live exported ONNX 30s / <c>batch=2</c> parity.
/// </summary>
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
        // Arrange: inject NaN and +/-Infinity into an otherwise valid speech frame.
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

        // Act
        fbank.ComputeNormalizedFrames(pcm, frames, mean, std, stdFloor: 0.1f, clampVal: 5f, normed, rms);

        // Assert: every output value is finite and clamped within [-5, 5].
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
        // Arrange: create a synthetic VBXH v1 binary head and compare PoolAndProject across both implementations
        // with strongly non-uniform positive weights w_t in [0.05, 20.0] (regression guard for P0-1 double-exp bug).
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
                // Positive weights spanning full exp([-3, +3]) = [0.05, 20.0] range.
                w[i] = MathF.Exp((float)(rng.NextDouble() * 6.0 - 3.0));
            }

            var offlineEmb = new float[outDim];
            var onlineEmb = new float[outDim];
            var adapter = new HeadProjectorTestEncoder(head, uniformFloor);

            // Act
            Assert.True(head.PoolAndProject(h, w, steps, ReadOnlySpan<float>.Empty, uniformFloor, offlineEmb));
            Assert.True(SpeakerIntervalPooler.PoolAndProject(adapter, h, w, steps, onlineEmb));

            // Assert: cosine > 0.999999 and element-wise max abs diff < 1e-6.
            float cos = SpeakerEmbeddingMath.CosineSimilarity(offlineEmb, onlineEmb);
            float maxDiff = 0f;
            for (int i = 0; i < outDim; i++)
                maxDiff = Math.Max(maxDiff, Math.Abs(offlineEmb[i] - onlineEmb[i]));
            Assert.True(cos > 0.999999f, $"Expected ASTP parity cosine > 0.999999, got {cos:F7}");
            Assert.True(maxDiff < 1e-6f, $"Expected ASTP max abs diff < 1e-6, got {maxDiff:E3}");

            // Short mask must fail closed.
            Assert.False(head.PoolAndProject(h, w, steps, new float[steps - 1], uniformFloor, offlineEmb));
        }
        finally
        {
            try { File.Delete(headPath); }
            catch { }
        }
    }

    [Fact]
    public void VoiceAssistantSpeakerThresholds_Constructors_AssignExpectedFields()
    {
        // Arrange & Act
        var empty = new VoiceAssistantSpeakerThresholds();
        var single = new VoiceAssistantSpeakerThresholds(2.50f);
        var triple = new VoiceAssistantSpeakerThresholds(2.80f, 3.40f, 3.00f);

        // Assert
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
        var options = new VoiceAssistantSpeakerOptions
        {
            Thresholds = new VoiceAssistantSpeakerThresholds(2.80f, 3.40f, null),
        };

        // Default HighConfidenceThreshold (null): each purpose uses its own threshold + DefaultHighConfidenceMargin, null falls back to DefaultThreshold.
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

        // Explicit HighConfidenceThreshold must be strictly greater than all three purpose thresholds.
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
        Assert.Throws<InvalidOperationException>(() => SpeakerDecisionPolicy.Create(service, options, SampleRate, 1, new SpeakerPurposeSet(true, true, true)));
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
    public void StreamingFrameRing_CollectMatchingSlots_EnforcesExactStepSupportEndAndGenerationBarrier()
    {
        // Arrange: step k covers [320k, 320k + 560).
        const int dim = 4;
        var ring = new StreamingFrameRing(capacitySteps: 32, frameEmbeddingDim: dim, stepSamples: 320, stepSupportSamples: 560);
        var h1 = new float[3 * dim];
        var w1 = new float[3 * dim];
        var q1 = new float[] { 0.8f, 0.8f, 0.8f };
        var rms1 = new float[] { 0.2f, 0.2f, 0.2f };
        ring.AppendSteps(streamEpoch: 1, resetGen: 1, firstStepStartSample: 0, stepCount: 3, h1, w1, q1, rms1);

        // Act 1: interval [0, 1200) includes steps 0=[0,560), 1=[320,880), 2=[640,1200) -> 3 steps.
        Span<int> slots = stackalloc int[16];
        int exact3 = ring.CollectMatchingSlots(1, 0, 1200, slots, out int genExact, out int totalExact);
        // Act 2: interval [0, 1199) excludes step 2 whose support ends at 1200 -> strictly 2 steps!
        int exact2 = ring.CollectMatchingSlots(1, 0, 1199, slots, out _, out _);

        Assert.Equal(3, exact3);
        Assert.Equal(1, genExact);
        Assert.Equal(3, totalExact);
        Assert.Equal(2, exact2);

        // Act 3: append generation 2 starting at 1280; query across [0, 2240) locks strictly to gen 2.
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
        SpeakerDecisionPolicy.ScoringPolicy scoring = CreateScoringPolicy();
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

        SpeakerDecisionPolicy.DecideCore(in input, policy, scoring, out SpeakerVerificationStatus status, out SpeakerVerificationReason reason, out _, out _, out _, out _);
        Assert.Equal(expectedStatus, status.ToString());
        Assert.Equal(expectedReason, reason.ToString());
    }

    [Fact]
    public void ProgressiveDecisionPolicy_PathBAndC_EnforcesFailClosedHalfSplitAndBlocksPathCBypass()
    {
        SpeakerDecisionPolicy.PurposePolicy policy = CreatePurposePolicy();
        SpeakerDecisionPolicy.ScoringPolicy scoring = CreateScoringPolicy();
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

        SpeakerDecisionPolicy.DecideCore(in singleTalkSpliced, policy, scoring, out SpeakerVerificationStatus singleStatus, out SpeakerVerificationReason singleReason, out _, out _, out _, out _);
        Assert.Equal(SpeakerVerificationStatus.Mismatch, singleStatus);
        Assert.Equal(SpeakerVerificationReason.MajorityMismatch, singleReason);

        SpeakerDecisionPolicy.DecisionInput priorInput = singleTalkSpliced with { HasRecentSpeakerPrior = true };
        SpeakerDecisionPolicy.DecideCore(in priorInput, policy, scoring, out SpeakerVerificationStatus priorStatus, out _, out _, out _, out _, out _);
        Assert.Equal(SpeakerVerificationStatus.Mismatch, priorStatus);
        SpeakerDecisionPolicy.DecisionInput kwsInput = singleTalkSpliced with { StrongUpstreamEvidence = true };
        SpeakerDecisionPolicy.DecideCore(in kwsInput, policy, scoring, out SpeakerVerificationStatus kwsStatus, out _, out _, out _, out _, out _);
        Assert.Equal(SpeakerVerificationStatus.Mismatch, kwsStatus);

        SpeakerDecisionPolicy.DecisionInput missingInput = singleTalkSpliced with { HasHalfSplit = false, Half1Score = default, Half2Score = default };
        SpeakerDecisionPolicy.DecideCore(in missingInput, policy, scoring, out SpeakerVerificationStatus missingStatus, out SpeakerVerificationReason missingReason, out _, out _, out _, out _);
        Assert.Equal(SpeakerVerificationStatus.InsufficientEvidence, missingStatus);
        Assert.Equal(SpeakerVerificationReason.AmbiguousEvidence, missingReason);

        SpeakerDecisionPolicy.DecisionInput cleanInput = singleTalkSpliced with { Half1Score = goodH1 };
        SpeakerDecisionPolicy.DecideCore(in cleanInput, policy, scoring, out SpeakerVerificationStatus cleanStatus, out _, out _, out _, out _, out _);
        Assert.Equal(SpeakerVerificationStatus.Match, cleanStatus);
        SpeakerDecisionPolicy.DecisionInput bargeInInput = singleTalkSpliced with { Purpose = SpeakerVerificationPurpose.BargeInCommand };
        SpeakerDecisionPolicy.DecideCore(in bargeInInput, policy, scoring, out SpeakerVerificationStatus bargeInStatus, out _, out _, out _, out _, out _);
        Assert.Equal(SpeakerVerificationStatus.Match, bargeInStatus);
    }

    [Fact]
    public async Task SpeakerVerifier_EchoMaskedPureEchoAndTailSupportEcho_RejectsAsEchoDominatedMismatch()
    {
        using var service = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
        service.SetCaptureEmbedding(OwnerEmb);
        SpeakerCaptureDescriptor descriptor = SpeakerCaptureDescriptor.Create(SampleRate, 1, SampleFormat.Float32, false, true, "TestAec");
        var options = new VoiceAssistantSpeakerOptions { MinSpeechDuration = TimeSpan.FromMilliseconds(400) };
        SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(service, options, SampleRate, 1, new SpeakerPurposeSet(false, true, false));
        SpeakerProfileVariant variant = CreateVariant(descriptor);

        using var verifier = new SpeakerVerifier(
            service,
            policy,
            [new EnrolledSpeakerRecord(new AssistantUserProfile("owner", "Owner"), variant)],
            descriptor,
            NullLogger.Instance);
        verifier.Start();
        try
        {
            verifier.SetPlaybackActive(true);
            const int totalSamples = 8000;
            // Deliver DTD echo flags strictly in the tail 240 samples [320k+320, 320k+560) of each step's 560-sample support.
            for (int f = 0; f < totalSamples / 320; f++)
            {
                long start = f * 320L;
                verifier.ObserveNearEndQuality(new SpeakerNearEndFrameQuality(1, start + 320, start + 560, 0.04f, IsNearEndSpeech: false, IsEchoLike: true));
            }
            float[] echoAudio = CreateSine(totalSamples, 0.25f);
            var range = new CaptureRange(1, 1, 1, 0, totalSamples, 1);
            var frame = new SpeakerCaptureFrame(range, SampleRate, 1, echoAudio, false, descriptor.FrontendFingerprint, RenderRms: 0.15f);
            verifier.OnSpeakerCapture(in frame);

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
        // Regression guard for P0-3: owner speaks in playback [0, 8000) populating Linear-AEC ring;
        // then same-epoch backward jump resets to 0 and impostor speaks at [0, 8000).
        using var service = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
        service.SetCaptureEmbedding(OwnerEmb);
        service.SetLinearAecEmbedding(OwnerEmb);

        SpeakerCaptureDescriptor descriptor = SpeakerCaptureDescriptor.Create(SampleRate, 1, SampleFormat.Float32, false, true, "TestAec");
        var options = new VoiceAssistantSpeakerOptions { MinSpeechDuration = TimeSpan.FromMilliseconds(400) };
        SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(service, options, SampleRate, 1, new SpeakerPurposeSet(false, true, false));
        SpeakerProfileVariant variant = CreateVariant(descriptor);

        using var verifier = new SpeakerVerifier(
            service,
            policy,
            [new EnrolledSpeakerRecord(new AssistantUserProfile("owner", "Owner"), variant)],
            descriptor,
            NullLogger.Instance);
        verifier.Start();
        try
        {
            verifier.SetPlaybackActive(true);
            const int total = 8000;
            float[] speech = CreateSine(total, 0.25f);
            for (int off = 0; off < total; off += 320)
            {
                var r = new CaptureRange(1, 1, 1, off, off + 320, 1);
                var f = new SpeakerCaptureFrame(r, SampleRate, 1, speech.AsMemory(off, 320), false, descriptor.FrontendFingerprint, RenderRms: 0.12f);
                verifier.OnSpeakerCapture(in f);
                verifier.ObserveLinearAecAudio(1, off, off + 320, speech.AsSpan(off, 320), isConverged: true);
            }
            verifier.ObserveNearEndQuality(new SpeakerNearEndFrameQuality(1, 0, total, 0.95f, IsNearEndSpeech: true, IsEchoLike: false));

            var ownerQ = new SpeakerEvidenceQuery(
                SpeakerVerificationPurpose.BargeInCommand,
                1,
                0,
                total,
                InputComplete: true,
                CandidateId: verifier.NewCandidateId());
            SpeakerVerificationResult ownerRes = await verifier.WaitForDecisionAsync(ownerQ, TimeSpan.FromSeconds(2));
            Assert.Equal(SpeakerVerificationStatus.Match, ownerRes.Status);

            // Now switch active speaker to Impostor and perform a same-epoch backward jump back to 0!
            service.SetCaptureEmbedding(ImpostorEmb);
            service.SetLinearAecEmbedding(ImpostorEmb);
            var jumpRange = new CaptureRange(1, 1, 1, 0, total, 1);
            var jumpFrame = new SpeakerCaptureFrame(jumpRange, SampleRate, 1, speech, false, descriptor.FrontendFingerprint, RenderRms: 0.12f);
            verifier.OnSpeakerCapture(in jumpFrame);
            verifier.ObserveNearEndQuality(new SpeakerNearEndFrameQuality(1, 0, total, 0.95f, IsNearEndSpeech: true, IsEchoLike: false));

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
        // Regression guard: when worker stalls (EncodedWatermark stops advancing), incoming live audio
        // must NOT infinitely reset SpeakerCandidateSession's bounded inference deadline.
        using var gate = new ManualResetEventSlim(false);
        using var service = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
        service.SetCaptureEmbedding(OwnerEmb);
        service.OnProcessChunk = _ => gate.Wait(TimeSpan.FromSeconds(5));

        var fakeClock = new ManualTimeProvider();
        SpeakerCaptureDescriptor descriptor = SpeakerCaptureDescriptor.Create(SampleRate, 1, SampleFormat.Float32, false, false, "TestAec");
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
            var f1 = new SpeakerCaptureFrame(r1, SampleRate, 1, chunk, false, descriptor.FrontendFingerprint);
            verifier.OnSpeakerCapture(in f1);

            long gen = session.UpsertAnchored(new SpeakerCandidateSession.Anchor(SpeakerVerificationPurpose.BargeInCommand, 1, 0, 1600));
            Assert.True(session.TryEvaluate(gen, out SpeakerCandidateSession.Evaluation eval1));
            Assert.Equal(SpeakerVerificationReason.WaitingForInference, eval1.Result.Reason);

            fakeClock.Advance(TimeSpan.FromMilliseconds(100));
            var r2 = new CaptureRange(1, 1, 1, 1600, 3200, 1);
            var f2 = new SpeakerCaptureFrame(r2, SampleRate, 1, chunk, false, descriptor.FrontendFingerprint);
            verifier.OnSpeakerCapture(in f2);
            Assert.True(session.TryExtendRange(gen, 1, 3200, hasDiscontinuity: false, out _));
            Assert.True(session.TryEvaluate(gen, out SpeakerCandidateSession.Evaluation eval2));
            Assert.Equal(SpeakerVerificationStatus.Pending, eval2.Result.Status);

            fakeClock.Advance(TimeSpan.FromMilliseconds(60));
            Assert.True(session.TryEvaluate(gen, out SpeakerCandidateSession.Evaluation eval3));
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

        SpeakerCaptureDescriptor descriptor = SpeakerCaptureDescriptor.Create(SampleRate, 1, SampleFormat.Float32, false, true, "TestAec");
        var options = new VoiceAssistantSpeakerOptions { MinSpeechDuration = TimeSpan.FromMilliseconds(400) };
        SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(service, options, SampleRate, 1, new SpeakerPurposeSet(false, true, false));
        SpeakerProfileVariant variant = CreateVariant(descriptor);

        using var verifier = new SpeakerVerifier(
            service,
            policy,
            [new EnrolledSpeakerRecord(new AssistantUserProfile("owner", "Owner"), variant)],
            descriptor,
            NullLogger.Instance);
        verifier.Start();
        try
        {
            verifier.SetPlaybackActive(true);
            const int half = 4000;
            const int total = 8000;
            float[] speech = CreateSine(total, 0.25f);
            var range = new CaptureRange(1, 1, 1, 0, total, 1);
            var frame = new SpeakerCaptureFrame(range, SampleRate, 1, speech, false, descriptor.FrontendFingerprint, RenderRms: 0.12f);
            verifier.OnSpeakerCapture(in frame);
            verifier.ObserveNearEndQuality(new SpeakerNearEndFrameQuality(1, 0, total, 0.95f, IsNearEndSpeech: true, IsEchoLike: false));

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
        // Regression guard for P1-5 / dsh P1-8: stripping or setting modelDigest="unknown" MUST fail closed
        // when the active service has a known digest; changing ChunkSamples (80ms -> 120ms) remains valid.
        using var service = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4, chunkSamples: 1280, stepSamples: 320)
        {
            ModelDigest = "abcdef0123456789abcdef0123456789",
        };
        SpeakerCaptureDescriptor descriptor = SpeakerCaptureDescriptor.Create(SampleRate, 1, SampleFormat.Float32, false, false, "TestAec");
        SpeakerProfileVariant variant = CreateVariant(descriptor);
        var profile = new SpeakerProfile(
            "owner",
            DateTimeOffset.UtcNow,
            SpeakerProfileStore.DescribeProvider(service),
            [variant]);

        string path = Path.Combine(AppContext.BaseDirectory, "tmp-tests", $"vbx-profile-sec-{Guid.NewGuid():N}.json");
        try
        {
            await SpeakerProfileStore.SaveAsync(service, path, profile);

            // 1. Service with different ChunkSamples (1920 = 120ms) but same StepSamples (320) & digest loads cleanly.
            using var service120 = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4, chunkSamples: 1920, stepSamples: 320)
            {
                ModelDigest = service.ModelDigest,
            };
            SpeakerProfile loaded = SpeakerProfileStore.Load(service120, path, expectedSpeakerId: "owner");
            Assert.Equal("owner", loaded.SpeakerId);

            // 2. Tampering modelDigest to "unknown" MUST throw InvalidDataException.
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
    public void Build_BargeInWithoutSpeakerVerification_AutomaticallyDisablesSpeakerConditionedDtd()
    {
        VoiceAssistantBuilder builder = VoiceAssistant.CreateBuilder()
            .UseAudio(new FakeAudioDuplexService())
            .UseVad(new FakeVadService())
            .UseAsr(new FakeAsrService())
            .UseConversation(new FakeConversationSession())
            .UseTts(new FakeTtsService())
            .AddBargeIn(new FakeDelayEstimatorFactory());

        using VoiceAssistant assistant = builder.Build();
        Assert.NotNull(assistant);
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

        // 1. Fail-fast validation must NOT mutate caller state or accept aliased state0 == state1.
        using (IStreamingSpeakerState s = service.CreateState())
        {
            float[] shortChunk = CreateSine(1280, 0.2f);
            Assert.Throws<ArgumentException>(() =>
                service.ProcessChunk(shortChunk, s, new StreamingSpeakerChunkOutput(Span<float>.Empty, Span<float>.Empty, Span<float>.Empty, Span<float>.Empty)));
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

        // 2. 30s deterministic multi-harmonic audio: offline vs 80ms causal streaming + SpeakerIntervalPooler.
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

        // 3. batch=2 dual-stream parity vs independent single-stream extraction with separate output spans.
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

    private static SpeakerDecisionPolicy.ScoringPolicy CreateScoringPolicy()
        => SpeakerDecisionPolicy.ScoringPolicy.CreateDefault();

    private static SpeakerProfileVariant CreateVariant(SpeakerCaptureDescriptor descriptor)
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

    private sealed class ManualTimeProvider : TimeProvider
    {
        private long _ticks = Stopwatch.Frequency;
        public override long TimestampFrequency => Stopwatch.Frequency;
        public override long GetTimestamp() => Volatile.Read(ref _ticks);
        public void Advance(TimeSpan delta)
            => Interlocked.Add(ref _ticks, (long)(delta.TotalSeconds * Stopwatch.Frequency));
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
