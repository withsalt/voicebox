using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Controllers;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Models;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Policies;
using VoiceBox.Assistant.CoreDomain.Configuration;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Core.Services.AudioService.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class RenderAwareAcousticGoldenTests
{
    [Fact]
    public void RenderAwareDtdEvidencePolicy_FrozenGoldenDecisions_RemainBitExact()
    {
        var policy = new RenderAwareDtdEvidencePolicy(decisionThreshold: 0.55f);
        var unreliable = default(RuntimeEchoProfileSnapshot);
        var reliable = new RuntimeEchoProfileSnapshot(
            Reliability: 0.90,
            TrustedEchoDurationMs: 600,
            RelevantEchoDurationMs: 600,
            PredictedCaptureRms: 0.08,
            PredictedPostAecRms: 0.02,
            PredictedResidualRatio: 0.25,
            PureEchoSmoothedProbabilityUpper: 0.22f);

        var pureEcho = new RenderAwareDtdFrameEvidence(true, true, false, 0.12f, 0.14f, 0.08, 0.12, 0.80, 0.90, true, 0.01, 0.12, 0.35);
        RenderAwareDtdEvidenceDecision d1 = policy.Evaluate(in pureEcho, in unreliable);
        Assert.False(d1.Accepted);
        Assert.True(d1.EchoLike);
        Assert.False(d1.PreservedNearEnd);
        Assert.True(d1.TrustedEcho);
        Assert.False(d1.AcousticPathChange);
        Assert.Equal("render-aware-dtd-causal-echo-veto", d1.Reason);

        var preservedSpeech = new RenderAwareDtdFrameEvidence(true, true, true, 0.85f, 0.80f, 0.22, 0.10, 0.15, 0.90, true, 0.18, 0.82, 0.10);
        RenderAwareDtdEvidenceDecision d2 = policy.Evaluate(in preservedSpeech, in reliable);
        Assert.True(d2.Accepted);
        Assert.False(d2.EchoLike);
        Assert.True(d2.PreservedNearEnd);
        Assert.False(d2.TrustedEcho);
        Assert.False(d2.AcousticPathChange);
        Assert.Equal("render-aware-dtd-causal-preserved-nearend", d2.Reason);

        var pathChange = preservedSpeech with { RenderCorrelation = 0.72, PostAecRenderCorrelation = 0.65, Probability = 0.62f, SmoothedProbability = 0.60f };
        RenderAwareDtdEvidenceDecision d3 = policy.Evaluate(in pathChange, in reliable);
        Assert.True(d3.AcousticPathChange);
        Assert.False(d3.PreservedNearEnd);
        Assert.False(d3.TrustedEcho);

        var learnedEcho = new RenderAwareDtdFrameEvidence(true, true, false, 0.25f, 0.24f, 0.08, 0.12, 0.75, 0.90, true, 0.024, 0.30, 0.55);
        RenderAwareDtdEvidenceDecision d4 = policy.Evaluate(in learnedEcho, in reliable);
        Assert.False(d4.Accepted);
        Assert.True(d4.EchoLike);
        Assert.True(d4.TrustedEcho);
        Assert.Equal("render-aware-dtd-causal-echo-veto", d4.Reason);
    }

    [Theory]
    [InlineData(0.25, 0.30, 0.58f, 0.90, true)]
    [InlineData(0.25, 0.375, 0.58f, 0.90, true)]
    [InlineData(0.25, 0.376, 0.58f, 0.90, false)]
    [InlineData(0.13, 0.20, 0.58f, 0.90, true)]
    [InlineData(0.60, 0.65, 0.58f, 0.90, true)]
    [InlineData(0.60, 0.72, 0.58f, 0.90, false)]
    [InlineData(0.85, 0.70, 0.58f, 0.90, false)]
    [InlineData(0.25, 0.30, 0.85f, 0.90, false)]
    [InlineData(0.25, 0.30, 0.58f, 0.50, false)]
    public void LearnedEchoRespectsResidualLimitsAndConfidence(double predictedRatio, double ratio, float smoothedProbability, double reliability, bool veto)
    {
        const double captureRms = 0.10;
        var policy = new RenderAwareDtdEvidencePolicy(decisionThreshold: 0.55f);
        var profile = new RuntimeEchoProfileSnapshot(reliability, 600, 600, captureRms, captureRms * predictedRatio, predictedRatio, 0.22f);
        var evidence = new RenderAwareDtdFrameEvidence(
            true,
            true,
            true,
            0.60f,
            smoothedProbability,
            captureRms,
            0.12,
            0.75,
            0.90,
            true,
            captureRms * ratio,
            ratio,
            0.50);

        RenderAwareDtdEvidenceDecision decision = policy.Evaluate(in evidence, in profile);

        Assert.Equal(!veto, decision.Accepted);
        Assert.Equal(veto, decision.EchoLike);
        Assert.False(decision.PreservedNearEnd);
        Assert.False(decision.TrustedEcho);
        Assert.Equal(veto ? "render-aware-dtd-causal-echo-veto" : "render-aware-dtd-causal", decision.Reason);
    }

    [Fact]
    public void SpeechDuringPlaybackGainGuardDoesNotRaiseThePureEchoProbabilityLimit()
    {
        const int hop = 320;
        var options = new VoiceAssistantBargeInOptions();
        var bargeInTuning = new BargeInTuning { AcousticPathChangeGuardMs = 400 };
        using var dtd = new DeterministicDtdService(nearEnd: true, probability: 0.99f);
        using var detector = new RenderAwarePlaybackBargeInDetector(options, dtd, new ManualTimeProvider(), tuning: bargeInTuning);
        var render = new float[hop];
        var postAec = new float[hop];
        for (int i = 0; i < hop; i++)
        {
            render[i] = 0.15f * MathF.Sin(2f * MathF.PI * 300f * i / 16000f);
            postAec[i] = 0.30f * render[i];
        }

        for (int f = 0; f < 30; f++)
        {
            long ticks = (f + 1) * TimeSpan.TicksPerMillisecond * 20;
            var frame = new DuplexAudioFrame(
                SequenceNumber: f + 1,
                TimestampTicks: ticks,
                SampleRate: 16000,
                Channels: 1,
                FrameCount: hop,
                CaptureProcessed: true,
                RenderReference: render,
                CaptureRaw: render,
                CaptureBeforeAec: render,
                CaptureAfterAec: postAec,
                StreamEpoch: 1,
                StartSample: f * hop,
                PlaybackGain: f < 4 ? 0.25f : 1f);
            detector.Push(in frame, new RenderDelayHint(0, ticks, IsStable: true), decisionEnabled: true);
        }

        RenderAwareBargeInSnapshot snapshot = detector.GetSnapshot();
        Assert.Equal(1, snapshot.AcousticPathChangeCount);
        Assert.False(snapshot.LastObservationPathChangeGuarded);
        Assert.True(snapshot.EchoProfileReliability >= 0.75);
        Assert.True(detector.GetRecentDecision(TimeSpan.FromMilliseconds(20), minDurationMs: 20, minRms: 0).LatestFrameAccepted);
    }

    [Fact]
    public void RenderAwarePlaybackBargeInDetector_FrozenGoldenStream_RemainsDeterministic()
    {
        var options = new VoiceAssistantBargeInOptions();
        using var dtd = new DeterministicDtdService();
        using var detector = new RenderAwarePlaybackBargeInDetector(options, dtd, new ManualTimeProvider());

        const int hop = 320;
        var render = new float[hop];
        var pureEchoCapture = new float[hop];
        var pureEchoPostAec = new float[hop];
        var nearEndCapture = new float[hop];
        var nearEndPostAec = new float[hop];

        for (int i = 0; i < hop; i++)
        {
            float r = 0.15f * MathF.Sin(2f * MathF.PI * 300f * i / 16000f);
            float near = 0.25f * MathF.Sin(2f * MathF.PI * 820f * i / 16000f);
            render[i] = r;
            pureEchoCapture[i] = 0.6f * r;
            pureEchoPostAec[i] = 0.05f * r;
            nearEndCapture[i] = 0.6f * r + near;
            nearEndPostAec[i] = near;
        }

        int nearEndInEcho = 0;
        for (int f = 0; f < 12; f++)
        {
            dtd.NextProbability = 0.10f;
            dtd.NextNearEnd = false;
            long ticks = (f + 1) * TimeSpan.TicksPerMillisecond * 20;
            var frame = new DuplexAudioFrame(
                SequenceNumber: f + 1,
                TimestampTicks: ticks,
                SampleRate: 16000,
                Channels: 1,
                FrameCount: hop,
                CaptureProcessed: true,
                RenderReference: render,
                CaptureRaw: pureEchoCapture,
                CaptureBeforeAec: pureEchoCapture,
                CaptureAfterAec: pureEchoPostAec,
                StreamEpoch: 1,
                StartSample: f * hop);
            DtdProcessBatch batch = detector.Push(in frame, new RenderDelayHint(0, ticks, IsStable: true), decisionEnabled: true, echoLearningEnabled: true);
            if (batch.IsNearEndSpeech)
                nearEndInEcho++;
        }

        RenderAwareBargeInSnapshot echoSnap = detector.GetSnapshot();
        Assert.Equal(0, nearEndInEcho);
        Assert.Equal(0, echoSnap.NearEndObservationCount);
        Assert.Equal(11, echoSnap.ObservationCount);
        Assert.Equal(11, echoSnap.TrustedEchoObservationCount);

        int nearEndInDoubleTalk = 0;
        for (int f = 12; f < 22; f++)
        {
            dtd.NextProbability = 0.90f;
            dtd.NextNearEnd = true;
            long ticks = (f + 1) * TimeSpan.TicksPerMillisecond * 20;
            var frame = new DuplexAudioFrame(
                SequenceNumber: f + 1,
                TimestampTicks: ticks,
                SampleRate: 16000,
                Channels: 1,
                FrameCount: hop,
                CaptureProcessed: true,
                RenderReference: render,
                CaptureRaw: nearEndCapture,
                CaptureBeforeAec: nearEndCapture,
                CaptureAfterAec: nearEndPostAec,
                StreamEpoch: 1,
                StartSample: f * hop);
            DtdProcessBatch batch = detector.Push(in frame, new RenderDelayHint(0, ticks, IsStable: true), decisionEnabled: true, echoLearningEnabled: true);
            if (batch.IsNearEndSpeech)
                nearEndInDoubleTalk++;
        }

        RenderAwareBargeInSnapshot dtSnap = detector.GetSnapshot();
        Assert.Equal(10, nearEndInDoubleTalk);
        Assert.Equal(10, dtSnap.NearEndObservationCount);
        Assert.Equal(21, dtSnap.ObservationCount);
        Assert.True(dtSnap.LatestNearEndSpeech);
        Assert.Equal(0.90f, dtSnap.LatestProbability);
    }
}
