using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Controllers;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Models;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Policies;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.DTD.RenderAware;
using VoiceBox.DTD.RenderAware.Models;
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

        // 1. Pure bootstrap echo with low post-AEC residual is vetoed and marked trusted echo.
        var pureEcho = new RenderAwareDtdFrameEvidence(
            DecisionEnabled: true,
            EchoLearningEnabled: true,
            IsNearEndSpeech: false,
            Probability: 0.12f,
            SmoothedProbability: 0.14f,
            CaptureRms: 0.08,
            RenderRms: 0.12,
            RenderCorrelation: 0.80,
            AlignmentConfidence: 0.90,
            HasPostAecEvidence: true,
            PostAecRms: 0.01,
            PostAecResidualRatio: 0.12,
            PostAecRenderCorrelation: 0.35);
        RenderAwareDtdEvidenceDecision d1 = policy.Evaluate(in pureEcho, in unreliable);
        Assert.False(d1.Accepted);
        Assert.True(d1.EchoLike);
        Assert.False(d1.PreservedNearEnd);
        Assert.True(d1.TrustedEcho);
        Assert.False(d1.AcousticPathChange);
        Assert.Equal("render-aware-dtd-causal-echo-veto", d1.Reason);

        // 2. Strong near-end speech breaking reliable echo envelope with low correlation is preserved.
        var preservedSpeech = new RenderAwareDtdFrameEvidence(
            DecisionEnabled: true,
            EchoLearningEnabled: true,
            IsNearEndSpeech: true,
            Probability: 0.85f,
            SmoothedProbability: 0.80f,
            CaptureRms: 0.22,
            RenderRms: 0.10,
            RenderCorrelation: 0.15,
            AlignmentConfidence: 0.90,
            HasPostAecEvidence: true,
            PostAecRms: 0.18,
            PostAecResidualRatio: 0.82,
            PostAecRenderCorrelation: 0.10);
        RenderAwareDtdEvidenceDecision d2 = policy.Evaluate(in preservedSpeech, in reliable);
        Assert.True(d2.Accepted);
        Assert.False(d2.EchoLike);
        Assert.True(d2.PreservedNearEnd);
        Assert.False(d2.TrustedEcho);
        Assert.False(d2.AcousticPathChange);
        Assert.Equal("render-aware-dtd-causal-preserved-nearend", d2.Reason);

        // 3. Envelope break with high render correlation signals acoustic path change (not preserved near-end).
        var pathChange = preservedSpeech with { RenderCorrelation = 0.72, PostAecRenderCorrelation = 0.65, Probability = 0.62f, SmoothedProbability = 0.60f };
        RenderAwareDtdEvidenceDecision d3 = policy.Evaluate(in pathChange, in reliable);
        Assert.True(d3.AcousticPathChange);
        Assert.False(d3.PreservedNearEnd);
        Assert.False(d3.TrustedEcho);

        // 4. Current baseline behavior for learnedEcho with PredictedResidualRatio=0.25 (bug #1 intentionally frozen until post-refactor).
        var highResidualEcho = new RenderAwareDtdFrameEvidence(
            DecisionEnabled: true,
            EchoLearningEnabled: true,
            IsNearEndSpeech: false,
            Probability: 0.25f,
            SmoothedProbability: 0.24f,
            CaptureRms: 0.08,
            RenderRms: 0.12,
            RenderCorrelation: 0.75,
            AlignmentConfidence: 0.90,
            HasPostAecEvidence: true,
            PostAecRms: 0.024,
            PostAecResidualRatio: 0.30,
            PostAecRenderCorrelation: 0.55);
        RenderAwareDtdEvidenceDecision d4 = policy.Evaluate(in highResidualEcho, in reliable);
        Assert.False(d4.Accepted);
        Assert.False(d4.EchoLike);
        Assert.True(d4.TrustedEcho);
    }

    [Fact]
    public void RenderAwarePlaybackBargeInDetector_FrozenGoldenStream_RemainsDeterministic()
    {
        var dtdOptions = new VoiceAssistantRenderAwareDtdOptions();
        var alignmentOptions = new VoiceAssistantRenderAlignmentOptions();
        using var dtd = new DeterministicStubDtdService();
        using var detector = new RenderAwarePlaybackBargeInDetector(dtdOptions, alignmentOptions, dtd);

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

        // Phase A: 12 pure-echo hops (240ms) -> zero near-end observations, echo learning progresses.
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
        Assert.Equal(10, echoSnap.ObservationCount);
        Assert.Equal(10, echoSnap.TrustedEchoObservationCount);

        // Phase B: 10 strong near-end double-talk hops (200ms) -> deterministic positive confirmation.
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
        Assert.Equal(20, dtSnap.ObservationCount);
        Assert.True(dtSnap.LatestNearEndSpeech);
        Assert.Equal(0.90f, dtSnap.LatestProbability);
    }

    private sealed class DeterministicStubDtdService : IRenderAwareDtdService
    {
        private long _frameIndex;
        public float NextProbability { get; set; }
        public bool NextNearEnd { get; set; }
        public int HopLength => 320;
        public int WindowLength => 640;
        public uint SampleRate => 16000;
        public uint ChannelCount => 1;

        public RenderAwareDtdObservation? Process(ReadOnlySpan<float> microphone, ReadOnlySpan<float> render, uint channels, uint sampleRate)
        {
            _frameIndex++;
            if (_frameIndex == 1)
                return null;
            return new RenderAwareDtdObservation(
                NextProbability,
                NextProbability,
                NextNearEnd,
                _frameIndex - 1,
                TimeSpan.FromMilliseconds((_frameIndex - 1) * 20),
                TimeSpan.FromMilliseconds(20));
        }

        public void Reset() => _frameIndex = 0;
        public void Dispose() { }
    }
}
