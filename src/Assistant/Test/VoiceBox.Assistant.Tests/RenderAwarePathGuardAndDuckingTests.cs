using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.BargeIn.Policies;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Controllers;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Models;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Policies;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.State;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.DTD.RenderAware;
using VoiceBox.DTD.RenderAware.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class RenderAwarePathGuardAndDuckingTests
{
    [Fact]
    public void AcousticPathChangeGuard_DuckAndRestore_DoesNotTriggerGuard()
    {
        var guard = new AcousticPathChangeGuard(guardSamples: 8000);

        Assert.False(guard.ObservePlaybackGain(1.0f, currentSample: 0));
        Assert.False(guard.ObservePlaybackGain(0.15f, currentSample: 320));
        Assert.False(guard.ObservePlaybackGain(1.0f, currentSample: 640));
        Assert.False(guard.ObservePlaybackGain(0.0f, currentSample: 960));
        Assert.False(guard.ObservePlaybackGain(1.0f, currentSample: 1280));
        Assert.Equal(0, guard.ChangeCount);
        Assert.False(guard.IsActiveAt(1280));
    }

    [Fact]
    public void AcousticPathChangeGuard_VolumeIncreaseAbovePreviousPeak_TriggersGuard()
    {
        var guard = new AcousticPathChangeGuard(guardSamples: 8000);

        Assert.False(guard.ObservePlaybackGain(0.25f, currentSample: 0));
        // Small step (< 6 dB) does not fire yet, and does not advance the peak reference.
        Assert.False(guard.ObservePlaybackGain(0.35f, currentSample: 320));
        // Crossing >= 6 dB above the 0.25 reference triggers the guard.
        Assert.True(guard.ObservePlaybackGain(0.55f, currentSample: 640));
        Assert.Equal(1, guard.ChangeCount);
        Assert.Equal("playback-gain-change", guard.LastReason);
        Assert.True(guard.IsActiveAt(640));

        // After reset, unmuting from silence also triggers the guard.
        guard.Reset();
        Assert.False(guard.ObservePlaybackGain(0.0f, currentSample: 0));
        Assert.True(guard.ObservePlaybackGain(0.5f, currentSample: 320));
        Assert.Equal(1, guard.ChangeCount);
    }

    [Fact]
    public void RenderAwareDtdEvidencePolicy_LowSerDoubleTalkWithHighPreAecCorrelation_PreservesNearEndWithoutPathChange()
    {
        var policy = new RenderAwareDtdEvidencePolicy(decisionThreshold: 0.55f);
        var profile = new RuntimeEchoProfileSnapshot(
            Reliability: 0.90,
            TrustedEchoDurationMs: 600,
            RelevantEchoDurationMs: 600,
            PredictedCaptureRms: 0.08,
            PredictedPostAecRms: 0.015,
            PredictedResidualRatio: 0.20,
            PureEchoSmoothedProbabilityUpper: 0.18f);

        // During low/mid-SER double-talk, raw mic correlation with render stays high (0.78),
        // while AEC3 continues cancelling the linear echo so post-AEC correlation stays low (0.09).
        var doubleTalk = new RenderAwareDtdFrameEvidence(
            DecisionEnabled: true,
            EchoLearningEnabled: true,
            IsNearEndSpeech: true,
            Probability: 0.88f,
            SmoothedProbability: 0.84f,
            CaptureRms: 0.14,
            RenderRms: 0.12,
            RenderCorrelation: 0.78,
            AlignmentConfidence: 0.95,
            HasPostAecEvidence: true,
            PostAecRms: 0.09,
            PostAecResidualRatio: 0.64,
            PostAecRenderCorrelation: 0.09);

        RenderAwareDtdEvidenceDecision decision = policy.Evaluate(in doubleTalk, in profile);

        Assert.True(decision.Accepted);
        Assert.True(decision.PreservedNearEnd);
        Assert.False(decision.AcousticPathChange);
        Assert.False(decision.EchoLike);
    }

    [Fact]
    public void RenderAwareDtdEvidencePolicy_UncancelledPostAecEchoBreak_TriggersPathChange()
    {
        var policy = new RenderAwareDtdEvidencePolicy(decisionThreshold: 0.55f);
        var profile = new RuntimeEchoProfileSnapshot(
            Reliability: 0.90,
            TrustedEchoDurationMs: 600,
            RelevantEchoDurationMs: 600,
            PredictedCaptureRms: 0.08,
            PredictedPostAecRms: 0.015,
            PredictedResidualRatio: 0.20,
            PureEchoSmoothedProbabilityUpper: 0.18f);

        var pathBreak = new RenderAwareDtdFrameEvidence(
            DecisionEnabled: true,
            EchoLearningEnabled: true,
            IsNearEndSpeech: true,
            Probability: 0.70f,
            SmoothedProbability: 0.68f,
            CaptureRms: 0.14,
            RenderRms: 0.12,
            RenderCorrelation: 0.72,
            AlignmentConfidence: 0.95,
            HasPostAecEvidence: true,
            PostAecRms: 0.09,
            PostAecResidualRatio: 0.64,
            PostAecRenderCorrelation: 0.58);

        RenderAwareDtdEvidenceDecision decision = policy.Evaluate(in pathBreak, in profile);

        Assert.True(decision.AcousticPathChange);
        Assert.False(decision.PreservedNearEnd);
    }

    [Fact]
    public void PlaybackDuckingPolicy_RequiresTwoAcceptedFramesForOnset_AndHoldsDuringSpeech()
    {
        var policy = new PlaybackDuckingPolicy();
        var frame1 = CreateFrame(seq: 1, startSample: 0);
        var oneFrameDecision = CreateDecision(acceptedFrames: 1, acceptedMs: 20, endSample: 320);

        PlaybackDuckingPolicy.CommandBatch first = policy.Update(in frame1, in oneFrameDecision, confirmationPending: false, ownerTurnId: 1, duckGain: 0.15f, releaseMs: 200);
        Assert.True(first.IsEmpty);
        Assert.False(policy.IsDucked);

        var frame2 = CreateFrame(seq: 2, startSample: 320);
        var twoFrameDecision = CreateDecision(acceptedFrames: 2, acceptedMs: 40, endSample: 640);
        PlaybackDuckingPolicy.CommandBatch second = policy.Update(in frame2, in twoFrameDecision, confirmationPending: false, ownerTurnId: 1, duckGain: 0.15f, releaseMs: 200);
        Assert.Equal(PlaybackDuckingPolicy.Kind.Duck, second.Second.Kind);
        Assert.True(policy.IsDucked);

        // Once ducked, a single accepted frame continues holding the duck cleanly.
        var frame3 = CreateFrame(seq: 3, startSample: 640);
        var holdDecision = CreateDecision(acceptedFrames: 1, acceptedMs: 20, endSample: 960);
        PlaybackDuckingPolicy.CommandBatch third = policy.Update(in frame3, in holdDecision, confirmationPending: false, ownerTurnId: 1, duckGain: 0.15f, releaseMs: 200);
        Assert.True(third.IsEmpty);
        Assert.True(policy.IsDucked);
    }

    [Fact]
    public void RenderAwarePlaybackBargeInDetector_DuckRestoreDuringDoubleTalk_DoesNotWipeAccumulatedDecision()
    {
        const int hop = 320;
        var options = new VoiceAssistantRenderAwareDtdOptions
        {
            AcousticPathChangeGuardMs = 500,
        };
        using var dtd = new StubNearEndDtd();
        using var detector = new RenderAwarePlaybackBargeInDetector(options, new VoiceAssistantRenderAlignmentOptions(), dtd);

        var render = new float[hop];
        var near = new float[hop];
        for (int i = 0; i < hop; i++)
        {
            render[i] = 0.12f * MathF.Sin(2f * MathF.PI * 300f * i / 16000f);
            near[i] = 0.25f * MathF.Sin(2f * MathF.PI * 820f * i / 16000f);
        }

        // Start playback at 1.0, duck briefly to 0.15, then restore to 1.0 while near-end speech continues.
        for (int f = 0; f < 16; f++)
        {
            float gain = f is >= 4 and <= 6 ? 0.15f : 1.0f;
            var scaledRender = new float[hop];
            var mic = new float[hop];
            for (int i = 0; i < hop; i++)
            {
                scaledRender[i] = render[i] * gain;
                mic[i] = scaledRender[i] * 0.5f + near[i];
            }

            long ticks = (f + 1) * TimeSpan.TicksPerMillisecond * 20;
            var frame = new DuplexAudioFrame(
                SequenceNumber: f + 1,
                TimestampTicks: ticks,
                SampleRate: 16000,
                Channels: 1,
                FrameCount: hop,
                CaptureProcessed: true,
                RenderReference: scaledRender,
                CaptureRaw: mic,
                CaptureBeforeAec: mic,
                CaptureAfterAec: near,
                StreamEpoch: 1,
                StartSample: f * hop,
                PlaybackGain: gain);
            detector.Push(in frame, new RenderDelayHint(0, ticks, IsStable: true), decisionEnabled: true);
        }

        RenderAwareBargeInSnapshot snapshot = detector.GetSnapshot();
        Assert.Equal(0, snapshot.AcousticPathChangeCount);
        Assert.False(snapshot.AcousticPathChangeGuardActive);
        BargeInDecision decision = detector.GetRecentDecision(TimeSpan.FromMilliseconds(360), minDurationMs: 180, minRms: 0.03f);
        Assert.Equal(BargeInAction.Interrupt, decision.Action);
    }

    private static DuplexAudioFrame CreateFrame(long seq, long startSample)
    {
        var silence = new float[320];
        return new DuplexAudioFrame(
            SequenceNumber: seq,
            TimestampTicks: seq * TimeSpan.TicksPerMillisecond * 20,
            SampleRate: 16000,
            Channels: 1,
            FrameCount: 320,
            CaptureProcessed: true,
            RenderReference: silence,
            CaptureRaw: silence,
            CaptureBeforeAec: silence,
            CaptureAfterAec: silence,
            StreamEpoch: 1,
            StartSample: startSample,
            PlaybackGain: 1.0f);
    }

    private static BargeInDecision CreateDecision(int acceptedFrames, double acceptedMs, long endSample)
        => new(
            BargeInAction.Continue,
            FrameCount: acceptedFrames,
            AcceptedFrameCount: acceptedFrames,
            RejectedFrameCount: 0,
            EchoLikeFrameCount: 0,
            TotalDurationMs: acceptedMs,
            AcceptedDurationMs: acceptedMs,
            RequiredDurationMs: 180,
            ScoreDurationMs: acceptedMs,
            PeakScoreDurationMs: acceptedMs,
            LastFrameRms: 0.1,
            LastRequiredRms: 0.03,
            MinRequiredRms: 0.03,
            MaxRequiredRms: 0.03,
            Reason: "insufficient-score-duration",
            StreamEpoch: 1,
            StartSample: 0,
            EndSampleExclusive: endSample,
            HasDiscontinuity: false,
            LatestFrameAccepted: true);

    private sealed class StubNearEndDtd : IRenderAwareDtdService
    {
        private long _frameIndex;
        public int HopLength => 320;
        public int WindowLength => 640;
        public uint SampleRate => 16000;
        public uint ChannelCount => 1;

        public RenderAwareDtdObservation? Process(ReadOnlySpan<float> microphone, ReadOnlySpan<float> render, uint channels, uint sampleRate)
        {
            _frameIndex++;
            if (_frameIndex == 1)
                return null;
            return new RenderAwareDtdObservation(0.92f, 0.92f, true, _frameIndex - 1, TimeSpan.FromMilliseconds((_frameIndex - 1) * 20), TimeSpan.FromMilliseconds(20));
        }

        public void Reset() => _frameIndex = 0;
        public void Dispose() { }
    }
}
