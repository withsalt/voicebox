using VoiceBox.Assistant.Capabilities.Wakeup.Models;
using VoiceBox.Assistant.Capabilities.Wakeup.Policies;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Assistant.CoreDomain.Text;
using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.WakeupService.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class WakeupTimelineAndOnsetRecoveryTests
{
    private const int SampleRate = 16000;

    [Fact]
    public void WakeupPreRollTimeline_ComputeReplaySegment_ReplaysStrictlyAfterWakeEndAcrossWrapAndTrailing()
    {
        // Arrange (migrated from WakeupAndRecognitionPerformanceTests)
        var timeline = new WakeupPreRollTimeline(preRollSamples: 8000, sampleRate: SampleRate, channels: 1, speakerLeadInMs: 100, postWakeTailGuardMs: 100);
        var origin = new CaptureRange(1, 0, 0, 1000, 1000, 0);
        timeline.SetOrigin(in origin);

        var track = new AudioTrack(16_000);
        var stream = new float[12_400];
        for (int i = 0; i < stream.Length; i++)
            stream[i] = i;

        for (int pos = 0; pos < 12_000; pos += 400)
        {
            var seg = new AudioSegment(1, 1000 + pos, 1000 + pos + 400);
            track.Write(stream.AsSpan(pos, 400), in seg);
            timeline.AdvancePreRollFloor(seg.EndSampleExclusive);
        }

        var tailSeg = new AudioSegment(1, 13_000, 13_400);
        track.Write(stream.AsSpan(12_000, 400), in tailSeg);

        // Act & Assert 1: Standard post-wake replay window.
        var wakeup = new WakeupEventArgs("小木小木", 90, 50, durationMs: 300, startTimeMs: 200);
        AudioSegment replaySeg = timeline.ComputeReplaySegment(13_000, 13_400, wakeup);
        float[] replay = ReadSegment(track, replaySeg);
        Assert.Equal(2800, replay.Length);
        Assert.Equal(9600f, replay[0]);
        Assert.Equal(12399f, replay[^1]);

        // Act & Assert 2: Full pre-roll floor anchored at preRollEnd - 8000 = 5000.
        var boundaryWakeup = new WakeupEventArgs("小木小木", 90, 50, durationMs: 100, startTimeMs: 60);
        AudioSegment boundarySeg = timeline.ComputeReplaySegment(13_000, 13_400, boundaryWakeup);
        Assert.Equal(new AudioSegment(1, 5160, 13_400), boundarySeg);
        float[] boundaryReplay = ReadSegment(track, boundarySeg);
        Assert.Equal(4160f, boundaryReplay[0]);
        Assert.Equal(12399f, boundaryReplay[^1]);

        // Act & Assert 3: Trailing-only post-wake audio.
        var zeroGuardTimeline = new WakeupPreRollTimeline(
            preRollSamples: 8000,
            sampleRate: SampleRate,
            channels: 1,
            speakerLeadInMs: 100,
            postWakeTailGuardMs: 0);
        zeroGuardTimeline.SetOrigin(in origin);
        zeroGuardTimeline.AdvancePreRollFloor(1400);
        var lateWakeup = new WakeupEventArgs("小木小木", 90, 50, durationMs: 20, startTimeMs: 10);
        Assert.Equal(new AudioSegment(1, 1480, 1800), zeroGuardTimeline.ComputeReplaySegment(1400, 1800, lateWakeup));

        // Act & Assert 4: Pure wakeup with no trailing audio -> Empty.
        var pureWakeup = new WakeupEventArgs("小木小木", 90, 50, durationMs: 300, startTimeMs: 400);
        Assert.Equal(AudioSegment.Empty, timeline.ComputeReplaySegment(13_000, 13_400, pureWakeup));

        // Act & Assert 5: Wrapped ring-buffer read across physical wrap boundary.
        var wrapTrack = new AudioTrack(8_000);
        timeline.ClearForDiscontinuity(in origin);
        for (int pos = 0; pos < 11_000; pos += 500)
        {
            var seg = new AudioSegment(1, 1000 + pos, 1000 + pos + 500);
            wrapTrack.Write(stream.AsSpan(pos, 500), in seg);
            timeline.AdvancePreRollFloor(seg.EndSampleExclusive);
        }

        var wrapTail = new AudioSegment(1, 12_000, 12_300);
        wrapTrack.Write(stream.AsSpan(11_000, 300), in wrapTail);
        var wrappedWakeup = new WakeupEventArgs("小木小木", 90, 50, durationMs: 200, startTimeMs: 200);
        float[] wrappedReplay = ReadSegment(wrapTrack, timeline.ComputeReplaySegment(12_000, 12_300, wrappedWakeup));
        Assert.Equal(3300, wrappedReplay.Length);
        for (int i = 0; i < wrappedReplay.Length; i++)
            Assert.Equal(8000f + i, wrappedReplay[i]);
    }

    [Fact]
    public void WakeupPreRollTimeline_ComputeClampedWakeEndCaptureSample_ClampsCausalAndNegativeBounds()
    {
        var timeline = new WakeupPreRollTimeline(preRollSamples: 8000, sampleRate: SampleRate, channels: 1, speakerLeadInMs: 100, postWakeTailGuardMs: 100);
        Assert.Equal(1234L, timeline.ComputeClampedWakeEndCaptureSample(new WakeupEventArgs("小木小木", 90, 50, 400, 0), 1234L));

        var origin = new CaptureRange(1, 0, 0, 1000, 1000, 0);
        timeline.SetOrigin(in origin);

        var normalWake = new WakeupEventArgs("小木小木", 90, 50, durationMs: 300, startTimeMs: 200);
        Assert.Equal(9000L, timeline.ComputeClampedWakeEndCaptureSample(normalWake, captureEndSample: 13_000));

        var endTriggeredWake = new WakeupEventArgs("小木小木", 90, 50, durationMs: 80, startTimeMs: 750);
        Assert.Equal(13_000L, timeline.ComputeClampedWakeEndCaptureSample(endTriggeredWake, captureEndSample: 13_000));

        var negativeStart = new WakeupEventArgs("小木小木", 90, 50, durationMs: 100, startTimeMs: -50);
        Assert.Equal(1000L, timeline.ComputeWakeStartCaptureSample(negativeStart));
        Assert.Equal(500L, timeline.ComputeClampedWakeEndCaptureSample(normalWake, captureEndSample: 500));
    }

    [Theory]
    [InlineData("", "小木小木", true)]
    [InlineData("   ", "小木小木", true)]
    [InlineData("。。。", "小木小木", true)]
    [InlineData("嗯", "小木小木", true)]
    [InlineData("啊", "小木小木", true)]
    [InlineData("uh", "小木小木", true)]
    [InlineData("木", "小木小木", true)]
    [InlineData("小木", "小木小木", true)]
    [InlineData("木小木", "小木小木", true)]
    [InlineData("小木，小木。", "小木小木", true)]
    [InlineData("小智", "你好小智", true)]
    [InlineData("你好", "你好小智", false)]
    [InlineData("停", "小木小木", false)]
    [InlineData("关灯", "小木小木", false)]
    [InlineData("再见", "小木小木", false)]
    [InlineData("今天天气怎么样", "小木小木", false)]
    [InlineData("嗯，今天天气怎么样", "小木小木", false)]
    [InlineData("今天天气怎么样", "", false)]
    [InlineData("木", null, false)]
    public void ShouldNormalizeWakeupFollowUpText_VariousInputs_MatchesExpected(string text, string? keyword, bool expected)
        => Assert.Equal(expected, TranscriptTextRules.ShouldNormalizeWakeupFollowUpText(text, keyword));

    [Fact]
    public void WakeupOnsetRecovery_StopClosureBeforeWakeEnd_BacktracksToClosureValley()
    {
        var track = new AudioTrack(Ms(2000));
        float[] pcm = ConcatRuns((0.08f, Ms(370)), (0.010f, Ms(10)), (0.09f, Ms(160)));
        _ = track.Write(pcm, new AudioSegment(1, 0, pcm.Length));
        WakeupFollowUp followUp = MakeFollowUp(wakeEndMs: 400, durationMs: 400, replayStartMs: 460);
        var speechSeg = new AudioSegment(1, Ms(460), Ms(540));

        Assert.Equal(Ms(370), WakeupOnsetRecovery.RecoverStartSample(track, in followUp, in speechSeg, SampleRate, channels: 1));
    }

    [Fact]
    public void WakeupOnsetRecovery_ShortSilencePauseBeforeReplayStart_StopsInSilenceLeadWithoutReenteringWakeWord()
    {
        var track = new AudioTrack(Ms(2000));
        float[] pcm = ConcatRuns((0.08f, Ms(400)), (0f, Ms(50)), (0.09f, Ms(100)));
        _ = track.Write(pcm, new AudioSegment(1, 0, pcm.Length));
        WakeupFollowUp followUp = MakeFollowUp(wakeEndMs: 400, durationMs: 400, replayStartMs: 460);
        var speechSeg = new AudioSegment(1, Ms(460), Ms(540));

        long recovered = WakeupOnsetRecovery.RecoverStartSample(track, in followUp, in speechSeg, SampleRate, channels: 1);

        Assert.Equal(Ms(420), recovered);
        Assert.True(recovered > Ms(400));
    }

    [Fact]
    public void WakeupOnsetRecovery_SofterWakeWordBeforeLouderCommand_StartsAtStepOnset()
    {
        var track = new AudioTrack(Ms(2000));
        float[] pcm = ConcatRuns((0.02f, Ms(380)), (0.10f, Ms(160)));
        _ = track.Write(pcm, new AudioSegment(1, 0, pcm.Length));
        WakeupFollowUp followUp = MakeFollowUp(wakeEndMs: 400, durationMs: 400, replayStartMs: 460);
        var speechSeg = new AudioSegment(1, Ms(460), Ms(540));

        Assert.Equal(Ms(380), WakeupOnsetRecovery.RecoverStartSample(track, in followUp, in speechSeg, SampleRate, channels: 1));
    }

    [Fact]
    public void WakeupOnsetRecovery_ContinuousVowelWithoutValley_FallsBackToWakeEnd()
    {
        var track = new AudioTrack(Ms(2000));
        float[] pcm = ConcatRuns((0.08f, Ms(540)));
        _ = track.Write(pcm, new AudioSegment(1, 0, pcm.Length));
        WakeupFollowUp followUp = MakeFollowUp(wakeEndMs: 400, durationMs: 400, replayStartMs: 460);
        var speechSeg = new AudioSegment(1, Ms(460), Ms(540));

        Assert.Equal(Ms(400), WakeupOnsetRecovery.RecoverStartSample(track, in followUp, in speechSeg, SampleRate, channels: 1));
    }

    [Fact]
    public void WakeupOnsetRecovery_DecayingWakeTailIntoSoftBreath_DoesNotPullBackTailEnergy()
    {
        var track = new AudioTrack(Ms(2000));
        float[] pcm = ConcatRuns((0.15f, Ms(400)), (0.08f, Ms(60)), (0.022f, Ms(100)));
        _ = track.Write(pcm, new AudioSegment(1, 0, pcm.Length));
        WakeupFollowUp followUp = MakeFollowUp(wakeEndMs: 400, durationMs: 400, replayStartMs: 460);
        var speechSeg = new AudioSegment(1, Ms(460), Ms(540));

        Assert.Equal(Ms(460), WakeupOnsetRecovery.RecoverStartSample(track, in followUp, in speechSeg, SampleRate, channels: 1));
    }

    [Fact]
    public void WakeupOnsetRecovery_GentleDipAfterWakeEnd_SnapsToPostWakeDip()
    {
        var track = new AudioTrack(Ms(2000));
        float[] pcm = ConcatRuns((0.08f, Ms(430)), (0.04f, Ms(10)), (0.08f, Ms(100)));
        _ = track.Write(pcm, new AudioSegment(1, 0, pcm.Length));
        WakeupFollowUp followUp = MakeFollowUp(wakeEndMs: 400, durationMs: 400, replayStartMs: 460);
        var speechSeg = new AudioSegment(1, Ms(460), Ms(540));

        Assert.Equal(Ms(430), WakeupOnsetRecovery.RecoverStartSample(track, in followUp, in speechSeg, SampleRate, channels: 1));
    }

    [Theory]
    [InlineData(130, true)]
    [InlineData(131, false)]
    [InlineData(200, false)]
    public void WakeupOnsetRecovery_ImmediateOnsetWindowBoundary_MatchesExpected(int detectDeltaMs, bool shouldRecover)
    {
        var track = new AudioTrack(Ms(2000));
        float[] pcm = ConcatRuns((0.08f, Ms(380)), (0.005f, Ms(10)), (0.09f, Ms(300)));
        _ = track.Write(pcm, new AudioSegment(1, 0, pcm.Length));
        WakeupFollowUp followUp = MakeFollowUp(wakeEndMs: 400, durationMs: 400, replayStartMs: 460);
        var speechSeg = new AudioSegment(1, Ms(460), Ms(460 + detectDeltaMs));

        long recovered = WakeupOnsetRecovery.RecoverStartSample(track, in followUp, in speechSeg, SampleRate, channels: 1);
        Assert.Equal(shouldRecover ? Ms(380) : Ms(460), recovered);
    }

    [Fact]
    public void WakeupOnsetRecovery_BoundaryGuards_ReturnsOriginalStartWithoutThrowing()
    {
        var track = new AudioTrack(Ms(1000));
        float[] pcm = ConcatRuns((0.08f, Ms(380)), (0.004f, Ms(10)), (0.09f, Ms(200)));
        _ = track.Write(pcm, new AudioSegment(1, 0, pcm.Length));
        WakeupFollowUp followUp = MakeFollowUp(wakeEndMs: 400, durationMs: 400, replayStartMs: 460);
        var speechSeg = new AudioSegment(1, Ms(460), Ms(540));

        Assert.Equal(Ms(460), WakeupOnsetRecovery.RecoverStartSample(null, in followUp, in speechSeg, SampleRate, 1));
        Assert.Equal(Ms(460), WakeupOnsetRecovery.RecoverStartSample(track, in followUp, in speechSeg, 0, 1));
        Assert.Equal(Ms(480), WakeupOnsetRecovery.RecoverStartSample(track, in followUp, new AudioSegment(1, Ms(480), Ms(560)), SampleRate, 1));
        Assert.Equal(Ms(460), WakeupOnsetRecovery.RecoverStartSample(track, in followUp, new AudioSegment(2, Ms(460), Ms(540)), SampleRate, 1));

        var silentTrack = new AudioTrack(Ms(1000));
        _ = silentTrack.Write(new float[Ms(600)], new AudioSegment(1, 0, Ms(600)));
        Assert.Equal(Ms(460), WakeupOnsetRecovery.RecoverStartSample(silentTrack, in followUp, in speechSeg, SampleRate, 1));

        WakeupFollowUp zeroDuration = followUp with { Duration = TimeSpan.Zero };
        Assert.Equal(Ms(400), WakeupOnsetRecovery.RecoverStartSample(track, in zeroDuration, in speechSeg, SampleRate, 1));

        var smallTrack = new AudioTrack(Ms(150));
        _ = smallTrack.Write(pcm[..Ms(570)], new AudioSegment(1, 0, Ms(570)));
        Assert.Equal(Ms(420), smallTrack.GetBounds().RetainedStartSample);
        long clamped = WakeupOnsetRecovery.RecoverStartSample(smallTrack, in followUp, in speechSeg, SampleRate, 1);
        Assert.True(clamped >= Ms(420) && clamped <= Ms(460), $"Expected clamped start in [420ms, 460ms], got {clamped}");
    }

    [Fact]
    public void WakeupOnsetRecovery_Non16kHzStereoFormat_ScalesSampleOffsetsCorrectly()
    {
        const int sr = 48000;
        const int ch = 2;
        static int StereoMs(int ms) => sr * ch * ms / 1000;

        var track = new AudioTrack(StereoMs(1000));
        float[] pcm = ConcatRuns((0.08f, StereoMs(370)), (0.004f, StereoMs(10)), (0.09f, StereoMs(160)));
        _ = track.Write(pcm, new AudioSegment(1, 0, pcm.Length));
        var followUp = new WakeupFollowUp(
            Id: 1,
            WakeupGeneration: 1,
            AdmissionEpoch: 0,
            Keyword: "小木小木",
            Duration: TimeSpan.FromMilliseconds(400),
            UserId: null,
            StreamEpoch: 1,
            WakeEndSample: StereoMs(400),
            DeadlineSample: StereoMs(1100),
            SeamlessAuthEndSample: StereoMs(900),
            ReplayStartSample: StereoMs(460));
        var speechSeg = new AudioSegment(1, StereoMs(460), StereoMs(540));

        Assert.Equal(StereoMs(370), WakeupOnsetRecovery.RecoverStartSample(track, in followUp, in speechSeg, sr, ch));
    }

    private static int Ms(int milliseconds) => SampleRate * milliseconds / 1000;

    private static float[] ConcatRuns(params (float Amplitude, int Length)[] runs)
    {
        int total = 0;
        for (int i = 0; i < runs.Length; i++)
            total += runs[i].Length;
        var result = new float[total];
        int offset = 0;
        for (int i = 0; i < runs.Length; i++)
        {
            if (runs[i].Amplitude != 0f)
                Array.Fill(result, runs[i].Amplitude, offset, runs[i].Length);
            offset += runs[i].Length;
        }

        return result;
    }

    private static WakeupFollowUp MakeFollowUp(int wakeEndMs, int durationMs, int replayStartMs)
        => new(
            Id: 1,
            WakeupGeneration: 1,
            AdmissionEpoch: 0,
            Keyword: "小木小木",
            Duration: TimeSpan.FromMilliseconds(durationMs),
            UserId: null,
            StreamEpoch: 1,
            WakeEndSample: Ms(wakeEndMs),
            DeadlineSample: Ms(wakeEndMs + 700),
            SeamlessAuthEndSample: Ms(wakeEndMs + 500),
            ReplayStartSample: Ms(replayStartMs));

    private static float[] ReadSegment(AudioTrack track, AudioSegment segment)
    {
        var buffer = new float[segment.Length];
        Assert.True(track.TryReadRange(in segment, 0, buffer, out int read, out AudioReadStatus status));
        Assert.Equal(AudioReadStatus.Ok, status);
        Assert.Equal(buffer.Length, read);
        return buffer;
    }
}
