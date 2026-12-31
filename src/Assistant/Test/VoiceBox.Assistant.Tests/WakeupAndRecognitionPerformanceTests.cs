using System.Diagnostics;
using VoiceBox.Assistant.Capabilities.Wakeup.Models;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.CoreDomain.Text;
using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.WakeupService.Models;
using Xunit;
using Xunit.Abstractions;

namespace VoiceBox.Assistant.Tests;

public sealed class WakeupAndRecognitionPerformanceTests(ITestOutputHelper output)
{
    [Fact]
    public void WakeupPreRollTimeline_ComputeReplaySegment_ReplaysStrictlyAfterWakeEndAcrossWrapAndTrailing()
    {
        const int sr = 16000;
        var timeline = new WakeupPreRollTimeline(preRollSamples: 8000, sampleRate: sr, channels: 1, speakerLeadInMs: 100, postWakeTailGuardMs: 100);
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

        var wakeup = new WakeupEventArgs("小木小木", 90, 50, durationMs: 300, startTimeMs: 200);
        AudioSegment replaySeg = timeline.ComputeReplaySegment(13_000, 13_400, wakeup);
        float[] replay = ReadSegment(track, replaySeg);
        Assert.Equal(2800, replay.Length);
        Assert.Equal(9600f, replay[0]);
        Assert.Equal(12399f, replay[^1]);

        var boundaryWakeup = new WakeupEventArgs("小木小木", 90, 50, durationMs: 100, startTimeMs: 60);
        AudioSegment boundarySeg = timeline.ComputeReplaySegment(13_000, 13_400, boundaryWakeup);
        Assert.Equal(new AudioSegment(1, 5160, 13_400), boundarySeg);
        float[] boundaryReplay = ReadSegment(track, boundarySeg);
        Assert.Equal(4160f, boundaryReplay[0]);
        Assert.Equal(12399f, boundaryReplay[^1]);

        var zeroGuardTimeline = new WakeupPreRollTimeline(preRollSamples: 8000, sampleRate: sr, channels: 1, speakerLeadInMs: 100, postWakeTailGuardMs: 0);
        zeroGuardTimeline.SetOrigin(in origin);
        zeroGuardTimeline.AdvancePreRollFloor(1400);
        var lateWakeup = new WakeupEventArgs("小木小木", 90, 50, durationMs: 20, startTimeMs: 10);
        AudioSegment trailingOnlySeg = zeroGuardTimeline.ComputeReplaySegment(1400, 1800, lateWakeup);
        Assert.Equal(new AudioSegment(1, 1480, 1800), trailingOnlySeg);

        var pureWakeup = new WakeupEventArgs("小木小木", 90, 50, durationMs: 300, startTimeMs: 400);
        Assert.Equal(AudioSegment.Empty, timeline.ComputeReplaySegment(13_000, 13_400, pureWakeup));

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
        AudioSegment wrappedSeg = timeline.ComputeReplaySegment(12_000, 12_300, wrappedWakeup);
        float[] wrappedReplay = ReadSegment(wrapTrack, wrappedSeg);
        Assert.Equal(3300, wrappedReplay.Length);
        for (int i = 0; i < wrappedReplay.Length; i++)
            Assert.Equal(8000f + i, wrappedReplay[i]);
    }

    [Fact]
    public void TranscriptTextRules_SanitizeAndCompact_ExactAndBenchmarks()
    {
        Assert.Equal("你好世界", TranscriptTextRules.Sanitize("你好世界"));
        Assert.Equal("你好世界", TranscriptTextRules.Sanitize("  你好世界  "));
        Assert.Equal("你好世界", TranscriptTextRules.Sanitize("<sil>你好<noise>世界<laughter>"));
        Assert.Equal("1 < 2 and 3", TranscriptTextRules.Sanitize("1 < 2 and 3"));
        const string longTag = "a <very_long_tag_that_exceeds_32_characters_limit> b";
        Assert.Equal(longTag, TranscriptTextRules.Sanitize(longTag));
        Assert.False(TranscriptTextRules.IsMeaningfulPlaybackBargeInText("嗯啊"));
        Assert.False(TranscriptTextRules.IsMeaningfulPlaybackBargeInText("uh"));
        Assert.False(TranscriptTextRules.IsMeaningfulPlaybackBargeInText("HMM!"));
        Assert.True(TranscriptTextRules.IsMeaningfulPlaybackBargeInText("嗯嗯嗯"));
        Assert.True(TranscriptTextRules.IsMeaningfulPlaybackBargeInText("停一下"));
        Assert.True(TranscriptTextRules.ContainsAnyPhrase("好的，退 下 吧！", ["再见", "退下吧"]));
        Assert.False(TranscriptTextRules.ContainsAnyPhrase("今天天气不错", ["退下吧", "再见"]));
        Assert.True(TranscriptTextRules.ShouldNormalizeWakeupFollowUpText("", "小木小木"));
        Assert.True(TranscriptTextRules.ShouldNormalizeWakeupFollowUpText("...", "小木小木"));
        Assert.True(TranscriptTextRules.ShouldNormalizeWakeupFollowUpText("嗯", "小木小木"));
        Assert.True(TranscriptTextRules.ShouldNormalizeWakeupFollowUpText("木", "小木小木"));
        Assert.True(TranscriptTextRules.ShouldNormalizeWakeupFollowUpText("小木，小木。", "小木小木"));
        Assert.False(TranscriptTextRules.ShouldNormalizeWakeupFollowUpText("今天天气怎么样", "小木小木"));
        Assert.False(TranscriptTextRules.ShouldNormalizeWakeupFollowUpText("停", "小木小木"));
        Assert.False(TranscriptTextRules.ShouldNormalizeWakeupFollowUpText("你好", "你好小智"));
        Assert.True(TranscriptTextRules.ShouldNormalizeWakeupFollowUpText("小智", "你好小智"));

        const string clean = "今天天气真不错，我想出去走走";
        const string tagged = "<sil> 今天天气<noise>真不错 ";
        string[] phrases = ["退下吧", "再见"];

        for (int i = 0; i < 100; i++)
        {
            _ = TranscriptTextRules.Sanitize(clean);
            _ = TranscriptTextRules.Sanitize(tagged);
            _ = TranscriptTextRules.IsMeaningfulPlaybackBargeInText(clean);
            _ = TranscriptTextRules.ContainsAnyPhrase(clean, phrases);
        }

        long startTs = Stopwatch.GetTimestamp();
        int totalLen = 0;
        for (int i = 0; i < 50_000; i++)
        {
            totalLen += TranscriptTextRules.Sanitize(clean).Length;
            totalLen += TranscriptTextRules.Sanitize(tagged).Length;
        }
        double elapsedMs = Stopwatch.GetElapsedTime(startTs).TotalMilliseconds;

        long allocBeforeClean = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 1_000; i++)
        {
            _ = TranscriptTextRules.Sanitize(clean);
            _ = TranscriptTextRules.IsMeaningfulPlaybackBargeInText(clean);
            _ = TranscriptTextRules.IsMeaningfulPlaybackBargeInText("嗯啊");
            _ = TranscriptTextRules.ContainsAnyPhrase(clean, phrases);
            _ = TranscriptTextRules.ShouldNormalizeWakeupFollowUpText("小木", "小木小木");
            _ = TranscriptTextRules.ShouldNormalizeWakeupFollowUpText("今天天气怎么样", "小木小木");
        }
        long allocClean = GC.GetAllocatedBytesForCurrentThread() - allocBeforeClean;

        output.WriteLine($"TranscriptTextRules.Sanitize (50k clean+tagged): {elapsedMs:F3} ms, clean1kAlloc={allocClean} B, totalLen={totalLen}");
        Assert.Equal(0, allocClean);
    }

    private static float[] ReadSegment(AudioTrack track, AudioSegment segment)
    {
        var buffer = new float[segment.Length];
        Assert.True(track.TryReadRange(in segment, 0, buffer, out int read, out AudioReadStatus status));
        Assert.Equal(AudioReadStatus.Ok, status);
        Assert.Equal(buffer.Length, read);
        return buffer;
    }
}
