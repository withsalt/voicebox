using System.Diagnostics;
using VoiceBox.Assistant.Modules.Recognition.Formatting;
using VoiceBox.Assistant.Modules.Wakeup.Models;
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
        // 500ms pre-roll (8000 samples), 100ms speaker lead-in, 100ms post-wake tail guard (1600 samples).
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

        // Pre-roll holds [5000..13000) before trailing frame [13000..13400).
        // Wakeup at StartTimeMs = 200ms, DurationMs = 300ms -> wakeEnd = 500ms (sample 9000).
        // Post-wake replay starts at wakeEnd + 100ms = 600ms (sample 10600) -> [10600..13400) = stream[9600..12400) (length 2800).
        var wakeup = new WakeupEventArgs("小木小木", 90, 50, durationMs: 300, startTimeMs: 200);
        AudioSegment replaySeg = timeline.ComputeReplaySegment(13_000, 13_400, wakeup);
        float[] replay = ReadSegment(track, replaySeg);
        Assert.Equal(2800, replay.Length);
        Assert.Equal(9600f, replay[0]);
        Assert.Equal(12399f, replay[^1]);

        // Full pre-roll floor boundary (P1-1): floor must anchor at preRollEnd - 8000 = 5000, NOT trailingEnd - 8000 = 5400.
        // Wakeup at StartTimeMs = 60ms, DurationMs = 100ms -> wakeEnd = 160ms; + 100ms tailGuard = 260ms -> sample 5160 in [5000, 5400).
        var boundaryWakeup = new WakeupEventArgs("小木小木", 90, 50, durationMs: 100, startTimeMs: 60);
        AudioSegment boundarySeg = timeline.ComputeReplaySegment(13_000, 13_400, boundaryWakeup);
        Assert.Equal(new AudioSegment(1, 5160, 13_400), boundarySeg);
        float[] boundaryReplay = ReadSegment(track, boundarySeg);
        Assert.Equal(4160f, boundaryReplay[0]);
        Assert.Equal(12399f, boundaryReplay[^1]);

        // Test post-wake start strictly inside trailing audio (buffered completely skipped).
        var zeroGuardTimeline = new WakeupPreRollTimeline(preRollSamples: 8000, sampleRate: sr, channels: 1, speakerLeadInMs: 100, postWakeTailGuardMs: 0);
        zeroGuardTimeline.SetOrigin(in origin);
        zeroGuardTimeline.AdvancePreRollFloor(1400);
        var lateWakeup = new WakeupEventArgs("小木小木", 90, 50, durationMs: 20, startTimeMs: 10); // wakeEnd=30ms -> sample 1480
        AudioSegment trailingOnlySeg = zeroGuardTimeline.ComputeReplaySegment(1400, 1800, lateWakeup);
        Assert.Equal(new AudioSegment(1, 1480, 1800), trailingOnlySeg);

        // When wakeEnd + tailGuard >= captureEnd (pure wake word with no trailing audio yet), replay must be Empty.
        var pureWakeup = new WakeupEventArgs("小木小木", 90, 50, durationMs: 300, startTimeMs: 400); // wakeEnd=700ms, +100ms=800ms > 775ms
        Assert.Equal(AudioSegment.Empty, timeline.ComputeReplaySegment(13_000, 13_400, pureWakeup));

        // Test wrapped AudioTrack read spanning physical ring wrap boundary.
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
        // wakeStart=200ms, duration=200ms -> wakeEnd=400ms, +100ms tailGuard = 500ms -> sample 9000 -> [9000..12300) (length 3300).
        var wrappedWakeup = new WakeupEventArgs("小木小木", 90, 50, durationMs: 200, startTimeMs: 200);
        AudioSegment wrappedSeg = timeline.ComputeReplaySegment(12_000, 12_300, wrappedWakeup);
        float[] wrappedReplay = ReadSegment(wrapTrack, wrappedSeg);
        Assert.Equal(3300, wrappedReplay.Length);
        for (int i = 0; i < wrappedReplay.Length; i++)
            Assert.Equal(8000f + i, wrappedReplay[i]);
    }

    private static float[] ReadSegment(AudioTrack track, AudioSegment segment)
    {
        var buffer = new float[segment.Length];
        Assert.True(track.TryReadRange(in segment, 0, buffer, out int read, out AudioReadStatus status));
        Assert.Equal(AudioReadStatus.Ok, status);
        Assert.Equal(buffer.Length, read);
        return buffer;
    }

    [Fact]
    public void AsrTextNormalizer_SanitizeAndCompact_ExactAndBenchmarks()
    {
        Assert.Equal("你好世界", AsrTextNormalizer.Sanitize("你好世界"));
        Assert.Equal("你好世界", AsrTextNormalizer.Sanitize("  你好世界  "));
        Assert.Equal("你好世界", AsrTextNormalizer.Sanitize("<sil>你好<noise>世界<laughter>"));
        Assert.Equal("1 < 2 and 3", AsrTextNormalizer.Sanitize("1 < 2 and 3"));
        Assert.Equal("a <very_long_tag_that_exceeds_32_characters_limit> b", AsrTextNormalizer.Sanitize("a <very_long_tag_that_exceeds_32_characters_limit> b"));
        Assert.False(AsrTextNormalizer.IsMeaningfulPlaybackBargeInText("嗯啊"));
        Assert.False(AsrTextNormalizer.IsMeaningfulPlaybackBargeInText("uh"));
        Assert.False(AsrTextNormalizer.IsMeaningfulPlaybackBargeInText("HMM!"));
        Assert.True(AsrTextNormalizer.IsMeaningfulPlaybackBargeInText("嗯嗯嗯"));
        Assert.True(AsrTextNormalizer.IsMeaningfulPlaybackBargeInText("停一下"));
        Assert.True(AsrTextNormalizer.ContainsAnyPhrase("好的，退 下 吧！", ["再见", "退下吧"]));
        Assert.False(AsrTextNormalizer.ContainsAnyPhrase("今天天气不错", ["退下吧", "再见"]));
        Assert.True(AsrTextNormalizer.ShouldNormalizeWakeupFollowUpText("", "小木小木"));
        Assert.True(AsrTextNormalizer.ShouldNormalizeWakeupFollowUpText("...", "小木小木"));
        Assert.True(AsrTextNormalizer.ShouldNormalizeWakeupFollowUpText("嗯", "小木小木"));
        Assert.True(AsrTextNormalizer.ShouldNormalizeWakeupFollowUpText("木", "小木小木"));
        Assert.True(AsrTextNormalizer.ShouldNormalizeWakeupFollowUpText("小木，小木。", "小木小木"));
        Assert.False(AsrTextNormalizer.ShouldNormalizeWakeupFollowUpText("今天天气怎么样", "小木小木"));
        Assert.False(AsrTextNormalizer.ShouldNormalizeWakeupFollowUpText("停", "小木小木"));
        Assert.False(AsrTextNormalizer.ShouldNormalizeWakeupFollowUpText("你好", "你好小智"));
        Assert.True(AsrTextNormalizer.ShouldNormalizeWakeupFollowUpText("小智", "你好小智"));

        const string clean = "今天天气真不错，我想出去走走";
        const string tagged = "<sil> 今天天气<noise>真不错 ";
        string[] phrases =
        [
            "退下吧",
            "再见",
        ];

        for (int i = 0; i < 100; i++)
        {
            _ = AsrTextNormalizer.Sanitize(clean);
            _ = AsrTextNormalizer.Sanitize(tagged);
            _ = AsrTextNormalizer.IsMeaningfulPlaybackBargeInText(clean);
            _ = AsrTextNormalizer.ContainsAnyPhrase(clean, phrases);
        }

        long startTs = Stopwatch.GetTimestamp();
        int totalLen = 0;
        for (int i = 0; i < 50_000; i++)
        {
            totalLen += AsrTextNormalizer.Sanitize(clean).Length;
            totalLen += AsrTextNormalizer.Sanitize(tagged).Length;
        }
        double elapsedMs = Stopwatch.GetElapsedTime(startTs).TotalMilliseconds;

        long allocBeforeClean = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 1_000; i++)
        {
            _ = AsrTextNormalizer.Sanitize(clean);
            _ = AsrTextNormalizer.IsMeaningfulPlaybackBargeInText(clean);
            _ = AsrTextNormalizer.IsMeaningfulPlaybackBargeInText("嗯啊");
            _ = AsrTextNormalizer.ContainsAnyPhrase(clean, phrases);
            _ = AsrTextNormalizer.ShouldNormalizeWakeupFollowUpText("小木", "小木小木");
            _ = AsrTextNormalizer.ShouldNormalizeWakeupFollowUpText("今天天气怎么样", "小木小木");
        }
        long allocClean = GC.GetAllocatedBytesForCurrentThread() - allocBeforeClean;

        output.WriteLine($"AsrTextNormalizer.Sanitize (50k clean+tagged): {elapsedMs:F3} ms, clean1kAlloc={allocClean} B, totalLen={totalLen}");
        Assert.Equal(0, allocClean);
    }
}
