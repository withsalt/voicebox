using System.Diagnostics;
using VoiceBox.Assistant.Modules.Recognition.Formatting;
using VoiceBox.Assistant.Modules.Wakeup.Models;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.WakeupService.Models;
using Xunit;
using Xunit.Abstractions;

namespace VoiceBox.Assistant.Tests;

public sealed class WakeupAndRecognitionPerformanceTests(ITestOutputHelper output)
{
    [Fact]
    public void WakeupPreRollTimeline_TakeReplayAudio_MatchesExactSliceAcrossWrapAndTrailing()
    {
        const int sr = 16000;
        // 500ms pre-roll (8000 samples), 100ms lead-in (1600 samples).
        var timeline = new WakeupPreRollTimeline(preRollSamples: 8000, sampleRate: sr, channels: 1, replayLeadInMs: 100);
        var origin = new CaptureRange(1, 0, 0, 1000, 1000, 0);
        timeline.SetOrigin(in origin);

        // Append 12,000 samples in 400-sample chunks so the 8000-sample ring wraps around.
        var stream = new float[12_400];
        for (int i = 0; i < stream.Length; i++)
            stream[i] = i;

        for (int pos = 0; pos < 12_000; pos += 400)
            timeline.Append(stream.AsSpan(pos, 400), 1000 + pos + 400);

        // Retained buffer holds stream[4000..12000), PreRollStartCaptureSample = 5000.
        // Trailing holds stream[12000..12400).
        // Wakeup at StartTimeMs = 500ms -> wakeStartSample = 1000 + 8000 = 9000.
        // InitialWakeup with 100ms lead-in -> replayStart = 1000 + 6400 = 7400 -> offset = 7400 - 5000 = 2400.
        // Expected replay = stream[6400..12400) (length 6000).
        var wakeup = new WakeupEventArgs("test", 90, 50, durationMs: 300, startTimeMs: 500);
        float[] replay = timeline.TakeReplayAudio(stream.AsSpan(12_000, 400), wakeup, WakeupTriggerKind.InitialWakeup);
        Assert.Equal(6000, replay.Length);
        Assert.Equal(6400f, replay[0]);
        Assert.Equal(12399f, replay[^1]);

        // Test offset strictly inside trailing audio (buffered completely skipped).
        timeline.ClearForDiscontinuity(in origin);
        timeline.Append(stream.AsSpan(0, 400), 1400);
        var lateWakeup = new WakeupEventArgs("test", 90, 50, durationMs: 100, startTimeMs: 130); // replayStartMs=30 -> 480 -> offset=480 (> 400 buffered)
        float[] trailingOnly = timeline.TakeReplayAudio(stream.AsSpan(400, 400), lateWakeup, WakeupTriggerKind.InitialWakeup);
        Assert.Equal(320, trailingOnly.Length);
        Assert.Equal(480f, trailingOnly[0]);
        Assert.Equal(799f, trailingOnly[^1]);

        // Test offset <= 0 (all buffered + trailing kept).
        timeline.ClearForDiscontinuity(in origin);
        timeline.Append(stream.AsSpan(0, 400), 1400);
        var earlyWakeup = new WakeupEventArgs("test", 90, 50, durationMs: 100, startTimeMs: 20); // replayStartMs=-80 -> offset <= 0
        float[] allKept = timeline.TakeReplayAudio(stream.AsSpan(400, 200), earlyWakeup, WakeupTriggerKind.InitialWakeup);
        Assert.Equal(600, allKept.Length);
        Assert.Equal(0f, allKept[0]);
        Assert.Equal(599f, allKept[^1]);

        // Test offset >= total length (returns empty).
        timeline.ClearForDiscontinuity(in origin);
        timeline.Append(stream.AsSpan(0, 400), 1400);
        var beyondWakeup = new WakeupEventArgs("test", 90, 50, durationMs: 100, startTimeMs: 500);
        Assert.Empty(timeline.TakeReplayAudio(stream.AsSpan(400, 200), beyondWakeup, WakeupTriggerKind.InitialWakeup));

        // Test wrapped ring where _writeIndex != 0 and slice spans across physical ring end -> start -> trailing.
        timeline.ClearForDiscontinuity(in origin);
        for (int pos = 0; pos < 11_000; pos += 500)
            timeline.Append(stream.AsSpan(pos, 500), 1000 + pos + 500);
        // Retained buffer holds stream[3000..11000), _writeIndex = 3000, PreRollStartCaptureSample = 4000.
        // Wakeup at 400ms (6400 samples), lead-in 100ms (1600) -> replayStart = 5800 -> offset = 1800 -> ringStart = 4800, wraps across 8000!
        var wrappedWakeup = new WakeupEventArgs("test", 90, 50, durationMs: 200, startTimeMs: 400);
        float[] wrappedReplay = timeline.TakeReplayAudio(stream.AsSpan(11_000, 300), wrappedWakeup, WakeupTriggerKind.InitialWakeup);
        Assert.Equal(6500, wrappedReplay.Length);
        for (int i = 0; i < wrappedReplay.Length; i++)
            Assert.Equal(4800f + i, wrappedReplay[i]);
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
        }
        long allocClean = GC.GetAllocatedBytesForCurrentThread() - allocBeforeClean;

        output.WriteLine($"AsrTextNormalizer.Sanitize (50k clean+tagged): {elapsedMs:F3} ms, clean1kAlloc={allocClean} B, totalLen={totalLen}");
        Assert.Equal(0, allocClean);
    }
}
