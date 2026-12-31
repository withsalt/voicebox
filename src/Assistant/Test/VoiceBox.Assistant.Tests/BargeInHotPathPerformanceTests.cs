using System.Diagnostics;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Models;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Policies;
using VoiceBox.Assistant.CoreDomain.Models;
using Xunit;
using Xunit.Abstractions;

namespace VoiceBox.Assistant.Tests;

public sealed class BargeInHotPathPerformanceTests(ITestOutputHelper output)
{
    [Fact]
    public void PlaybackTextEchoGuard_MatchesExactContiguousAndBigramSemanticsAndBenchmarks()
    {
        // Arrange
        var guard = new PlaybackTextEchoGuard();
        guard.BeginResponse(1);
        string sentence = "今天北京天气晴朗，最高气温二十五度，非常适合出门散步或者去公园锻炼身体。";
        for (int i = 0; i < 110; i++)
            guard.AppendScheduledSpeech(1, $"第{i}段：{sentence}");

        // Act & Assert: Exact, contiguous, bigram, and unrelated barge-in miss.
        PlaybackTextEchoMatch exact = guard.Match("最高气温二十五度，非常适合出门散步");
        Assert.True(exact.IsMatch);
        Assert.Equal("exact-substring", exact.Reason);

        PlaybackTextEchoMatch contiguous = guard.Match("今天北京天气晴朗最高气温二十五度非常适合出门散步啊");
        Assert.True(contiguous.IsMatch);
        Assert.Equal("contiguous-coverage", contiguous.Reason);

        PlaybackTextEchoMatch fuzzy = guard.Match("今天北京天气，非常适合出门散步，最高气温二十五");
        Assert.True(fuzzy.IsMatch);
        Assert.Equal("bigram-coverage", fuzzy.Reason);

        string userBargeIn = "帮我查一下明天上午九点从上海虹桥到杭州东的高铁票";
        PlaybackTextEchoMatch miss = guard.Match(userBargeIn);
        Assert.False(miss.IsMatch);
        Assert.Equal("different-text", miss.Reason);

        for (int i = 0; i < 5; i++)
            Assert.False(guard.Match(userBargeIn).IsMatch);

        long startTs = Stopwatch.GetTimestamp();
        for (int i = 0; i < 100; i++)
            Assert.False(guard.Match(userBargeIn).IsMatch);
        double elapsedMs = Stopwatch.GetElapsedTime(startTs).TotalMilliseconds;

        long allocBefore = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 10; i++)
            Assert.False(guard.Match(userBargeIn).IsMatch);
        long allocPer10 = GC.GetAllocatedBytesForCurrentThread() - allocBefore;

        output.WriteLine($"PlaybackTextEchoGuard.Match miss on ~4k scheduled (100 calls): {elapsedMs:F3} ms, alloc/10 calls={allocPer10} B");
        Assert.True(allocPer10 <= 1024, $"Expected <= 1024 B per 10 miss calls, got {allocPer10} B.");
    }

    [Fact]
    public void BargeInDecisionAccumulator_AggregateRecent_ExactAndCachedBenchmark()
    {
        // Arrange
        var acc = new BargeInDecisionAccumulator(64);
        for (int i = 0; i < 40; i++)
        {
            acc.Add(new NearEndFrameDecision(
                DurationMs: 20.0,
                Accepted: i >= 25,
                EchoLike: i < 20,
                RenderActive: true,
                CaptureRms: 0.08,
                RequiredRms: 0.01,
                RejectDecay: i < 20 ? 1.0 : 0.35,
                Reason: i >= 25 ? "render-aware-dtd-causal" : "render-aware-dtd-causal-echo-veto",
                StreamEpoch: 1,
                StartSample: i * 320L,
                EndSampleExclusive: (i + 1) * 320L,
                HasDiscontinuity: false,
                PostAecResidualRatio: 0.45,
                RenderCorrelation: 0.12,
                PostAecRenderCorrelation: 0.08,
                PostAecRms: 0.05,
                FrameEvidenceWeight: 1.05));
        }

        // Act & Assert
        BargeInDecision first = acc.AggregateRecent(360.0, 180.0, 0.03f, BargeInDecisionParameters.Default);
        Assert.Equal(BargeInAction.Interrupt, first.Action);

        for (int i = 0; i < 100; i++)
            _ = acc.AggregateRecent(360.0, 180.0, 0.03f, BargeInDecisionParameters.Default);

        long startTs = Stopwatch.GetTimestamp();
        int interrupts = 0;
        for (int i = 0; i < 50_000; i++)
        {
            if ((i & 1) == 0)
            {
                long s = (40 + i) * 320L;
                acc.Add(new NearEndFrameDecision(20.0, true, false, true, 0.08, 0.01, 0.35, "ok", 1, s, s + 320, false, 0.45, 0.12, 0.08, 0.05, 1.05));
            }
            BargeInDecision d = acc.AggregateRecent(360.0, 180.0, 0.03f, BargeInDecisionParameters.Default);
            if (d.Action == BargeInAction.Interrupt)
                interrupts++;
        }
        double elapsedMs = Stopwatch.GetElapsedTime(startTs).TotalMilliseconds;

        long allocBefore = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 1_000; i++)
            _ = acc.AggregateRecent(360.0, 180.0, 0.03f, BargeInDecisionParameters.Default);
        long alloc = GC.GetAllocatedBytesForCurrentThread() - allocBefore;

        output.WriteLine($"BargeInDecisionAccumulator (50k evals, 25k adds): {elapsedMs:F3} ms, interrupts={interrupts}, steadyAlloc={alloc} B");
        Assert.Equal(0, alloc);
        Assert.Equal(2, interrupts);
    }
}
