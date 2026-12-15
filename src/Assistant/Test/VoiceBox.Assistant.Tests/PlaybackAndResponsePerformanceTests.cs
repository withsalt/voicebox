using Microsoft.Extensions.Logging.Abstractions;
using System.Diagnostics;
using VoiceBox.Assistant.Modules.AudioFrontend.Contracts;
using VoiceBox.Assistant.Modules.Playback.Buffering;
using VoiceBox.Assistant.Modules.Playback.Controllers;
using VoiceBox.Assistant.Modules.Playback.Formatting;
using VoiceBox.Core.Services.AudioService.Models;
using Xunit;
using Xunit.Abstractions;

namespace VoiceBox.Assistant.Tests;

public sealed class PlaybackAndResponsePerformanceTests(ITestOutputHelper output)
{
    [Fact]
    public void TtsTextSanitizer_Clean_ExactAndBenchmarks()
    {
        Assert.Equal("你好世界", TtsTextSanitizer.Clean("你好世界"));
        Assert.Equal("你好 世界 !", TtsTextSanitizer.Clean("**你好** `世界` ~!"));
        Assert.Equal("你好世界", TtsTextSanitizer.Clean("你好😀🌍世界\u200D\uFE0F"));
        Assert.Equal("A  B", TtsTextSanitizer.Clean("A ⌚✨ B"));
        Assert.Equal(string.Empty, TtsTextSanitizer.Clean("😀**`~"));

        const string cleanChunk = "今天北京的天气非常晴朗，适合出门散步。";
        const string markdownChunk = "**重点提示**：今天`气温`大约 22 度 😀，记得带伞！";

        for (int i = 0; i < 200; i++)
        {
            _ = TtsTextSanitizer.Clean(cleanChunk);
            _ = TtsTextSanitizer.Clean(markdownChunk);
        }

        long startTs = Stopwatch.GetTimestamp();
        int lenSum = 0;
        for (int i = 0; i < 50_000; i++)
        {
            lenSum += TtsTextSanitizer.Clean(cleanChunk).Length;
            lenSum += TtsTextSanitizer.Clean(markdownChunk).Length;
        }
        double elapsedMs = Stopwatch.GetElapsedTime(startTs).TotalMilliseconds;

        long allocBefore = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 1_000; i++)
            _ = TtsTextSanitizer.Clean(markdownChunk);
        long dirty1kAlloc = GC.GetAllocatedBytesForCurrentThread() - allocBefore;

        output.WriteLine($"TtsTextSanitizer.Clean (50k clean+dirty): {elapsedMs:F3} ms, dirty1kAlloc={dirty1kAlloc} B, lenSum={lenSum}");
    }

    [Fact]
    public async Task SpeakableSentenceQueue_And_SentenceSplitter_ExactAndBenchmarks()
    {
        var splitter = new SentenceSplitter(minChars: 5);
        Assert.Empty(splitter.Push("A,B,"));
        IReadOnlyList<string> first = splitter.Push("C.你好，世界！");
        Assert.Equal(2, first.Count);
        Assert.Equal("A,B,C.", first[0]);
        Assert.Equal("你好，世界！", first[1]);
        Assert.Null(splitter.Flush());

        string[] tokens =
        [
            "今天",
            "天气",
            "真不错，",
            "我们",
            "**一起**",
            "去公园",
            "散步吧。",
            "顺便",
            "买杯",
            "咖啡！",
        ];

        // Warmup
        for (int w = 0; w < 20; w++)
        {
            var q = new SpeakableSentenceQueue(minSentenceChars: 4);
            for (int t = 0; t < tokens.Length; t++)
                await q.WriteAsync(tokens[t], CancellationToken.None);
            await q.CompleteAsync(CancellationToken.None);
            while (q.Reader.TryRead(out _)) { }
        }

        long startTs = Stopwatch.GetTimestamp();
        int totalSentences = 0;
        for (int iter = 0; iter < 5_000; iter++)
        {
            var q = new SpeakableSentenceQueue(minSentenceChars: 4);
            for (int t = 0; t < tokens.Length; t++)
                await q.WriteAsync(tokens[t], CancellationToken.None);
            await q.CompleteAsync(CancellationToken.None);
            while (q.Reader.TryRead(out SpeakableSentenceQueue.SentenceItem item))
            {
                if (item.Text is not null)
                    totalSentences++;
            }
        }
        double elapsedMs = Stopwatch.GetElapsedTime(startTs).TotalMilliseconds;

        var steadyQueue = new SpeakableSentenceQueue(minSentenceChars: 4);
        long allocBefore = GC.GetAllocatedBytesForCurrentThread();
        for (int iter = 0; iter < 200; iter++)
        {
            for (int t = 0; t < tokens.Length; t++)
                await steadyQueue.WriteAsync(tokens[t], CancellationToken.None);
            while (steadyQueue.Reader.TryRead(out _)) { }
        }
        long steady200Alloc = GC.GetAllocatedBytesForCurrentThread() - allocBefore;

        output.WriteLine($"SpeakableSentenceQueue (5k turns): {elapsedMs:F3} ms, steady200Alloc={steady200Alloc} B, sentences={totalSentences}");
        Assert.Equal(15_000, totalSentences);
    }

    [Fact]
    public async Task PrerollGate_And_BoundedPlaybackWriter_ExactAndBenchmarks()
    {
        var outputStub = new NoopAudioOutput();
        var writer = new BoundedPlaybackWriter(outputStub, NullLogger.Instance, ownerTurnId: 1, onPlaybackStarted: null);
        var chunk = new float[1024];
        for (int i = 0; i < chunk.Length; i++)
            chunk[i] = i * 0.001f;

        // Verify preroll batching + release order.
        using var gate = new PrerollGate(thresholdSamples: 2048, writer);
        await gate.EnqueueAsync(chunk, 1024, CancellationToken.None);
        Assert.Equal(0, outputStub.EnqueuedSamples);
        await gate.EnqueueAsync(chunk, 1024, CancellationToken.None);
        Assert.Equal(2048, outputStub.EnqueuedSamples);
        await gate.EnqueueAsync(chunk, 512, CancellationToken.None);
        Assert.Equal(2560, outputStub.EnqueuedSamples);

        // Warmup post-preroll pass-through.
        for (int i = 0; i < 100; i++)
            await gate.EnqueueAsync(chunk, 1024, CancellationToken.None);

        long startTs = Stopwatch.GetTimestamp();
        for (int i = 0; i < 50_000; i++)
            await gate.EnqueueAsync(chunk, 1024, CancellationToken.None);
        double elapsedMs = Stopwatch.GetElapsedTime(startTs).TotalMilliseconds;

        long allocBefore = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 2_000; i++)
            await gate.EnqueueAsync(chunk, 1024, CancellationToken.None);
        long passThrough2kAlloc = GC.GetAllocatedBytesForCurrentThread() - allocBefore;

        // Measure preroll phase allocation (50 turns × 4 chunks of 1024 samples).
        long prerollAllocBefore = GC.GetAllocatedBytesForCurrentThread();
        for (int t = 0; t < 50; t++)
        {
            using var g = new PrerollGate(thresholdSamples: 4096, writer);
            for (int c = 0; c < 4; c++)
                await g.EnqueueAsync(chunk, 1024, CancellationToken.None);
        }
        long preroll50TurnsAlloc = GC.GetAllocatedBytesForCurrentThread() - prerollAllocBefore;

        // Verify disposal before release safely returns pooled buffers without throwing.
        using (var unreleased = new PrerollGate(thresholdSamples: 4096, writer))
        {
            await unreleased.EnqueueAsync(chunk, 1024, CancellationToken.None);
        }

        output.WriteLine($"PrerollGate+Writer (50k pass): {elapsedMs:F3} ms, pass2kAlloc={passThrough2kAlloc} B, preroll50Alloc={preroll50TurnsAlloc} B");
        Assert.Equal(0, passThrough2kAlloc);
    }

    private sealed class NoopAudioOutput : IAssistantAudioOutput
    {
        public long EnqueuedSamples { get; private set; }
        public uint SampleRate => 16000;
        public uint ChannelCount => 1;
        public SampleFormat SampleFormat => SampleFormat.Float32;
        public AudioServiceState State => AudioServiceState.Active;
        public bool IsPlaying => false;
        public int CurrentQueueSize => 0;
        public bool TryEnqueue(ReadOnlySpan<float> samples, out int droppedSamples)
        {
            EnqueuedSamples += samples.Length;
            droppedSamples = 0;
            return true;
        }
        public void ClearQueue() { }
        public void SetGain(float gain) { }
    }
}
