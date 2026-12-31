using Microsoft.Extensions.Logging.Abstractions;
using System.Diagnostics;
using System.Reflection;
using VoiceBox.Assistant.Capabilities.Playback.Buffering;
using VoiceBox.Assistant.Capabilities.Playback.Controllers;
using VoiceBox.Assistant.Capabilities.Playback.Formatting;
using VoiceBox.Assistant.Tests.Fakes;
using Xunit;
using Xunit.Abstractions;

namespace VoiceBox.Assistant.Tests;

public sealed class PlaybackAndResponsePerformanceTests(ITestOutputHelper output)
{
    [Fact]
    public void TtsTextSanitizer_Clean_ExactAndBenchmarks()
    {
        // Arrange
        const string cleanChunk = "今天北京的天气非常晴朗，适合出门散步。";
        const string markdownChunk = "**重点提示**：今天`气温`大约 22 度 😀，记得带伞！";

        // Act & Assert: Exact behavior + clean-path zero-copy reference equality.
        Assert.Same(cleanChunk, TtsTextSanitizer.Clean(cleanChunk));
        Assert.Equal("你好世界", TtsTextSanitizer.Clean("你好世界"));
        Assert.Equal("你好 世界 !", TtsTextSanitizer.Clean("**你好** `世界` ~!"));
        Assert.Equal("你好世界", TtsTextSanitizer.Clean("你好😀🌍世界\u200D\uFE0F"));
        Assert.Equal("A  B", TtsTextSanitizer.Clean("A ⌚✨ B"));
        Assert.Equal(string.Empty, TtsTextSanitizer.Clean("😀**`~"));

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

        long cleanAllocBefore = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 1_000; i++)
            _ = TtsTextSanitizer.Clean(cleanChunk);
        long clean1kAlloc = GC.GetAllocatedBytesForCurrentThread() - cleanAllocBefore;

        long dirtyAllocBefore = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 1_000; i++)
            _ = TtsTextSanitizer.Clean(markdownChunk);
        long dirty1kAlloc = GC.GetAllocatedBytesForCurrentThread() - dirtyAllocBefore;

        output.WriteLine(
            $"TtsTextSanitizer.Clean (50k clean+dirty): {elapsedMs:F3} ms, clean1kAlloc={clean1kAlloc} B, dirty1kAlloc={dirty1kAlloc} B, lenSum={lenSum}");
        Assert.Equal(0, clean1kAlloc);
        Assert.Equal(50_000 * (cleanChunk.Length + TtsTextSanitizer.Clean(markdownChunk).Length), lenSum);
    }

    [Fact]
    public async Task SpeakableSentenceQueue_And_SentenceSplitter_ExactAndBenchmarks()
    {
        // Arrange: Verify SpeakableSentenceQueue eliminated intermediate List<string> buffer field.
        FieldInfo[] listFields = typeof(SpeakableSentenceQueue)
            .GetFields(BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public)
            .Where(static f => f.FieldType == typeof(List<string>))
            .ToArray();
        Assert.Empty(listFields);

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

        for (int w = 0; w < 20; w++)
        {
            var q = new SpeakableSentenceQueue(minSentenceChars: 4);
            for (int t = 0; t < tokens.Length; t++)
                await q.WriteAsync(tokens[t], CancellationToken.None);
            await q.CompleteAsync(CancellationToken.None);
            while (q.Reader.TryRead(out _)) { }
        }

        // Act
        long startTs = Stopwatch.GetTimestamp();
        int totalSentences = 0;
        for (int iter = 0; iter < 5_000; iter++)
        {
            var q = new SpeakableSentenceQueue(minSentenceChars: 4);
            for (int t = 0; t < tokens.Length; t++)
                await q.WriteAsync(tokens[t], CancellationToken.None);
            await q.CompleteAsync(CancellationToken.None);
            while (q.Reader.TryRead(out SentenceItem item))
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

        // Assert
        output.WriteLine($"SpeakableSentenceQueue (5k turns): {elapsedMs:F3} ms, steady200Alloc={steady200Alloc} B, sentences={totalSentences}");
        Assert.Equal(15_000, totalSentences);
    }

    [Theory]
    [InlineData("alpha beta gamma delta epsilon zeta", 4, 16, new[] { "alpha beta ", "gamma delta ", "epsilon zeta" })]
    [InlineData("这是一段完全没有标点符号的超长中文连续文本测试", 4, 10, new[] { "这是一段完全没有标点", "符号的超长中文连续文", "本测试" })]
    [InlineData("超长无标点片段一二三四五，短句。", 4, 10, new[] { "超长无标点片段一二三", "四五，短句。" })]
    [InlineData("超长无标点片段一二三四五六，短句。", 4, 10, new[] { "超长无标点片段一二三", "四五六，", "短句。" })]
    [InlineData("abcdefg h.", 4, 10, new[] { "abcdefg h." })]
    [InlineData("abcd efgh.", 4, 10, new[] { "abcd efgh." })]
    public void SentenceSplitter_MaxCharsCap_SplitsOnWhitespaceOrHardLimitWithoutLosingChars(
        string input,
        int minChars,
        int maxChars,
        string[] expected)
    {
        // Arrange
        var bulkSplitter = new SentenceSplitter(minChars, maxChars);
        var charSplitter = new SentenceSplitter(minChars, maxChars);
        var bulkActual = new List<string>();
        var charActual = new List<string>();

        // Act: Feed whole string and char-by-char to guarantee streaming equivalence.
        bulkActual.AddRange(bulkSplitter.Push(input));
        if (bulkSplitter.Flush() is { } bulkTail)
            bulkActual.Add(bulkTail);

        for (int i = 0; i < input.Length; i++)
            charActual.AddRange(charSplitter.Push(input.Substring(i, 1)));
        if (charSplitter.Flush() is { } charTail)
            charActual.Add(charTail);

        // Assert
        Assert.Equal(expected, bulkActual);
        Assert.Equal(expected, charActual);
        Assert.Equal(input, string.Concat(bulkActual));
        Assert.All(bulkActual, s => Assert.True(s.Length <= maxChars, $"Chunk '{s}' exceeded maxChars={maxChars}."));
    }

    [Fact]
    public void SentenceSplitter_HardSplitAtSurrogatePairBoundary_DoesNotBisectSurrogatePair()
    {
        // Arrange: 5 ASCII chars + 2-char UTF-16 surrogate pair (U+20000, CJK Ext B) + trailing chars, maxChars=6 lands between high & low surrogate.
        const string extB = "\U00020000";
        string input = $"abcde{extB}fg";
        var bulkSplitter = new SentenceSplitter(minChars: 2, maxChars: 6);
        var charSplitter = new SentenceSplitter(minChars: 2, maxChars: 6);
        var bulk = new List<string>();
        var streamed = new List<string>();

        // Act
        bulk.AddRange(bulkSplitter.Push(input));
        if (bulkSplitter.Flush() is { } bt)
            bulk.Add(bt);

        for (int i = 0; i < input.Length; i++)
            streamed.AddRange(charSplitter.Push(input.Substring(i, 1)));
        if (charSplitter.Flush() is { } st)
            streamed.Add(st);

        // Assert
        Assert.Equal(["abcde", $"{extB}fg"], bulk);
        Assert.Equal(bulk, streamed);
        Assert.All(bulk, static chunk =>
        {
            Assert.False(char.IsHighSurrogate(chunk[^1]), "Chunk must not end with an unpaired high surrogate.");
            Assert.False(char.IsLowSurrogate(chunk[0]), "Chunk must not start with an unpaired low surrogate.");
        });
    }

    [Fact]
    public async Task PrerollGate_And_BoundedPlaybackWriter_ExactAndBenchmarks()
    {
        // Arrange
        var outputStub = new NoopAudioOutput();
        var clock = new ManualTimeProvider();
        var writer = new BoundedPlaybackWriter(outputStub, NullLogger.Instance, clock, ownerTurnId: 1);
        var chunk = new float[1024];
        for (int i = 0; i < chunk.Length; i++)
            chunk[i] = i * 0.001f;
        ReadOnlyMemory<float> chunkMemory = chunk;

        // Act & Assert: Verify preroll batching + release order.
        using var gate = new PrerollGate(thresholdSamples: 2048, writer);
        await gate.EnqueueAsync(chunk, 1024, CancellationToken.None);
        Assert.Equal(0, outputStub.EnqueuedSamples);
        await gate.EnqueueAsync(chunk, 1024, CancellationToken.None);
        Assert.Equal(2048, outputStub.EnqueuedSamples);
        await gate.EnqueueAsync(chunkMemory[..512], CancellationToken.None);
        Assert.Equal(2560, outputStub.EnqueuedSamples);

        for (int i = 0; i < 100; i++)
            await gate.EnqueueAsync(chunkMemory, CancellationToken.None);

        long startTs = Stopwatch.GetTimestamp();
        for (int i = 0; i < 50_000; i++)
            await gate.EnqueueAsync(chunk, 1024, CancellationToken.None);
        double elapsedMs = Stopwatch.GetElapsedTime(startTs).TotalMilliseconds;

        long allocBefore = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 2_000; i++)
            await gate.EnqueueAsync(chunk, 1024, CancellationToken.None);
        long passThrough2kAlloc = GC.GetAllocatedBytesForCurrentThread() - allocBefore;

        long memAllocBefore = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 2_000; i++)
            await gate.EnqueueAsync(chunkMemory, CancellationToken.None);
        long memoryPass2kAlloc = GC.GetAllocatedBytesForCurrentThread() - memAllocBefore;

        long prerollAllocBefore = GC.GetAllocatedBytesForCurrentThread();
        for (int t = 0; t < 50; t++)
        {
            using var g = new PrerollGate(thresholdSamples: 4096, writer);
            for (int c = 0; c < 4; c++)
                await g.EnqueueAsync(chunkMemory, CancellationToken.None);
        }
        long preroll50TurnsAlloc = GC.GetAllocatedBytesForCurrentThread() - prerollAllocBefore;

        using (var unreleased = new PrerollGate(thresholdSamples: 4096, writer))
            await unreleased.EnqueueAsync(chunkMemory, CancellationToken.None);

        output.WriteLine(
            $"PrerollGate+Writer (50k pass): {elapsedMs:F3} ms, pass2kAlloc={passThrough2kAlloc} B, "
            + $"memPass2kAlloc={memoryPass2kAlloc} B, preroll50Alloc={preroll50TurnsAlloc} B");
        Assert.Equal(0, passThrough2kAlloc);
        Assert.Equal(0, memoryPass2kAlloc);
    }
}
