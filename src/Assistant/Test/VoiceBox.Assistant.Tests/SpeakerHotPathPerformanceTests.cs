using System.Diagnostics;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.Speaker.Buffering;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;
using VoiceBox.Core.Services.AudioService.Models;
using Xunit;
using Xunit.Abstractions;

namespace VoiceBox.Assistant.Tests;

public sealed class SpeakerHotPathPerformanceTests(ITestOutputHelper output)
{
    [Fact]
    public void SpeakerEmbeddingMath_VectorizedMatchesScalarAndBenchmarks()
    {
        var rng = new Random(505);
        const int dim = 192;
        var a = new float[dim];
        var b = new float[dim];
        for (int i = 0; i < dim; i++)
        {
            a[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            b[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        }

        // Verify finite/non-finite edge cases.
        Assert.True(SpeakerEmbeddingMath.IsFiniteNonZero(a));
        Assert.False(SpeakerEmbeddingMath.IsFiniteNonZero(new float[dim]));
        float[] withNan = [.. a];
        withNan[77] = float.NaN;
        Assert.False(SpeakerEmbeddingMath.IsFiniteNonZero(withNan));
        Assert.Throws<ArgumentException>(() => SpeakerEmbeddingMath.CosineSimilarity(withNan, b));
        Assert.Throws<ArgumentException>(() => SpeakerEmbeddingMath.CosineSimilarity(a, withNan));

        float refCos = ReferenceCosine(a, b);
        float actualCos = SpeakerEmbeddingMath.CosineSimilarity(a, b);
        Assert.Equal(refCos, actualCos, tolerance: 1e-6f);

        float[] normCopy = [.. a];
        Assert.True(SpeakerEmbeddingMath.TryNormalizeInPlace(normCopy));
        Assert.Equal(1f, SpeakerEmbeddingMath.CosineSimilarity(normCopy, normCopy), tolerance: 1e-6f);
        Assert.False(SpeakerEmbeddingMath.TryNormalizeInPlace(withNan));

        // Benchmark CosineSimilarity (100k x 192-dim).
        for (int i = 0; i < 100; i++)
            _ = SpeakerEmbeddingMath.CosineSimilarity(a, b);

        long startTs = Stopwatch.GetTimestamp();
        float sum = 0;
        for (int i = 0; i < 100_000; i++)
            sum += SpeakerEmbeddingMath.CosineSimilarity(a, b);
        double elapsedMs = Stopwatch.GetElapsedTime(startTs).TotalMilliseconds;

        long allocBefore = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 1_000; i++)
            _ = SpeakerEmbeddingMath.CosineSimilarity(a, b);
        long alloc = GC.GetAllocatedBytesForCurrentThread() - allocBefore;

        output.WriteLine($"SpeakerEmbeddingMath.CosineSimilarity (100k x 192d): {elapsedMs:F3} ms, sum={sum:F2}, steadyAlloc={alloc} B");
        Assert.Equal(0, alloc);
    }

    [Fact]
    public void SpeakerWindowQualityAndCompactor_MatchReferenceAndBenchmark()
    {
        var rng = new Random(606);
        const int sampleRate = 16000;
        var evaluator = new SpeakerWindowQualityEvaluator(minFrameRms: 0.015f, sampleRate);
        var window = new float[8000]; // 500ms window
        for (int i = 0; i < window.Length; i++)
            window[i] = (i % 1600) < 1200 ? (float)(Math.Sin(i * 0.1) * 0.25 + (rng.NextDouble() - 0.5) * 0.05) : 0.001f;
        window[10] = 0.998f;
        window[11] = -0.997f;

        SpeakerWindowQuality q = evaluator.Evaluate(window);
        Assert.True(q.AllFinite);
        Assert.Equal(0.998, q.Peak, precision: 5);
        Assert.Equal(2.0 / window.Length, q.ClippingRatio, precision: 8);
        Assert.True(q.SpeechSamples > 0);

        float[] badWindow = [.. window];
        badWindow[4000] = float.PositiveInfinity;
        Assert.False(evaluator.Evaluate(badWindow).AllFinite);

        // Timeline compaction benchmark (32k samples = 2s candidate measured 500 times).
        var timeline = new SpeakerAudioTimelineBuffer(capacitySamples: 64000, sampleRate);
        for (int pos = 0; pos < 48000; pos += 256)
        {
            var chunk = new float[256];
            for (int j = 0; j < 256; j++)
                chunk[j] = window[(pos + j) % window.Length];
            var range = new CaptureRange(1, pos, pos, pos, pos + 256, pos);
            var frame = new SpeakerCaptureFrame(range, 16000, 1, chunk, false, "fp", default, 0.02f);
            Assert.True(timeline.Append(in frame));
        }

        Assert.True(timeline.TryMeasureCompactedSpeech(1, 16000, 48000, 0.015f, false, 0.35f, 0.01f, out SpeakerCompactedSpeechMetrics mRef, out _));
        Assert.True(mRef.CompactedSpeechSamples > 0);

        // Warmup.
        for (int i = 0; i < 20; i++)
        {
            _ = evaluator.Evaluate(window);
            timeline.TryMeasureCompactedSpeech(1, 16000, 48000, 0.015f, false, 0.35f, 0.01f, out _, out _);
        }

        long startTs1 = Stopwatch.GetTimestamp();
        double rmsSum = 0;
        for (int i = 0; i < 2_000; i++)
            rmsSum += evaluator.Evaluate(window).Rms;
        double evalMs = Stopwatch.GetElapsedTime(startTs1).TotalMilliseconds;

        long startTs2 = Stopwatch.GetTimestamp();
        int compactedSum = 0;
        for (int i = 0; i < 500; i++)
        {
            timeline.TryMeasureCompactedSpeech(1, 16000, 48000, 0.015f, false, 0.35f, 0.01f, out SpeakerCompactedSpeechMetrics m, out _);
            compactedSum += m.CompactedSpeechSamples;
        }
        double compactMs = Stopwatch.GetElapsedTime(startTs2).TotalMilliseconds;

        long allocBefore = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 50; i++)
        {
            _ = evaluator.Evaluate(window);
            timeline.TryMeasureCompactedSpeech(1, 16000, 48000, 0.015f, false, 0.35f, 0.01f, out _, out _);
        }
        long alloc = GC.GetAllocatedBytesForCurrentThread() - allocBefore;

        output.WriteLine($"SpeakerWindowQualityEvaluator.Evaluate (2k x 8000): {evalMs:F3} ms (rmsSum={rmsSum:F4}); TryMeasureCompactedSpeech (500 x 32k): {compactMs:F3} ms (compacted={mRef.CompactedSpeechSamples}, sum={compactedSum}); steadyAlloc={alloc} B");
        Assert.Equal(0, alloc);
    }

    private static float ReferenceCosine(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        double dot = 0, n1 = 0, n2 = 0;
        for (int i = 0; i < a.Length; i++)
        {
            dot += (double)a[i] * b[i];
            n1 += (double)a[i] * a[i];
            n2 += (double)b[i] * b[i];
        }
        return Math.Clamp((float)(dot / (Math.Sqrt(n1) * Math.Sqrt(n2))), -1f, 1f);
    }
}
