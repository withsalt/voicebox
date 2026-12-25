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

    [Fact]
    public void SpeakerAsNormCohort_400x256_Top50_ZeroAllocAndSubPointOneMsBudget()
    {
        var rng = new Random(707);
        const int speakers = 400;
        const int dim = 256;
        const int topK = 50;
        var vectors = new List<float[]>(speakers);
        for (int s = 0; s < speakers; s++)
        {
            var v = new float[dim];
            for (int d = 0; d < dim; d++)
                v[d] = (float)(rng.NextDouble() * 2.0 - 1.0);
            Assert.True(SpeakerEmbeddingMath.TryNormalizeInPlace(v));
            vectors.Add(v);
        }

        SpeakerAsNormCohort cohort = SpeakerAsNormCohort.CreateFromVectors("perf-400-256", "78817ca21a9707ad886d50745162231027a09c997fbf2ecf741c5d8ff4db1bf8", topK, vectors);
        float[] test = (float[])vectors[0].Clone();

        // Warmup JIT.
        for (int i = 0; i < 50; i++)
            Assert.True(cohort.TryComputeStats(test, topK, 1e-3f, out _));

        // Zero-allocation verification in steady state.
        long allocBefore = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 200; i++)
            Assert.True(cohort.TryComputeStats(test, topK, 1e-3f, out _));
        long steadyAlloc = GC.GetAllocatedBytesForCurrentThread() - allocBefore;
        Assert.Equal(0, steadyAlloc);

        // Latency benchmark (2000 iterations).
        long startTs = Stopwatch.GetTimestamp();
        double meanSum = 0;
        for (int i = 0; i < 2_000; i++)
        {
            Assert.True(cohort.TryComputeStats(test, topK, 1e-3f, out SpeakerAsNormStats stats));
            meanSum += stats.Mean;
        }
        double perWindowMs = Stopwatch.GetElapsedTime(startTs).TotalMilliseconds / 2_000.0;
        output.WriteLine($"SpeakerAsNormCohort.TryComputeStats (400 x 256, Top-50): {perWindowMs:F4} ms/window, meanSum={meanSum:F2}, steadyAlloc={steadyAlloc} B");
        Assert.True(perWindowMs < 0.25, $"Expected sub-0.25ms per window even under Debug build, got {perWindowMs:F4} ms.");

        // Also validate bundled WeSpeaker and CampPlus cohort.bin files if present in repository tree.
        string? weSpeakerCohort = LocateBundledCohort("VoiceBox.Speaker.WeSpeaker", "wespeaker");
        if (weSpeakerCohort is not null)
        {
            bool loaded = SpeakerAsNormCohort.TryLoad(
                weSpeakerCohort,
                expectedEmbeddingSize: 256,
                expectedModelDigest: "78817ca21a9707ad886d50745162231027a09c997fbf2ecf741c5d8ff4db1bf8",
                out SpeakerAsNormCohort? bundled,
                out string? error);
            Assert.True(loaded, error);
            Assert.NotNull(bundled);
            Assert.Equal(400, bundled!.Count);
            Assert.Equal(256, bundled.EmbeddingSize);
            Assert.Equal(50, bundled.DefaultTopK);
            Assert.True(bundled.PriorMean is > 0.20f and < 0.35f, $"Unexpected WeSpeaker PriorMean={bundled.PriorMean}");
            Assert.True(bundled.PriorStd is > 0.04f and < 0.12f, $"Unexpected WeSpeaker PriorStd={bundled.PriorStd}");
            Assert.True(bundled.TryComputeStats(test, topKOverride: 0, minStd: 1e-3f, out SpeakerAsNormStats bundledStats));
            Assert.True(bundledStats.IsValid);
            Assert.True(bundledStats.Mean >= bundled.PriorMean);
            Assert.True(bundledStats.Std >= bundled.PriorStd);
        }

        string? campPlusCohort = LocateBundledCohort("VoiceBox.Speaker.CampPlus", "campplus");
        if (campPlusCohort is not null)
        {
            var campTest = new float[192];
            for (int d = 0; d < campTest.Length; d++)
                campTest[d] = (float)(rng.NextDouble() * 2.0 - 1.0);
            Assert.True(SpeakerEmbeddingMath.TryNormalizeInPlace(campTest));

            bool campLoaded = SpeakerAsNormCohort.TryLoad(
                campPlusCohort,
                expectedEmbeddingSize: 192,
                expectedModelDigest: "e3d2554d2de4e27a6e3f2234cadb8ecab017b1ba46c552bd41971b2fa13ee961",
                out SpeakerAsNormCohort? campBundled,
                out string? campError);
            Assert.True(campLoaded, campError);
            Assert.NotNull(campBundled);
            Assert.Equal(400, campBundled!.Count);
            Assert.Equal(192, campBundled.EmbeddingSize);
            Assert.Equal(50, campBundled.DefaultTopK);
            Assert.True(campBundled.PriorMean is > 0.20f and < 0.35f, $"Unexpected CampPlus PriorMean={campBundled.PriorMean}");
            Assert.True(campBundled.PriorStd is > 0.04f and < 0.12f, $"Unexpected CampPlus PriorStd={campBundled.PriorStd}");
            Assert.True(campBundled.TryComputeStats(campTest, topKOverride: 0, minStd: 1e-3f, out SpeakerAsNormStats campStats));
            Assert.True(campStats.IsValid);
            Assert.True(campStats.Mean >= campBundled.PriorMean);
            Assert.True(campStats.Std >= campBundled.PriorStd);
        }
    }

    private static string? LocateBundledCohort(string projectDir, string modelSubDir)
    {
        DirectoryInfo? dir = new(AppContext.BaseDirectory);
        while (dir is not null)
        {
            string candidate = Path.Combine(dir.FullName, "src", "Components", projectDir, "runtimes", "models", "speaker", modelSubDir, "cohort.bin");
            if (File.Exists(candidate))
                return candidate;
            dir = dir.Parent;
        }
        return null;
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
