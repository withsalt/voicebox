using System.Diagnostics;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Estimation;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Models;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Timeline;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Core.Services.AudioService.Models;
using Xunit;
using Xunit.Abstractions;

namespace VoiceBox.Assistant.Tests;

public sealed class RenderAwareDspPerformanceTests(ITestOutputHelper output)
{
    [Fact]
    public void Radix2Fft_BenchmarkAndAccuracy_AllPowerOfTwoSizes()
    {
        var rng = new Random(77);
        int[] sizes = [2, 4, 8, 16, 64, 512, 1024, 2048, 4096];
        foreach (int n in sizes)
        {
            var fft = new Radix2Fft(n);
            var origReal = new double[n];
            var origImag = new double[n];
            var real = new double[n];
            var imag = new double[n];
            for (int i = 0; i < n; i++)
            {
                origReal[i] = rng.NextDouble() * 2.0 - 1.0;
                origImag[i] = rng.NextDouble() * 2.0 - 1.0;
                real[i] = origReal[i];
                imag[i] = origImag[i];
            }

            fft.Forward(real, imag);
            if (n <= 64)
            {
                for (int k = 0; k < n; k++)
                {
                    double refR = 0, refI = 0;
                    for (int t = 0; t < n; t++)
                    {
                        double angle = -2.0 * Math.PI * k * t / n;
                        double c = Math.Cos(angle);
                        double s = Math.Sin(angle);
                        refR += origReal[t] * c - origImag[t] * s;
                        refI += origReal[t] * s + origImag[t] * c;
                    }
                    Assert.Equal(refR, real[k], precision: 10);
                    Assert.Equal(refI, imag[k], precision: 10);
                }
            }

            fft.Inverse(real, imag);
            for (int i = 0; i < n; i++)
            {
                Assert.Equal(origReal[i], real[i], precision: 10);
                Assert.Equal(origImag[i], imag[i], precision: 10);
            }
        }

        const int benchN = 2048;
        var benchFft = new Radix2Fft(benchN);
        var bReal = new double[benchN];
        var bImag = new double[benchN];
        for (int i = 0; i < benchN; i++)
        {
            bReal[i] = rng.NextDouble() * 2.0 - 1.0;
            bImag[i] = rng.NextDouble() * 2.0 - 1.0;
        }
        benchFft.Forward(bReal, bImag);
        benchFft.Inverse(bReal, bImag);

        long startTs = Stopwatch.GetTimestamp();
        for (int iter = 0; iter < 500; iter++)
        {
            benchFft.Forward(bReal, bImag);
            benchFft.Inverse(bReal, bImag);
        }
        double elapsedMs = Stopwatch.GetElapsedTime(startTs).TotalMilliseconds;

        long allocBefore = GC.GetAllocatedBytesForCurrentThread();
        for (int iter = 0; iter < 20; iter++)
        {
            benchFft.Forward(bReal, bImag);
            benchFft.Inverse(bReal, bImag);
        }
        long alloc = GC.GetAllocatedBytesForCurrentThread() - allocBefore;
        output.WriteLine($"Radix2Fft 2048 (500 fwd+inv pairs): {elapsedMs:F3} ms, steadyAlloc={alloc} B");
        Assert.Equal(0, alloc);
    }

    [Fact]
    public void CausalEchoCoherenceAnalyzer_MatchesDirectCrossCorrelationAndBenchmark()
    {
        var rng = new Random(101);
        var render = new float[2000];
        for (int i = 0; i < render.Length; i++)
            render[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        var analyzer = new CausalEchoCoherenceAnalyzer();
        (int w, int rLen, int maxLag)[] shapes = [(640, 800, 160), (960, 1120, 160), (865, 1025, 160), (320, 480, 160)];
        foreach ((int w, int rLen, int maxLag) in shapes)
        {
            var target = new float[w];
            int shift = 47;
            for (int i = 0; i < w; i++)
                target[i] = 0.7f * render[i + shift] + 0.1f * (float)(rng.NextDouble() * 2.0 - 1.0);

            double actual = analyzer.ComputePreEmphasizedCorrelation(target, render.AsSpan(0, rLen), maxLag);
            double expected = ReferencePreEmphasizedCorrelation(target, render.AsSpan(0, rLen), maxLag);
            Assert.Equal(expected, actual, precision: 11);
        }

        var mic960 = render.AsSpan(47, 960).ToArray();
        var post640 = render.AsSpan(47, 640).ToArray();
        _ = analyzer.ComputePreEmphasizedCorrelation(mic960, render.AsSpan(0, 1120), 160);
        _ = analyzer.ComputePreEmphasizedCorrelation(post640, render.AsSpan(0, 800), 160);

        long startTs = Stopwatch.GetTimestamp();
        double acc = 0;
        for (int i = 0; i < 500; i++)
        {
            acc += analyzer.ComputePreEmphasizedCorrelation(mic960, render.AsSpan(0, 1120), 160);
            acc += analyzer.ComputePreEmphasizedCorrelation(post640, render.AsSpan(0, 800), 160);
        }
        double elapsedMs = Stopwatch.GetElapsedTime(startTs).TotalMilliseconds;

        long allocBefore = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 20; i++)
        {
            _ = analyzer.ComputePreEmphasizedCorrelation(mic960, render.AsSpan(0, 1120), 160);
            _ = analyzer.ComputePreEmphasizedCorrelation(post640, render.AsSpan(0, 800), 160);
        }
        long alloc = GC.GetAllocatedBytesForCurrentThread() - allocBefore;
        output.WriteLine($"CausalEchoCoherenceAnalyzer (500 pre+post pairs): {elapsedMs:F3} ms, steadyAlloc={alloc} B, acc={acc:F4}");
        Assert.Equal(0, alloc);
    }

    [Fact]
    public void BoundedFractionalRenderBuffer_BulkAppendAndTryRead_MatchesReferenceAndBenchmarks()
    {
        var rng = new Random(202);
        const int capacity = 2048;
        var buffer = new BoundedFractionalRenderBuffer(capacity);
        var stream = new float[5000];
        for (int i = 0; i < stream.Length; i++)
            stream[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        for (int pos = 0; pos < stream.Length; pos += 256)
        {
            int len = Math.Min(256, stream.Length - pos);
            buffer.Append(stream.AsSpan(pos, len), pos);
        }

        Assert.Equal(capacity, buffer.Count);
        Assert.Equal(stream.Length - capacity, buffer.StartSample);
        Assert.Equal(stream.Length, buffer.EndSampleExclusive);

        var dstInt = new float[1120];
        var dstFrac = new float[1120];
        long readStart = stream.Length - 1500;
        Assert.True(buffer.TryRead(readStart, dstInt));
        for (int i = 0; i < dstInt.Length; i++)
            Assert.Equal(stream[readStart + i], dstInt[i]);

        double fracStart = readStart + 0.375;
        Assert.True(buffer.TryRead(fracStart, dstFrac));
        for (int i = 0; i < dstFrac.Length; i++)
        {
            float s0 = stream[readStart + i];
            float s1 = stream[readStart + i + 1];
            float expected = s0 + (s1 - s0) * 0.375f;
            Assert.Equal(expected, dstFrac[i], tolerance: 1e-6f);
        }

        long startTs = Stopwatch.GetTimestamp();
        for (int i = 0; i < 10_000; i++)
        {
            buffer.TryRead(readStart, dstInt);
            buffer.TryRead(fracStart, dstFrac);
        }
        double elapsedMs = Stopwatch.GetElapsedTime(startTs).TotalMilliseconds;

        long allocBefore = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 200; i++)
        {
            buffer.TryRead(readStart, dstInt);
            buffer.TryRead(fracStart, dstFrac);
        }
        long alloc = GC.GetAllocatedBytesForCurrentThread() - allocBefore;
        output.WriteLine($"BoundedFractionalRenderBuffer.TryRead (10k int+frac x 1120): {elapsedMs:F3} ms, steadyAlloc={alloc} B");
        Assert.Equal(0, alloc);
    }

    [Fact]
    public void RuntimeEchoProfile_BenchmarkAndNumericalDeterminism()
    {
        var profile = new RuntimeEchoProfile();
        var evidence = new RenderAwareDtdFrameEvidence(true, true, false, 0.12f, 0.10f, 0.08, 0.15, 0.85, 0.92, true, 0.012, 0.15, 0.40);

        for (int i = 0; i < 40; i++)
        {
            profile.Advance(20.0, 0.15);
            profile.ObserveEcho(in evidence, trustedEcho: true, 20.0);
        }

        RuntimeEchoProfileSnapshot baselineSnap = profile.Snapshot(0.15);

        long startTs = Stopwatch.GetTimestamp();
        double sum = 0;
        for (int i = 0; i < 20_000; i++)
        {
            profile.Advance(20.0, 0.15);
            if ((i & 7) == 0)
                profile.ObserveEcho(in evidence, trustedEcho: true, 20.0);
            RuntimeEchoProfileSnapshot snap = profile.Snapshot(0.15);
            sum += snap.PredictedCaptureRms + snap.PredictedPostAecRms + snap.PredictedResidualRatio;
        }
        double elapsedMs = Stopwatch.GetElapsedTime(startTs).TotalMilliseconds;

        long allocBefore = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 1_000; i++)
        {
            profile.Advance(20.0, 0.15);
            if ((i & 7) == 0)
                profile.ObserveEcho(in evidence, trustedEcho: true, 20.0);
            _ = profile.Snapshot(0.15);
        }
        long alloc = GC.GetAllocatedBytesForCurrentThread() - allocBefore;
        output.WriteLine(
            $"RuntimeEchoProfile (20k hops, 1/8 updates): {elapsedMs:F3} ms, steadyAlloc={alloc} B, "
            + $"snap=({baselineSnap.PredictedCaptureRms:F6},{baselineSnap.PredictedPostAecRms:F6},{baselineSnap.PredictedResidualRatio:F6}), sum={sum:F4}");
        Assert.Equal(0, alloc);
    }

    [Fact]
    public void CompositeRenderDelayEstimator_GccPhat_BenchmarkAccuracyAndColdStartZeroAlloc()
    {
        var rng = new Random(303);
        const int trueDelay = 1280;
        var render = new float[16000 * 2];
        var mic = new float[render.Length];
        for (int i = 0; i < render.Length; i++)
            render[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        for (int i = trueDelay; i < mic.Length; i++)
            mic[i] = 0.6f * render[i - trueDelay] + 0.02f * (float)(rng.NextDouble() * 2.0 - 1.0);

        // Warm Tiered PGO JIT on fresh instances, then verify a BRAND-NEW cold-start instance allocates 0 B (pre-allocated 2048 Hann window).
        for (int w = 0; w < 5; w++)
        {
            using var warmup = new CompositeRenderDelayEstimator(new NullPrimaryDelayEstimator(), maxDelayMs: 800);
            for (int pos = 0; pos + 320 <= render.Length; pos += 320)
                _ = warmup.Process(render.AsSpan(pos, 320), mic.AsSpan(pos, 320));
        }

        RenderDelayEstimate last = default;
        long coldStartAlloc = long.MaxValue;
        double elapsedMs = 0;
        for (int attempt = 0; attempt < 2; attempt++)
        {
            using var estimator = new CompositeRenderDelayEstimator(new NullPrimaryDelayEstimator(), maxDelayMs: 800);
            RenderDelayEstimate currentLast = default;
            long allocBefore = GC.GetAllocatedBytesForCurrentThread();
            long startTs = Stopwatch.GetTimestamp();
            for (int pos = 0; pos + 320 <= render.Length; pos += 320)
            {
                RenderDelayEstimate est = estimator.Process(render.AsSpan(pos, 320), mic.AsSpan(pos, 320));
                if (est.HasEstimate)
                    currentLast = est;
            }
            elapsedMs = Stopwatch.GetElapsedTime(startTs).TotalMilliseconds;
            coldStartAlloc = Math.Min(coldStartAlloc, GC.GetAllocatedBytesForCurrentThread() - allocBefore);
            last = currentLast;
            if (coldStartAlloc == 0)
                break;
        }
        output.WriteLine(
            $"CompositeRenderDelayEstimator (2s audio, GCC-PHAT): {elapsedMs:F3} ms, coldStartAlloc={coldStartAlloc} B, "
            + $"estDelay={last.DelaySamples:F2} (true={trueDelay}), conf={last.Confidence:F4}");
        Assert.Equal(0, coldStartAlloc);
        Assert.True(last.HasEstimate);
        Assert.InRange(Math.Abs(last.DelaySamples - trueDelay), 0, 16);
    }

    [Fact]
    public void TimelineResamplers_16kMonoFastPath_MatchesExactChunkBoundariesSanitizesNonFiniteAndZeroAlloc()
    {
        var mono = new TimelineMonoResampler();
        var dst = new BoundedFractionalRenderBuffer(64);
        float[] c1 = [0.1f, 0.2f, 0.3f, 0.4f];
        float[] c2 = [float.NaN];
        float[] c3 = [0.6f, float.PositiveInfinity, 0.8f];

        CaptureRange r1 = new(1, 0, 0, 0, 4, 10);
        CaptureRange r2 = new(1, 1, 1, 4, 5, 20);
        CaptureRange r3 = new(1, 2, 2, 5, 8, 30);
        Assert.Equal(TimelineAppendStatus.Appended, mono.TryAppend(CaptureSignalTimeline.FromWholeBuffer(in r1, c1.Length), c1, 16000, 1, 0, 1, dst));
        Assert.Equal(TimelineAppendStatus.Appended, mono.TryAppend(CaptureSignalTimeline.FromWholeBuffer(in r2, c2.Length), c2, 16000, 1, 0, 1, dst));
        Assert.Equal(TimelineAppendStatus.Appended, mono.TryAppend(CaptureSignalTimeline.FromWholeBuffer(in r3, c3.Length), c3, 16000, 1, 0, 1, dst));

        Assert.Equal(8, dst.Count);
        var actualMono = new float[8];
        Assert.True(dst.TryRead(0, actualMono));
        Assert.Equal([0.1f, 0.2f, 0.3f, 0.4f, 0f, 0.6f, 0f, 0.8f], actualMono);

        // TimelinePairResampler.AppendPairs: 16k mono finite zero-copy + non-finite sanitization.
        var pair = new TimelinePairResampler();
        var sink = new RecordingPairChunkSink();
        var micScratch = new float[320];
        var renScratch = new float[320];
        pair.AppendPairs(c1, [1f, 2f, 3f, 4f], 1, 16000, micScratch, renScratch, sink);
        pair.AppendPairs(c2, [5f], 1, 16000, micScratch, renScratch, sink);
        pair.AppendPairs(c3, [6f, float.NegativeInfinity, 8f], 1, 16000, micScratch, renScratch, sink);
        Assert.Equal([0.1f, 0.2f, 0.3f, 0.4f, 0f, 0.6f, 0f, 0.8f], sink.Microphone);
        Assert.Equal([1f, 2f, 3f, 4f, 5f, 6f, 0f, 8f], sink.Render);
        Assert.Equal(3, sink.ChunkCallCount);

        // 48k stereo downsampling verification.
        var stereoPair = new TimelinePairResampler();
        var stereoSink = new RecordingPairChunkSink();
        float[] stereoMic = Enumerable.Repeat(0.5f, 960 * 2).ToArray();
        float[] stereoRen = Enumerable.Repeat(0.25f, 960 * 2).ToArray();
        stereoPair.AppendPairs(stereoMic, stereoRen, 2, 48000, micScratch, renScratch, stereoSink);
        Assert.True(stereoSink.Microphone.Count >= 319);
        Assert.All(stereoSink.Microphone, static s => Assert.InRange(s, 0.499f, 0.501f));
        Assert.All(stereoSink.Render, static s => Assert.InRange(s, 0.249f, 0.251f));

        // Steady-state 16k mono zero-allocation gate on both mono and pair resamplers.
        var countingSink = new CountingPairChunkSink();
        float[] frame16k = new float[320];
        Array.Fill(frame16k, 0.25f);
        CaptureRange warmupRange = new(1, 0, 0, 0, frame16k.Length, 0);
        mono.Reset();
        dst.Reset();
        pair.Reset();
        _ = mono.TryAppend(CaptureSignalTimeline.FromWholeBuffer(in warmupRange, frame16k.Length), frame16k, 16000, 1, 0, 1, dst);
        pair.AppendPairs(frame16k, frame16k, 1, 16000, micScratch, renScratch, countingSink);

        int badStatus = 0;
        long allocBefore = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 1; i <= 200; i++)
        {
            long start = (long)i * frame16k.Length;
            CaptureRange range = new(1, i, i, start, start + frame16k.Length, i * 20L);
            if (mono.TryAppend(CaptureSignalTimeline.FromWholeBuffer(in range, frame16k.Length), frame16k, 16000, 1, 0, 1, dst)
                != TimelineAppendStatus.Appended)
            {
                badStatus++;
            }
            pair.AppendPairs(frame16k, frame16k, 1, 16000, micScratch, renScratch, countingSink);
        }

        long allocAfter = GC.GetAllocatedBytesForCurrentThread();
        Assert.Equal(0, badStatus);
        Assert.Equal(0, allocAfter - allocBefore);
        Assert.Equal(201, countingSink.ChunkCount);
    }

    private sealed class CountingPairChunkSink : ITimelinePairChunkSink
    {
        public int ChunkCount { get; private set; }

        public void OnResampledPairChunk(ReadOnlySpan<float> microphone, ReadOnlySpan<float> render) => ChunkCount++;
    }

    private static double ReferencePreEmphasizedCorrelation(ReadOnlySpan<float> target, ReadOnlySpan<float> render, int maxLag)
    {
        const double alpha = 0.85;
        int wPe = target.Length - 1;
        int rPe = render.Length - 1;
        int lagCount = Math.Min(maxLag, render.Length - target.Length) + 1;
        var tPe = new double[wPe];
        var rPeArr = new double[rPe];
        double tEnergy = 0;
        for (int i = 0; i < wPe; i++)
        {
            tPe[i] = target[i + 1] - alpha * target[i];
            tEnergy += tPe[i] * tPe[i];
        }
        for (int i = 0; i < rPe; i++)
            rPeArr[i] = render[i + 1] - alpha * render[i];

        double bestSigned = 0;
        double bestAbs = 0;
        for (int k = 0; k < lagCount; k++)
        {
            double dot = 0, rEnergy = 0;
            for (int i = 0; i < wPe; i++)
            {
                double rv = rPeArr[i + k];
                dot += tPe[i] * rv;
                rEnergy += rv * rv;
            }
            if (rEnergy <= 1e-12) continue;
            double corr = dot / Math.Sqrt(tEnergy * rEnergy);
            if (Math.Abs(corr) > bestAbs)
            {
                bestAbs = Math.Abs(corr);
                bestSigned = corr;
            }
        }
        return Math.Clamp(bestSigned, -1.0, 1.0);
    }
}
