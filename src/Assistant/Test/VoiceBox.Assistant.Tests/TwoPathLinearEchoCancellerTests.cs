using System.Diagnostics;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Estimation;
using Xunit;
using Xunit.Abstractions;

namespace VoiceBox.Assistant.Tests;

public sealed class TwoPathLinearEchoCancellerTests(ITestOutputHelper output)
{
    [Fact]
    public void TwoPathLinearEchoCanceller_MatchesPythonReferenceCheckpoints_AndStreaming320HopMatchesBlock256()
    {
        const int totalSamples = 16000 * 2;
        float[] render = GenerateLcgSignal(totalSamples, seed: 12345UL);
        float[] near = new float[totalSamples];
        for (int i = 19200; i < 28800; i++)
        {
            double t = i / 16000.0;
            near[i] = (float)(0.18 * Math.Sin(2.0 * Math.PI * 440.0 * t) + 0.12 * Math.Sin(2.0 * Math.PI * 1120.0 * t));
        }

        float[] mic = ApplyRir(render, near, [(40, 0.55f), (112, -0.30f), (290, 0.18f), (620, -0.09f)]);
        float[] pNearHops = new float[totalSamples / 320];
        for (int h = 60; h < 90; h++)
            pNearHops[h] = 0.92f;

        // 1. Exact 256-sample block parity against Python linear_aec_frontend.two_path_linear_pbfdaf.
        var blockCanceller = new TwoPathLinearEchoCanceller();
        var blockOut = new float[totalSamples];
        for (int s = 0; s < totalSamples; s += TwoPathLinearEchoCanceller.BlockSize)
        {
            int dtdIdx = Math.Clamp(s / 320 - 1, 0, pNearHops.Length - 1);
            blockCanceller.Process(
                mic.AsSpan(s, TwoPathLinearEchoCanceller.BlockSize),
                render.AsSpan(s, TwoPathLinearEchoCanceller.BlockSize),
                blockOut.AsSpan(s, TwoPathLinearEchoCanceller.BlockSize),
                pNearHops[dtdIdx]);
        }

        Assert.True(blockCanceller.IsMainFilterActive);
        double erleDb = ComputeErleDb(mic.AsSpan(12800, 6400), blockOut.AsSpan(12800, 6400));
        double dtCorr = ComputeCorrelation(blockOut.AsSpan(19520, 8960), near.AsSpan(19520, 8960));
        output.WriteLine($"Block256 ERLE={erleDb:F3} dB (Python=21.469 dB), DT corr={dtCorr:F6} (Python=0.999647)");

        Assert.InRange(erleDb, 21.0, 22.0);
        Assert.True(dtCorr > 0.999, $"Expected near-end DT correlation > 0.999, got {dtCorr:F6}.");

        // Exact sample checkpoints from Python linear_aec_frontend.py (float32 vs double FFT tolerance 1e-4).
        (int index, float expected)[] pythonCheckpoints =
        [
            (255, -0.030272909f),
            (512, 0.156430334f),
            (5120, 0.004119724f),
            (14000, -0.005205423f),
            (19600, -0.002234638f),
            (24000, 0.007764354f),
            (31000, 0.000370096f),
        ];
        foreach ((int index, float expected) in pythonCheckpoints)
        {
            Assert.True(
                Math.Abs(blockOut[index] - expected) < 2e-4f,
                $"Sample[{index}] mismatch: expected {expected:F6}, got {blockOut[index]:F6} (diff={Math.Abs(blockOut[index] - expected):E3}).");
        }

        // 2. Zero-latency 320-sample DTD hop streaming produces mathematically equivalent echo cancellation and DT preservation.
        var hopCanceller = new TwoPathLinearEchoCanceller();
        var hopOut = new float[totalSamples];
        for (int h = 0; h < pNearHops.Length; h++)
        {
            int s = h * 320;
            float prevPn = h > 0 ? pNearHops[h - 1] : 0f;
            hopCanceller.Process(mic.AsSpan(s, 320), render.AsSpan(s, 320), hopOut.AsSpan(s, 320), prevPn);
        }

        double hopErleDb = ComputeErleDb(mic.AsSpan(12800, 6400), hopOut.AsSpan(12800, 6400));
        double hopDtCorr = ComputeCorrelation(hopOut.AsSpan(19520, 8960), near.AsSpan(19520, 8960));
        double streamParityCorr = ComputeCorrelation(blockOut.AsSpan(12800, 16000), hopOut.AsSpan(12800, 16000));
        output.WriteLine($"Hop320 ERLE={hopErleDb:F3} dB, DT corr={hopDtCorr:F6}, block-vs-hop corr={streamParityCorr:F6}");

        Assert.True(hopErleDb >= 20.0, $"Expected 320-hop ERLE >= 20 dB, got {hopErleDb:F3} dB.");
        Assert.True(hopDtCorr > 0.999, $"Expected 320-hop DT correlation > 0.999, got {hopDtCorr:F6}.");
        Assert.True(streamParityCorr > 0.999, $"Expected block-vs-hop correlation > 0.999, got {streamParityCorr:F6}.");
    }

    [Fact]
    public void TwoPathLinearEchoCanceller_LargeCoarseDelayAndAbruptRirChange_TracksDelayAndBypassesSafely()
    {
        const int totalSamples = 16000 * 4;
        float[] render = GenerateLcgSignal(totalSamples, seed: 999UL);

        // 200 ms (3200 samples) coarse delay + multi-tap tail in first 2s, then abrupt phase-inverted RIR change at 2.0s.
        float[] mic = new float[totalSamples];
        for (int i = 0; i < totalSamples; i++)
        {
            if (i < 32000)
            {
                if (i >= 3240) mic[i] += 0.60f * render[i - 3240];
                if (i >= 3400) mic[i] -= 0.25f * render[i - 3400];
            }
            else
            {
                // Abrupt sign-flip RIR change (worst case for linear filter before reconvergence).
                if (i >= 3240) mic[i] -= 0.60f * render[i - 3240];
                if (i >= 3400) mic[i] += 0.25f * render[i - 3400];
            }
        }

        var canceller = new TwoPathLinearEchoCanceller();
        var outAudio = new float[totalSamples];
        for (int s = 0; s < totalSamples; s += 320)
        {
            int? delayHint = s >= 1600 ? 3240 : null;
            canceller.Process(mic.AsSpan(s, 320), render.AsSpan(s, 320), outAudio.AsSpan(s, 320), previousNearEndProbability: 0.02f, delayEstimateSamples: delayHint);
        }

        Assert.True(canceller.IsMainFilterActive);
        Assert.Equal(3240 - TwoPathLinearEchoCanceller.DelayHeadroomSamples, canceller.MainDelaySamples);
        double erleBeforeChange = ComputeErleDb(mic.AsSpan(19200, 12800), outAudio.AsSpan(19200, 12800));
        // Right after abrupt RIR inversion [32000..33600), bypass prevents runaway energy (> 1.4x mic energy).
        double micPostEnergy = MeanSquare(mic.AsSpan(32000, 1600));
        double outPostEnergy = MeanSquare(outAudio.AsSpan(32000, 1600));
        // After reconvergence [51200..64000), echo is cancelled again.
        double erleAfterReconverge = ComputeErleDb(mic.AsSpan(51200, 12800), outAudio.AsSpan(51200, 12800));
        output.WriteLine($"Delayed ERLE before={erleBeforeChange:F2} dB, post-flip ratio={outPostEnergy / micPostEnergy:F3}, after reconverge={erleAfterReconverge:F2} dB");

        Assert.True(erleBeforeChange >= 15.0, $"Expected delayed ERLE >= 15 dB, got {erleBeforeChange:F2} dB.");
        Assert.True(outPostEnergy <= 1.45 * micPostEnergy, $"Bypass guard failed after abrupt RIR flip: ratio={outPostEnergy / micPostEnergy:F3}.");
        Assert.True(erleAfterReconverge >= 12.0, $"Expected reconverged ERLE >= 12 dB, got {erleAfterReconverge:F2} dB.");
        Assert.All(outAudio, static sample => Assert.True(float.IsFinite(sample) && sample is >= -1f and <= 1f));

        canceller.Reset();
        Assert.False(canceller.IsMainFilterActive);
        Assert.Equal(0, canceller.MainDelaySamples);
        Assert.Equal(0, canceller.ShadowDelaySamples);
    }

    [Fact]
    public void TwoPathLinearEchoCanceller_SteadyStateHop320_ZeroAllocationsAndRealtimeFast()
    {
        const int hop = 320;
        float[] render = GenerateLcgSignal(hop * 200, seed: 42UL);
        float[] mic = ApplyRir(render, new float[render.Length], [(32, 0.5f), (160, -0.25f)]);
        var canceller = new TwoPathLinearEchoCanceller();
        var outHop = new float[hop];

        // Warm up JIT and promote Main filter.
        for (int h = 0; h < 60; h++)
            canceller.Process(mic.AsSpan(h * hop, hop), render.AsSpan(h * hop, hop), outHop, 0.02f, 32);
        Assert.True(canceller.IsMainFilterActive);

        long allocBefore = GC.GetAllocatedBytesForCurrentThread();
        long startTs = Stopwatch.GetTimestamp();
        for (int h = 60; h < 200; h++)
            canceller.Process(mic.AsSpan(h * hop, hop), render.AsSpan(h * hop, hop), outHop, 0.02f, 32);
        double totalMs = Stopwatch.GetElapsedTime(startTs).TotalMilliseconds;
        long allocBytes = GC.GetAllocatedBytesForCurrentThread() - allocBefore;
        double msPerHop = totalMs / 140.0;
        output.WriteLine($"TwoPathLinearEchoCanceller 320-hop: {msPerHop:F4} ms/hop, steadyAlloc={allocBytes} B");

        Assert.Equal(0, allocBytes);
        Assert.True(msPerHop < 1.0, $"Expected < 1.0 ms/hop even in Debug, got {msPerHop:F4} ms/hop.");
    }

    private static float[] GenerateLcgSignal(int length, ulong seed)
    {
        var result = new float[length];
        ulong state = seed;
        for (int i = 0; i < length; i++)
        {
            unchecked
            {
                state = state * 6364136223846793005UL + 1442695040888963407UL;
            }
            double u = (state >> 40) / (double)(1UL << 24);
            result[i] = (float)((u * 2.0 - 1.0) * 0.25);
        }
        return result;
    }

    private static float[] ApplyRir(float[] render, float[] near, (int Delay, float Gain)[] taps)
    {
        var mic = new float[render.Length];
        for (int i = 0; i < render.Length; i++)
        {
            float sum = near[i];
            for (int t = 0; t < taps.Length; t++)
            {
                int src = i - taps[t].Delay;
                if (src >= 0)
                    sum += taps[t].Gain * render[src];
            }
            mic[i] = sum;
        }
        return mic;
    }

    private static double MeanSquare(ReadOnlySpan<float> samples)
    {
        double sum = 0.0;
        for (int i = 0; i < samples.Length; i++)
            sum += (double)samples[i] * samples[i];
        return samples.IsEmpty ? 0.0 : sum / samples.Length;
    }

    private static double ComputeErleDb(ReadOnlySpan<float> mic, ReadOnlySpan<float> residual)
        => 10.0 * Math.Log10((MeanSquare(mic) + 1e-12) / (MeanSquare(residual) + 1e-12));

    private static double ComputeCorrelation(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        double meanA = 0, meanB = 0;
        for (int i = 0; i < a.Length; i++)
        {
            meanA += a[i];
            meanB += b[i];
        }
        meanA /= a.Length;
        meanB /= b.Length;
        double num = 0, denA = 0, denB = 0;
        for (int i = 0; i < a.Length; i++)
        {
            double da = a[i] - meanA;
            double db = b[i] - meanB;
            num += da * db;
            denA += da * da;
            denB += db * db;
        }
        return num / Math.Sqrt(denA * denB + 1e-18);
    }
}
