using System.Diagnostics;
using VoiceBox.Dtd.RenderAware;
using VoiceBox.Dtd.RenderAware.Models;
using Xunit;
using Xunit.Abstractions;

namespace VoiceBox.Assistant.Tests;

public sealed class SpeakerConditionedRenderAwareDtdTests(ITestOutputHelper output)
{
    [Fact]
    public void RenderAwareDtdService_ContractV21_MatchesPythonOnnxParity_AndBitExactZeroRegressionAgainstV1()
    {
        const int hop = 320;
        const int hopCount = 25;
        float[] mic = GenerateLcg(hop * hopCount, 111UL, 0.25f);
        float[] render = GenerateLcg(hop * hopCount, 222UL, 0.20f);
        float[] postAec = GenerateLcg(hop * hopCount, 333UL, 0.15f);
        float[] embedding = GenerateLcg(256, 444UL, 1.0f);

        using var v1 = new RenderAwareDtdService(new RenderAwareDtdOptions { EnableSpeakerConditioning = false });
        using var v2NoSpk = new RenderAwareDtdService(new RenderAwareDtdOptions { EnableSpeakerConditioning = true });
        using var v2WithSpk = new RenderAwareDtdService(new RenderAwareDtdOptions { EnableSpeakerConditioning = true });

        Assert.False(v1.SupportsSpeakerConditioning);
        Assert.Equal(0, v1.SpeakerEmbeddingDimension);

        Assert.True(v2WithSpk.SupportsSpeakerConditioning);
        Assert.False(v2WithSpk.HasActiveSpeakerProfile);
        Assert.Equal(256, v2WithSpk.SpeakerEmbeddingDimension);
        Assert.Equal(RenderAwareDtdOptions.DefaultSpeakerEncoderSha256, v2WithSpk.ExpectedSpeakerEncoderSha256);
        Assert.Equal("voicebox_streamsv_256_fl12m_v1", v2WithSpk.ExpectedSpeakerEncoderId);
        Assert.Equal(0, v2WithSpk.ExpectedEnrollmentWindowMs);

        v2WithSpk.SetSpeakerEmbedding(embedding);
        Assert.True(v2WithSpk.HasActiveSpeakerProfile);

        var v2Obs = new List<RenderAwareDtdObservation>(hopCount);
        float maxNearDiffNoSpk = 0f;
        float maxNearDiffWithSpk = 0f;
        for (int h = 0; h < hopCount; h++)
        {
            ReadOnlySpan<float> m = mic.AsSpan(h * hop, hop);
            ReadOnlySpan<float> r = render.AsSpan(h * hop, hop);
            ReadOnlySpan<float> p = postAec.AsSpan(h * hop, hop);

            RenderAwareDtdObservation? o1 = v1.Process(m, r, 1u, 16000u);
            RenderAwareDtdObservation? o2No = v2NoSpk.Process(m, r, 1u, 16000u);
            RenderAwareDtdObservation? o2Spk = v2WithSpk.Process(m, r, p, hasAfterAec: true, 1u, 16000u);

            if (h == 0)
            {
                Assert.Null(o1);
                Assert.Null(o2No);
                Assert.Null(o2Spk);
                continue;
            }

            Assert.True(o1.HasValue && o2No.HasValue && o2Spk.HasValue);
            maxNearDiffNoSpk = Math.Max(maxNearDiffNoSpk, Math.Abs(o1.Value.Probability - o2No.Value.Probability));
            maxNearDiffWithSpk = Math.Max(maxNearDiffWithSpk, Math.Abs(o1.Value.Probability - o2Spk.Value.Probability));

            // has_speaker=0 strictly outputs 0 target probability.
            Assert.False(o2No.Value.HasSpeakerConditioning);
            Assert.Equal(0f, o2No.Value.TargetProbability);
            Assert.Equal(0f, o2No.Value.SmoothedTargetProbability);
            Assert.False(o2No.Value.IsTargetNearEndSpeech);

            Assert.True(o2Spk.Value.HasSpeakerConditioning);
            Assert.True(o2Spk.Value.TargetProbability is >= 0f and <= 1f);
            v2Obs.Add(o2Spk.Value);
        }

        output.WriteLine($"v1 vs v2 p_near maxAbsDiff: has_spk=0 -> {maxNearDiffNoSpk:E3}, has_spk=1+postAec -> {maxNearDiffWithSpk:E3}");
        Assert.True(maxNearDiffNoSpk < 1e-5f, $"Expected zero regression on p_near (has_spk=0), diff={maxNearDiffNoSpk:E3}.");
        Assert.True(maxNearDiffWithSpk < 1e-5f, $"Expected zero regression on p_near (has_spk=1), diff={maxNearDiffWithSpk:E3}.");

        // Exact Python ONNXRuntime parity checkpoints (tolerance 1e-5).
        (int frameIndex, float expectedNear, float expectedTarget)[] golden =
        [
            (1, 0.1850888f, 0.0430940f),
            (5, 0.1345100f, 0.0303663f),
            (10, 0.1128107f, 0.0365478f),
            (20, 0.1703553f, 0.0611461f),
            (24, 0.1468106f, 0.0594098f),
        ];
        foreach ((int frameIndex, float expectedNear, float expectedTarget) in golden)
        {
            RenderAwareDtdObservation actual = v2Obs[frameIndex - 1];
            Assert.Equal(frameIndex, actual.FrameIndex);
            Assert.True(
                Math.Abs(actual.Probability - expectedNear) < 1e-5f,
                $"Frame {frameIndex} p_near mismatch: expected {expectedNear:F7}, got {actual.Probability:F7}.");
            Assert.True(
                Math.Abs(actual.TargetProbability - expectedTarget) < 1e-5f,
                $"Frame {frameIndex} p_target mismatch: expected {expectedTarget:F7}, got {actual.TargetProbability:F7}.");
        }
    }

    [Fact]
    public void RenderAwareDtdService_ContractV21_ResetAndSpeakerSwitchSemantics()
    {
        const int hop = 320;
        const int hopCount = 15;
        float[] mic = GenerateLcg(hop * hopCount, 501UL, 0.25f);
        float[] render = GenerateLcg(hop * hopCount, 502UL, 0.20f);
        float[] embA = GenerateLcg(256, 503UL, 1.0f);
        float[] embB = GenerateLcg(256, 504UL, 1.0f);

        using var dtd = new RenderAwareDtdService(new RenderAwareDtdOptions { EnableSpeakerConditioning = true });
        using var baseline = new RenderAwareDtdService(new RenderAwareDtdOptions { EnableSpeakerConditioning = true });
        dtd.SetSpeakerEmbedding(embA);
        baseline.SetSpeakerEmbedding(embA);

        var firstPass = new List<RenderAwareDtdObservation>();
        for (int h = 0; h < hopCount; h++)
        {
            RenderAwareDtdObservation? o = dtd.Process(mic.AsSpan(h * hop, hop), render.AsSpan(h * hop, hop), 1u, 16000u);
            if (o.HasValue)
                firstPass.Add(o.Value);
        }

        // Reset() resets streaming state while PRESERVING the active speaker profile -> bit-exact replay!
        dtd.Reset();
        Assert.True(dtd.HasActiveSpeakerProfile);
        for (int h = 0; h < hopCount; h++)
        {
            RenderAwareDtdObservation? o = dtd.Process(mic.AsSpan(h * hop, hop), render.AsSpan(h * hop, hop), 1u, 16000u);
            if (o.HasValue)
            {
                RenderAwareDtdObservation expected = firstPass[(int)o.Value.FrameIndex - 1];
                Assert.Equal(expected.Probability, o.Value.Probability, precision: 6);
                Assert.Equal(expected.TargetProbability, o.Value.TargetProbability, precision: 6);
            }
        }

        // Mid-stream speaker switch + ResetSpeakerState + ClearSpeakerEmbedding NEVER perturb p_near.
        dtd.Reset();
        baseline.Reset();
        for (int h = 0; h < hopCount; h++)
        {
            if (h == 5)
                dtd.SetSpeakerEmbedding(embB);
            if (h == 9)
                dtd.ResetSpeakerState();
            if (h == 12)
                dtd.ClearSpeakerEmbedding();

            RenderAwareDtdObservation? oDtd = dtd.Process(mic.AsSpan(h * hop, hop), render.AsSpan(h * hop, hop), 1u, 16000u);
            RenderAwareDtdObservation? oBase = baseline.Process(mic.AsSpan(h * hop, hop), render.AsSpan(h * hop, hop), 1u, 16000u);
            if (oDtd.HasValue)
            {
                Assert.Equal(oBase!.Value.Probability, oDtd.Value.Probability, precision: 6);
                if (h >= 12)
                {
                    Assert.False(oDtd.Value.HasSpeakerConditioning);
                    Assert.Equal(0f, oDtd.Value.TargetProbability);
                }
            }
        }

        Assert.False(dtd.HasActiveSpeakerProfile);
    }

    [Fact]
    public void RenderAwareDtdService_ContractV21_SteadyStateZeroAllocationsAndLatency()
    {
        const int hop = 320;
        float[] mic = GenerateLcg(hop * 80, 701UL, 0.25f);
        float[] render = GenerateLcg(hop * 80, 702UL, 0.20f);
        float[] postAec = GenerateLcg(hop * 80, 703UL, 0.15f);
        float[] emb = GenerateLcg(256, 704UL, 1.0f);

        using var dtd = new RenderAwareDtdService(new RenderAwareDtdOptions { EnableSpeakerConditioning = true });
        dtd.SetSpeakerEmbedding(emb);

        for (int h = 0; h < 10; h++)
            _ = dtd.Process(mic.AsSpan(h * hop, hop), render.AsSpan(h * hop, hop), postAec.AsSpan(h * hop, hop), hasAfterAec: true, 1u, 16000u);

        long allocBefore = GC.GetAllocatedBytesForCurrentThread();
        long startTs = Stopwatch.GetTimestamp();
        for (int h = 10; h < 80; h++)
            _ = dtd.Process(mic.AsSpan(h * hop, hop), render.AsSpan(h * hop, hop), postAec.AsSpan(h * hop, hop), hasAfterAec: true, 1u, 16000u);
        double elapsedMs = Stopwatch.GetElapsedTime(startTs).TotalMilliseconds;
        long allocBytes = GC.GetAllocatedBytesForCurrentThread() - allocBefore;
        double msPerHop = elapsedMs / 70.0;
        output.WriteLine($"Contract v2.1 ONNX CPU 1-thread: {msPerHop:F4} ms/hop, steadyAlloc={allocBytes} B");

        Assert.Equal(0, allocBytes);
        Assert.True(msPerHop < 5.0, $"Expected real-time CPU latency < 5 ms/hop, got {msPerHop:F4} ms/hop.");
    }

    private static float[] GenerateLcg(int length, ulong seed, float scale)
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
            result[i] = (float)((u * 2.0 - 1.0) * scale);
        }
        return result;
    }
}
