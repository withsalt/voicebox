using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Estimation;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Models;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Timeline;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class RenderAwareCoherenceAndEchoProfileTests
{
    [Fact]
    public void CausalEchoCoherenceAnalyzer_HighPassRms_RejectsDcOffsetAndAttenuates50HzHum()
    {
        const int hop = 320;
        var dcOnly = new float[hop];
        Array.Fill(dcOnly, 0.25f);
        Assert.InRange(CausalEchoCoherenceAnalyzer.ComputeHighPassRms(dcOnly), 0, 1e-6);

        // Compare 50 Hz hum vs 500 Hz speech tone through the 90 Hz HPF helper.
        double humRms = CausalEchoCoherenceAnalyzer.ComputeHighPassRms(GenerateSineHop(50.0, amplitude: 0.20, startSample: 0, length: hop));
        double speechToneRms = CausalEchoCoherenceAnalyzer.ComputeHighPassRms(GenerateSineHop(500.0, amplitude: 0.20, startSample: 0, length: hop));

        double expectedInputRms = 0.20 / Math.Sqrt(2.0);
        Assert.True(humRms < expectedInputRms * 0.65, $"Expected 50 Hz hum to be attenuated, got {humRms:F4} vs {expectedInputRms:F4}.");
        Assert.True(speechToneRms > expectedInputRms * 0.90, $"Expected 500 Hz tone to pass cleanly, got {speechToneRms:F4} vs {expectedInputRms:F4}.");
    }

    [Theory]
    [InlineData(-2)]
    [InlineData(0)]
    [InlineData(4)]
    [InlineData(8)]
    public void CausalEchoCoherenceAnalyzer_MultiLagCorrelation_RecoversShiftedEchoAndZeroAllocates(int offsetMs)
    {
        const int hop = 320;
        const int estimatedDelayMs = 20;
        int totalSamples = 16000;
        float[] render = GenerateSpeechLike(totalSamples, seed: 11, baseF0: 135.0);
        int trueDelaySamples = (estimatedDelayMs + offsetMs) * 16;
        var mic = new float[totalSamples];
        for (int i = trueDelaySamples; i < totalSamples; i++)
            mic[i] = render[i - trueDelaySamples] * 0.50f;

        var renderBuffer = new BoundedFractionalRenderBuffer(totalSamples + 640);
        var analyzer = new CausalEchoCoherenceAnalyzer();
        double lastCorr = 0;
        for (int off = 0; off + hop <= 4800; off += hop)
        {
            renderBuffer.Append(render.AsSpan(off, hop), off);
            analyzer.AppendMicrophoneHop(mic.AsSpan(off, hop), out _);
            if (off >= estimatedDelayMs * 16 + 960)
                lastCorr = analyzer.ComputeMicrophoneRenderCorrelation(renderBuffer, hopAlignedRenderStartSample: off - estimatedDelayMs * 16);
        }

        Assert.True(Math.Abs(lastCorr) >= 0.90, $"Expected high multi-lag correlation at offsetMs={offsetMs}, got {lastCorr:F3}.");

        long before = GC.GetAllocatedBytesForCurrentThread();
        _ = analyzer.ComputeMicrophoneRenderCorrelation(renderBuffer, hopAlignedRenderStartSample: 4800 - hop - estimatedDelayMs * 16);
        long allocated = GC.GetAllocatedBytesForCurrentThread() - before;
        Assert.Equal(0, allocated);
    }

    [Fact]
    public void CausalEchoCoherenceAnalyzer_MultiLagCorrelation_RemainsLowOnUncorrelatedSpeech()
    {
        const int hop = 320;
        int totalSamples = 16000 * 2;
        float[] render = GenerateSpeechLike(totalSamples, seed: 21, baseF0: 130.0);
        float[] nearSpeech = GenerateSpeechLike(totalSamples, seed: 89, baseF0: 170.0);

        var renderBuffer = new BoundedFractionalRenderBuffer(totalSamples + 640);
        var analyzer = new CausalEchoCoherenceAnalyzer();
        double maxAbsCorr = 0;
        for (int off = 0; off + hop <= totalSamples; off += hop)
        {
            renderBuffer.Append(render.AsSpan(off, hop), off);
            analyzer.AppendMicrophoneHop(nearSpeech.AsSpan(off, hop), out _);
            if (off >= 3200)
            {
                double corr = Math.Abs(analyzer.ComputeMicrophoneRenderCorrelation(renderBuffer, hopAlignedRenderStartSample: off));
                maxAbsCorr = Math.Max(maxAbsCorr, corr);
            }
        }

        Assert.True(maxAbsCorr < 0.25, $"Expected uncorrelated speech multi-lag correlation < 0.25, got max={maxAbsCorr:F3}.");
    }

    [Fact]
    public void RuntimeEchoProfile_ScaleInvariantGain_GeneralizesToUnseenLoudRenderLevel()
    {
        var profile = new RuntimeEchoProfile();
        // Observe 20 frames (400 ms) of echo at quiet render level (0.02) with 0.50 capture coupling and 0.10 post-AEC coupling.
        for (int f = 0; f < 20; f++)
        {
            profile.Advance(20.0, renderRms: 0.02);
            var evidence = new RenderAwareDtdFrameEvidence(
                DecisionEnabled: true,
                EchoLearningEnabled: true,
                IsNearEndSpeech: false,
                Probability: 0.10f,
                SmoothedProbability: 0.10f,
                CaptureRms: 0.01,
                RenderRms: 0.02,
                RenderCorrelation: 0.80,
                AlignmentConfidence: 0.95,
                HasPostAecEvidence: true,
                PostAecRms: 0.002,
                PostAecResidualRatio: 0.20,
                PostAecRenderCorrelation: 0.40);
            profile.ObserveEcho(in evidence, trustedEcho: true, frameDurationMs: 20.0);
        }

        // Query at an unseen 10x louder render level (0.20): transfer gain must scale linearly and remain reliable.
        profile.Advance(20.0, renderRms: 0.20);
        RuntimeEchoProfileSnapshot loud = profile.Snapshot(renderRms: 0.20);

        Assert.True(loud.IsReliable, $"Expected scale-invariant reliability >= 0.75 at unseen loud level, got {loud.Reliability:F3}.");
        Assert.InRange(loud.PredictedCaptureRms, 0.085, 0.115);
        Assert.InRange(loud.PredictedPostAecRms, 0.017, 0.023);
    }

    [Fact]
    public void RuntimeEchoProfile_ReverberantEnvelope_TracksRoomTailDuringFarEndPause()
    {
        var profile = new RuntimeEchoProfile();
        for (int f = 0; f < 20; f++)
        {
            profile.Advance(20.0, renderRms: 0.20);
            var evidence = new RenderAwareDtdFrameEvidence(
                DecisionEnabled: true,
                EchoLearningEnabled: true,
                IsNearEndSpeech: false,
                Probability: 0.08f,
                SmoothedProbability: 0.08f,
                CaptureRms: 0.10,
                RenderRms: 0.20,
                RenderCorrelation: 0.85,
                AlignmentConfidence: 0.95,
                HasPostAecEvidence: true,
                PostAecRms: 0.02,
                PostAecResidualRatio: 0.20,
                PostAecRenderCorrelation: 0.35);
            profile.ObserveEcho(in evidence, trustedEcho: true, frameDurationMs: 20.0);
        }

        // 40 ms into a sudden far-end pause: reverberant tail keeps predicted echo envelope well above silence.
        profile.Advance(20.0, renderRms: 0.001);
        profile.Advance(20.0, renderRms: 0.001);
        RuntimeEchoProfileSnapshot duringTail = profile.Snapshot(renderRms: 0.001);
        Assert.True(duringTail.PredictedCaptureRms > 0.04, $"Expected reverberant tail capture prediction > 0.04, got {duringTail.PredictedCaptureRms:F4}.");

        // After 1000 ms of silence, the reverberant tail decays cleanly so quiet near-end speech is not suppressed.
        for (int f = 0; f < 50; f++)
            profile.Advance(20.0, renderRms: 0.001);
        RuntimeEchoProfileSnapshot afterSilence = profile.Snapshot(renderRms: 0.001);
        Assert.True(afterSilence.PredictedCaptureRms < 0.01, $"Expected tail to decay after 1 s silence, got {afterSilence.PredictedCaptureRms:F4}.");
    }

    [Fact]
    public void RuntimeEchoProfile_RobustQuantile_IgnoresSingleOutlierSpike()
    {
        var profile = new RuntimeEchoProfile();
        for (int f = 0; f < 120; f++)
        {
            double capture = f == 0 ? 0.80 : 0.08;
            double postAec = f == 0 ? 0.40 : 0.016;
            double ratio = postAec / capture;
            profile.Advance(20.0, renderRms: 0.20);
            var evidence = new RenderAwareDtdFrameEvidence(
                DecisionEnabled: true,
                EchoLearningEnabled: true,
                IsNearEndSpeech: false,
                Probability: 0.10f,
                SmoothedProbability: 0.10f,
                CaptureRms: capture,
                RenderRms: 0.20,
                RenderCorrelation: 0.80,
                AlignmentConfidence: 0.95,
                HasPostAecEvidence: true,
                PostAecRms: postAec,
                PostAecResidualRatio: ratio,
                PostAecRenderCorrelation: 0.30);
            profile.ObserveEcho(in evidence, trustedEcho: true, frameDurationMs: 20.0);
        }

        RuntimeEchoProfileSnapshot snapshot = profile.Snapshot(renderRms: 0.20);
        Assert.True(snapshot.PredictedCaptureRms < 0.12, $"Expected 95th percentile to reject single 10x startup spike, got {snapshot.PredictedCaptureRms:F3}.");
        Assert.True(snapshot.PredictedPostAecRms < 0.025, $"Expected 95th percentile post-AEC to reject startup spike, got {snapshot.PredictedPostAecRms:F3}.");
    }

    private static float[] GenerateSineHop(double freqHz, double amplitude, int startSample, int length)
    {
        var output = new float[length];
        for (int i = 0; i < length; i++)
            output[i] = (float)(amplitude * Math.Sin(2.0 * Math.PI * freqHz * (startSample + i) / 16000.0));
        return output;
    }

    private static float[] GenerateSpeechLike(int length, int seed, double baseF0)
    {
        var rng = new Random(seed);
        var output = new float[length];
        double phase = 0;
        double lp = 0;
        for (int i = 0; i < length; i++)
        {
            double t = i / 16000.0;
            double f0 = baseF0 + 35.0 * Math.Sin(2.0 * Math.PI * 1.7 * t + seed);
            phase += 2.0 * Math.PI * f0 / 16000.0;
            double harm = 0;
            for (int k = 1; k <= 10; k++)
                harm += Math.Sin(k * phase + k * 0.3 * seed) / Math.Pow(k, 0.8);
            double white = rng.NextDouble() * 2.0 - 1.0;
            lp = 0.65 * lp + 0.35 * white;
            double env = Math.Max(0.15, 0.5 + 0.5 * Math.Sin(2.0 * Math.PI * 3.1 * t + seed));
            output[i] = (float)((0.15 * harm + 0.25 * lp) * env * 0.30);
        }
        return output;
    }
}
