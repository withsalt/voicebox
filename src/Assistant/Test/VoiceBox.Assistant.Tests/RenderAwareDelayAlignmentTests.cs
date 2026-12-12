using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Controllers;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Estimation;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Models;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Timeline;
using VoiceBox.Core.Services.AcousticProcessing;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.DTD.RenderAware;
using VoiceBox.DTD.RenderAware.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class RenderAwareDelayAlignmentTests
{
    [Fact]
    public void Radix2Fft_ForwardAndInverse_PreserveSignalEnergyAndZeroAllocate()
    {
        const int n = 1024;
        var fft = new Radix2Fft(n);
        var original = new double[n];
        var real = new double[n];
        var imag = new double[n];
        var rng = new Random(17);
        double timeEnergy = 0;
        for (int i = 0; i < n; i++)
        {
            double sample = rng.NextDouble() * 2.0 - 1.0;
            original[i] = sample;
            real[i] = sample;
            timeEnergy += sample * sample;
        }

        fft.Forward(real, imag);
        double freqEnergy = 0;
        for (int i = 0; i < n; i++)
            freqEnergy += (real[i] * real[i] + imag[i] * imag[i]) / n;
        Assert.InRange(Math.Abs(freqEnergy - timeEnergy), 0, 1e-9);

        fft.Inverse(real, imag);
        for (int i = 0; i < n; i++)
        {
            Assert.InRange(Math.Abs(real[i] - original[i]), 0, 1e-10);
            Assert.InRange(Math.Abs(imag[i]), 0, 1e-10);
        }

        long before = GC.GetAllocatedBytesForCurrentThread();
        fft.Forward(real, imag);
        fft.Inverse(real, imag);
        long allocated = GC.GetAllocatedBytesForCurrentThread() - before;
        Assert.Equal(0, allocated);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(4)]
    [InlineData(17)]
    [InlineData(45)]
    [InlineData(180)]
    [InlineData(450)]
    [InlineData(560)]
    [InlineData(750)]
    public void CompositeRenderDelayEstimator_GccPhat_RecoversFullDelayRange(int trueDelayMs)
    {
        using var estimator = new CompositeRenderDelayEstimator(new NullPrimaryDelayEstimator(), maxDelayMs: 800);
        float[] render = GenerateSpeechLikeSignal(16000 * 3, seed: 101 + trueDelayMs);
        int delaySamples = trueDelayMs * 16;
        float[] mic = ApplyEcho(render, delaySamples, gain: 0.55f);

        RenderDelayEstimate locked = RunEstimator(estimator, render, mic);

        Assert.True(locked.HasEstimate, $"Expected GCC-PHAT lock at trueDelayMs={trueDelayMs}.");
        Assert.True(locked.IsCorrelationFallback);
        double estimatedMs = locked.DelaySamples / 16.0;
        Assert.InRange(Math.Abs(estimatedMs - trueDelayMs), 0, 1.5);
    }

    [Fact]
    public void CompositeRenderDelayEstimator_GccPhat_HandlesInvertedPolarityReverbAndNonlinearity()
    {
        const int trueDelayMs = 112;
        int delaySamples = trueDelayMs * 16;
        float[] render = GenerateSpeechLikeSignal(16000 * 2, seed: 202);

        // Inverted polarity + nonlinear saturation + multi-path room reflections.
        var speaker = new float[render.Length];
        for (int i = 0; i < render.Length; i++)
            speaker[i] = -MathF.Tanh(render[i] * 2.5f) / MathF.Tanh(2.5f);

        var mic = new float[render.Length];
        (int OffsetSamples, float Gain)[] taps =
        [
            (delaySamples, 0.55f),
            (delaySamples + 64, 0.32f),
            (delaySamples + 192, -0.22f),
            (delaySamples + 448, 0.14f),
            (delaySamples + 960, -0.09f),
        ];
        foreach ((int offset, float gain) in taps)
        {
            for (int i = offset; i < mic.Length; i++)
                mic[i] += speaker[i - offset] * gain;
        }

        using var estimator = new CompositeRenderDelayEstimator(new NullPrimaryDelayEstimator(), maxDelayMs: 600);
        RenderDelayEstimate locked = RunEstimator(estimator, render, mic);

        Assert.True(locked.HasEstimate);
        double estimatedMs = locked.DelaySamples / 16.0;
        Assert.InRange(Math.Abs(estimatedMs - trueDelayMs), 0, 2.0);
    }

    [Fact]
    public void CompositeRenderDelayEstimator_GccPhat_SelectsDirectPathOverStrongerEarlyReflection()
    {
        const int directPathMs = 32;
        const int reflectionMs = 46;
        float[] render = GenerateSpeechLikeSignal(16000 * 3, seed: 251);
        var mic = new float[render.Length];
        int directSamples = directPathMs * 16;
        int reflectionSamples = reflectionMs * 16;
        for (int i = reflectionSamples; i < mic.Length; i++)
            mic[i] = render[i - directSamples] * 0.45f + render[i - reflectionSamples] * 0.65f;

        using var estimator = new CompositeRenderDelayEstimator(new NullPrimaryDelayEstimator(), maxDelayMs: 800);
        RenderDelayEstimate locked = RunEstimator(estimator, render, mic);

        Assert.True(locked.HasEstimate);
        double estimatedMs = locked.DelaySamples / 16.0;
        Assert.InRange(Math.Abs(estimatedMs - directPathMs), 0, 2.0);
    }

    [Fact]
    public void AdaptiveRenderDelayTracker_RefinedEstimateSnapsOverEarlierCorrelationFallback()
    {
        var tracker = new AdaptiveRenderDelayTracker(new VoiceAssistantRenderAlignmentOptions());
        var fallback = new RenderDelayEstimate(HasEstimate: true, DelaySamples: 46.0 * 16.0, Confidence: 0.85, IsRefined: false, IsCorrelationFallback: true);
        RenderAlignmentUpdate initial = tracker.Observe(samplePosition: 3200, in fallback);
        Assert.True(initial.IsAligned);
        Assert.InRange(initial.DelaySamples / 16.0, 45.5, 46.5);

        var refined = new RenderDelayEstimate(HasEstimate: true, DelaySamples: 32.0 * 16.0, Confidence: 0.95, IsRefined: true, IsCorrelationFallback: false);
        RenderAlignmentUpdate snapped = tracker.Observe(samplePosition: 6400, in refined);
        Assert.True(snapped.PathChanged);
        Assert.InRange(snapped.DelaySamples / 16.0, 31.9, 32.1);
    }

    [Fact]
    public void CompositeRenderDelayEstimator_GccPhat_DoesNotFalseLockOnUncorrelatedSignals()
    {
        using var estimator = new CompositeRenderDelayEstimator(new NullPrimaryDelayEstimator(), maxDelayMs: 800);
        float[] render = GenerateSpeechLikeSignal(16000 * 4, seed: 303);
        float[] uncorrelatedMic = GenerateSpeechLikeSignal(16000 * 4, seed: 909);

        RenderDelayEstimate locked = RunEstimator(estimator, render, uncorrelatedMic);

        Assert.False(locked.HasEstimate);
    }

    [Fact]
    public void RenderAlignmentStage_DeduplicatesCachedExternalHintTimestamp()
    {
        var alignmentOptions = new VoiceAssistantRenderAlignmentOptions();
        var stage = new RenderAlignmentStage(TimeProvider.System, alignmentOptions.DelayHintMaxAgeMs, 480000);
        var tracker = new AdaptiveRenderDelayTracker(alignmentOptions);
        long cachedTimestamp = TimeSpan.TicksPerMillisecond * 100;

        // Repeating the same cached coarse hint across 5 hops must NOT satisfy the 3-observation consensus.
        RenderAlignmentUpdate update = default;
        for (int hop = 0; hop < 5; hop++)
        {
            long samplePos = hop * 320L;
            stage.DelayHint = new RenderDelayHint(12, cachedTimestamp, IsStable: false);
            RenderDelayEstimate selected = stage.SelectDelayEstimate(default, samplePos);
            update = selected.HasEstimate ? tracker.Observe(samplePos, in selected) : tracker.Advance(samplePos);
        }
        Assert.False(update.IsAligned);

        // Two additional fresh timestamps complete the 3-observation consensus.
        for (int refresh = 1; refresh <= 2; refresh++)
        {
            long samplePos = (5 + refresh) * 320L;
            stage.DelayHint = new RenderDelayHint(12, cachedTimestamp + refresh * TimeSpan.TicksPerMillisecond * 100, IsStable: false);
            RenderDelayEstimate selected = stage.SelectDelayEstimate(default, samplePos);
            Assert.True(selected.HasEstimate);
            update = tracker.Observe(samplePos, in selected);
        }
        Assert.True(update.IsAligned);
    }

    [Fact]
    public void RenderAwarePlaybackBargeInDetector_ZeroEchoHeadphoneFallback_DetectsSpeechWithoutEchoLearning()
    {
        const int hop = 320;
        var dtdOptions = new VoiceAssistantRenderAwareDtdOptions();
        var alignmentOptions = new VoiceAssistantRenderAlignmentOptions
        {
            MaxTrackedDelayMs = 100,
        };
        using var dtd = new AlwaysNearEndStubDtd();
        using var detector = new RenderAwarePlaybackBargeInDetector(dtdOptions, alignmentOptions, dtd);

        float[] render = GenerateSpeechLikeSignal(16000 * 2, seed: 404);
        float[] nearSpeech = GenerateSpeechLikeSignal(16000 * 2, seed: 808);
        int hops = 40;
        int observations = 0;
        for (int f = 0; f < hops; f++)
        {
            int offset = f * hop;
            float[] r = render.AsSpan(offset, hop).ToArray();
            float[] m = nearSpeech.AsSpan(offset, hop).ToArray();
            long ticks = (f + 1) * TimeSpan.TicksPerMillisecond * 20;
            var frame = new DuplexAudioFrame(
                SequenceNumber: f + 1,
                TimestampTicks: ticks,
                SampleRate: 16000,
                Channels: 1,
                FrameCount: hop,
                CaptureProcessed: true,
                RenderReference: r,
                CaptureRaw: m,
                CaptureBeforeAec: m,
                CaptureAfterAec: m,
                StreamEpoch: 1,
                StartSample: offset);
            DtdProcessBatch batch = detector.Push(in frame, primaryAecDelay: null, decisionEnabled: true, echoLearningEnabled: true);
            observations += batch.ObservationCount;
        }

        RenderAwareBargeInSnapshot snapshot = detector.GetSnapshot();
        Assert.True(observations >= 10, $"Expected zero-echo headphone fallback to produce DTD observations, got {observations}.");
        Assert.Equal(0, snapshot.TrustedEchoObservationCount);
        Assert.True(detector.GetRecentDecision(TimeSpan.FromMilliseconds(360), minDurationMs: 180, minRms: 0f).Action == Modules.BargeIn.Models.BargeInAction.Interrupt);
    }

    [Fact]
    public void RenderAlignmentStage_RecentRefinedEstimate_BlocksCorrelationFallbackOverride()
    {
        var stage = new RenderAlignmentStage(TimeProvider.System, delayHintMaxAgeMs: 500, refinedEstimateHoldoverSamples: 480000);
        stage.LastRefinedEstimateSample = 3200;

        var fallback = new RenderDelayEstimate(HasEstimate: true, DelaySamples: 4800, Confidence: 0.80, IsRefined: false, IsCorrelationFallback: true);
        RenderDelayEstimate selected = stage.SelectDelayEstimate(in fallback, samplePosition: 3520);

        Assert.False(selected.HasEstimate);
    }

    [Fact]
    public void RenderAwarePlaybackBargeInDetector_UnalignedAecCancellingEcho_DoesNotFallBackToZeroDelay()
    {
        const int hop = 320;
        var dtdOptions = new VoiceAssistantRenderAwareDtdOptions();
        var alignmentOptions = new VoiceAssistantRenderAlignmentOptions
        {
            MaxTrackedDelayMs = 100,
        };
        using var dtd = new AlwaysNearEndStubDtd();
        using var detector = new RenderAwarePlaybackBargeInDetector(dtdOptions, alignmentOptions, dtd);

        float[] render = GenerateSpeechLikeSignal(16000 * 2, seed: 505);
        float[] echoCapture = GenerateSpeechLikeSignal(16000 * 2, seed: 606);
        int observations = 0;
        for (int f = 0; f < 30; f++)
        {
            int offset = f * hop;
            float[] r = render.AsSpan(offset, hop).ToArray();
            float[] m = echoCapture.AsSpan(offset, hop).ToArray();
            float[] postAec = new float[hop];
            for (int i = 0; i < hop; i++)
                postAec[i] = m[i] * 0.10f; // 20 dB AEC cancellation => echo physically exists.
            long ticks = (f + 1) * TimeSpan.TicksPerMillisecond * 20;
            var frame = new DuplexAudioFrame(
                SequenceNumber: f + 1,
                TimestampTicks: ticks,
                SampleRate: 16000,
                Channels: 1,
                FrameCount: hop,
                CaptureProcessed: true,
                RenderReference: r,
                CaptureRaw: m,
                CaptureBeforeAec: m,
                CaptureAfterAec: postAec,
                StreamEpoch: 1,
                StartSample: offset);
            DtdProcessBatch batch = detector.Push(in frame, primaryAecDelay: null, decisionEnabled: true, echoLearningEnabled: true);
            observations += batch.ObservationCount;
        }

        Assert.Equal(0, observations);
    }

    private static RenderDelayEstimate RunEstimator(CompositeRenderDelayEstimator estimator, float[] render, float[] mic)
    {
        const int hop = 320;
        for (int offset = 0; offset + hop <= render.Length; offset += hop)
        {
            RenderDelayEstimate estimate = estimator.Process(render.AsSpan(offset, hop), mic.AsSpan(offset, hop));
            if (estimate.HasEstimate)
                return estimate;
        }
        return default;
    }

    private static float[] ApplyEcho(float[] render, int delaySamples, float gain)
    {
        var mic = new float[render.Length];
        for (int i = delaySamples; i < render.Length; i++)
            mic[i] = render[i - delaySamples] * gain;
        return mic;
    }

    private static float[] GenerateSpeechLikeSignal(int length, int seed)
    {
        // Band-limited amplitude-modulated colored noise approximating speech spectral/temporal dynamics.
        var rng = new Random(seed);
        var raw = new double[length];
        double lp = 0;
        double hp = 0;
        double prev = 0;
        for (int i = 0; i < length; i++)
        {
            double white = rng.NextDouble() * 2.0 - 1.0;
            lp = 0.65 * lp + 0.35 * white;
            hp = 0.96 * (hp + lp - prev);
            prev = lp;
            raw[i] = hp;
        }

        var output = new float[length];
        for (int i = 0; i < length; i++)
        {
            double t = i / 16000.0;
            double env = 0.35 + 0.65 * Math.Max(0.0, Math.Sin(2.0 * Math.PI * 3.1 * t) * 0.7 + 0.3 * Math.Cos(2.0 * Math.PI * 6.7 * t));
            output[i] = (float)(raw[i] * env * 0.25);
        }
        return output;
    }

    private sealed class NullPrimaryDelayEstimator : IAcousticPathDelayEstimator
    {
        public bool TryEstimate(ReadOnlySpan<float> render, ReadOnlySpan<float> capture, out AcousticPathDelayEstimate estimate)
        {
            estimate = default;
            return false;
        }

        public void Reset() { }
        public void Dispose() { }
    }

    private sealed class AlwaysNearEndStubDtd : IRenderAwareDtdService
    {
        private long _frameIndex;
        public int HopLength => 320;
        public int WindowLength => 640;
        public uint SampleRate => 16000;
        public uint ChannelCount => 1;

        public RenderAwareDtdObservation? Process(ReadOnlySpan<float> microphone, ReadOnlySpan<float> render, uint channels, uint sampleRate)
        {
            _frameIndex++;
            if (_frameIndex == 1)
                return null;
            return new RenderAwareDtdObservation(0.95f, 0.95f, true, _frameIndex - 1, TimeSpan.FromMilliseconds((_frameIndex - 1) * 20), TimeSpan.FromMilliseconds(20));
        }

        public void Reset() => _frameIndex = 0;
        public void Dispose() { }
    }
}
