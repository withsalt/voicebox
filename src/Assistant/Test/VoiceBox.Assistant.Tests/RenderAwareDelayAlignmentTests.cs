using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Controllers;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Estimation;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Models;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.State;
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
        using var dtd = new StubDtd();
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
        using var dtd = new StubDtd();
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

    [Theory]
    [InlineData(1, true)]
    [InlineData(6, true)]
    [InlineData(7, false)]
    public void OnlyShortContiguousGapsReuseTheLastAlignedDelay(int gapHops, bool reuse)
    {
        using var dtd = new StubDtd();
        using var detector = new RenderAwarePlaybackBargeInDetector(new(), new(), dtd);
        EstablishDelay(detector);
        for (int i = 0; i < gapHops; i++)
        {
            DtdProcessBatch gap = detector.Push(CreateHop(i + 10, RenderTimelineStatus.Gap), null, decisionEnabled: true);
            Assert.True(gap.StateReset);
            Assert.False(gap.HasObservation);
        }

        Assert.Equal(0, detector.GetRecentDecision(TimeSpan.FromMilliseconds(360), 180, 0).FrameCount);
        int first = 10 + gapHops;
        for (int i = first; i < first + 5; i++)
            detector.Push(CreateHop(i), null, decisionEnabled: true);

        RenderAwareBargeInSnapshot snapshot = detector.GetSnapshot();
        Assert.False(snapshot.AlignmentReady);
        Assert.Equal(reuse, snapshot.HasObservation);
        if (reuse)
        {
            // All 5 pushed hops complete immediately at 16 kHz mono; the last completed hop is first + 4 and the 40 ms delay selects first + 2.
            Assert.Equal(CreateHop(first + 2).RenderReference.Span[0], dtd.LastRenderSample);
            Assert.Equal(2, detector.GetRecentDecision(TimeSpan.FromMilliseconds(360), 180, 0).FrameCount);
        }
    }

    [Theory]
    [InlineData(2, 1, 16000, 1, 0)]
    [InlineData(1, 2, 16000, 1, 0)]
    [InlineData(1, 1, 48000, 1, 0)]
    [InlineData(1, 1, 16000, 2, 0)]
    [InlineData(1, 1, 16000, 1, 320)]
    public void GapDelayDoesNotCrossStreamOrFormatChanges(long captureEpoch, long renderEpoch, uint sampleRate, uint channels, long captureOffset)
    {
        using var detector = new RenderAwarePlaybackBargeInDetector(new(), new(), new StubDtd());
        EstablishDelay(detector);
        detector.Push(CreateHop(10, RenderTimelineStatus.Gap), null, decisionEnabled: true);

        long start = 11 * 320L;
        for (int i = 11; i < 25; i++)
        {
            var frame = CreateHop(i, sampleRate: sampleRate, channels: channels) with
            {
                StreamEpoch = captureEpoch,
                StartSample = start + captureOffset,
                RenderTimeline = new RenderSignalTimeline(renderEpoch, start, start + sampleRate / 50 * channels, RenderTimelineStatus.Valid),
            };
            detector.Push(in frame, null, decisionEnabled: true);
            start = frame.RenderTimeline.EndSampleExclusive;
        }

        Assert.Equal(0, detector.GetSnapshot().ObservationCount);
    }

    [Fact]
    public void EchoLearningWaitsForFreshAlignmentAfterAGap()
    {
        using var detector = new RenderAwarePlaybackBargeInDetector(new(), new(), new StubDtd(nearEnd: false));
        EstablishDelay(detector);
        detector.Push(CreateHop(10, RenderTimelineStatus.Gap), null, decisionEnabled: true);

        float[] echo = GenerateSpeechLikeSignal(320, seed: 71);
        float[] residual = Array.ConvertAll(echo, sample => sample * 0.1f);
        for (int i = 11; i < 35; i++)
        {
            var frame = CreateHop(i) with
            {
                RenderReference = echo,
                CaptureRaw = echo,
                CaptureBeforeAec = echo,
                CaptureAfterAec = residual,
            };
            RenderDelayHint? hint = i < 23 ? null : new RenderDelayHint(40, frame.TimestampTicks, IsStable: true);
            detector.Push(in frame, hint, decisionEnabled: true);
            if (i == 22)
            {
                RenderAwareBargeInSnapshot held = detector.GetSnapshot();
                Assert.True(held.ObservationCount > 0);
                Assert.Equal(0, held.TrustedEchoObservationCount);
            }
        }

        Assert.True(detector.GetSnapshot().TrustedEchoObservationCount > 0);
    }

    [Fact]
    public void TemporaryDelayExpiresAfterOneSecondAndClearsPendingSpeech()
    {
        using var detector = new RenderAwarePlaybackBargeInDetector(new(), new(), new StubDtd());
        EstablishDelay(detector);
        detector.Push(CreateHop(10, RenderTimelineStatus.Gap), null, decisionEnabled: true);
        // At 16 kHz mono, 50 hops (i = 11..60) cover the exact 1000 ms (16000-sample) holdover window with zero holdback.
        for (int i = 11; i < 61; i++)
            detector.Push(CreateHop(i), null, decisionEnabled: true);

        Assert.True(detector.GetSnapshot().HasObservation);
        Assert.True(detector.GetRecentDecision(TimeSpan.FromMilliseconds(360), 180, 0).LatestFrameAccepted);
        DtdProcessBatch expired = detector.Push(CreateHop(61), null, decisionEnabled: true);
        Assert.True(expired.StateReset);
        Assert.False(expired.HasObservation);
        Assert.Equal(0, detector.GetRecentDecision(TimeSpan.FromMilliseconds(360), 180, 0).FrameCount);
    }

    [Fact]
    public void FreshAlignmentReplacesTheTemporaryDelayAndDiscardsUnverifiedDecisions()
    {
        using var dtd = new StubDtd();
        using var detector = new RenderAwarePlaybackBargeInDetector(new(), new(), dtd);
        EstablishDelay(detector);
        detector.Push(CreateHop(10, RenderTimelineStatus.Gap), null, decisionEnabled: true);
        for (int i = 11; i < 20; i++)
            detector.Push(CreateHop(i), null, decisionEnabled: true);

        Assert.True(detector.GetSnapshot().HasObservation);
        var frame = CreateHop(20);
        var hint = new RenderDelayHint(0, frame.TimestampTicks, IsStable: true);
        Assert.True(detector.Push(in frame, hint, decisionEnabled: true).StateReset);
        Assert.True(detector.GetSnapshot().AlignmentReady);
        Assert.Equal(0, detector.GetRecentDecision(TimeSpan.FromMilliseconds(360), 180, 0).FrameCount);
        detector.Push(CreateHop(21), null, decisionEnabled: true);
        detector.Push(CreateHop(22), null, decisionEnabled: true);
        Assert.Equal(CreateHop(22).RenderReference.Span[0], dtd.LastRenderSample);
    }

    [Theory]
    [InlineData(RenderTimelineStatus.Gap)]
    [InlineData(RenderTimelineStatus.Missing)]
    public void FurtherRenderLossCannotRenewAnUnverifiedDelay(RenderTimelineStatus status)
    {
        using var detector = new RenderAwarePlaybackBargeInDetector(new(), new(), new StubDtd());
        EstablishDelay(detector);
        detector.Push(CreateHop(10, RenderTimelineStatus.Gap), null, decisionEnabled: true);
        for (int i = 11; i < 18; i++)
            detector.Push(CreateHop(i), null, decisionEnabled: true);
        Assert.True(detector.GetSnapshot().HasObservation);

        detector.Push(CreateHop(18, status), null, decisionEnabled: true);
        for (int i = 19; i < 30; i++)
            detector.Push(CreateHop(i), null, decisionEnabled: true);
        Assert.Equal(0, detector.GetSnapshot().ObservationCount);
    }

    [Fact]
    public void TimelineMonoResampler_RoundingDownSampleRate_DoesNotReadBeforeInitialTimelineStart()
    {
        // At 44056 Hz, step = 44056 / 16000.0 rounds down in IEEE-754 double so 46000 * step = 126660.99999999999 < 126661.
        // Without adjusting initial _nextTargetSample, ReadMono threw InvalidOperationException on the first chunk.
        const uint sampleRate = 44056;
        const long startFrame = 126661;
        var resampler = new TimelineMonoResampler();
        var buffer = new BoundedFractionalRenderBuffer(2048);
        var samples = new float[1000];
        for (int i = 0; i < samples.Length; i++)
            samples[i] = 0.25f;

        var range = new CaptureRange(StreamEpoch: 1, 1, 1, startFrame, startFrame + samples.Length, TimestampTicks: 1);
        CaptureSignalTimeline timeline = CaptureSignalTimeline.FromWholeBuffer(in range, samples.Length);

        resampler.Append(in timeline, samples, sampleRate, channels: 1, originSample: 0, streamEpoch: 1, buffer);
        Assert.True(buffer.Count > 0);
        Assert.Equal(46001, buffer.StartSample);
    }

    [Fact]
    public void RenderAwareDetectorMetrics_RecordDelaySelection_DistinguishesLocalExternalAndUnselected()
    {
        var metrics = new RenderAwareDetectorMetrics();
        var guard = new AcousticPathChangeGuard(0);

        // Local unrefined estimate at 0 samples suppressed (selected = default) must report LastSelectedDelayWasLocal = false.
        var localZero = new RenderDelayEstimate(HasEstimate: true, DelaySamples: 0.0, Confidence: 0.65, IsRefined: false);
        RenderDelayEstimate unselected = default;
        metrics.RecordDelaySelection(in localZero, in unselected);
        var snapshot1 = metrics.BuildSnapshot(false, 0f, 0f, false, default, 1, 0, 0, RenderTimelineStatus.Valid, false, guard, 0, 16000);
        Assert.True(double.IsNaN(snapshot1.LastSelectedDelayMs));
        Assert.False(snapshot1.LastSelectedDelayWasLocal);

        // External hint matching local delay samples must report LastSelectedDelayWasLocal = false.
        var local160 = new RenderDelayEstimate(HasEstimate: true, DelaySamples: 160.0, Confidence: 0.65, IsRefined: false);
        var external160 = new RenderDelayEstimate(HasEstimate: true, DelaySamples: 160.0, Confidence: 0.85, IsRefined: true, IsExternalHint: true);
        metrics.RecordDelaySelection(in local160, in external160);
        var snapshot2 = metrics.BuildSnapshot(false, 0f, 0f, false, default, 1, 0, 0, RenderTimelineStatus.Valid, false, guard, 0, 16000);
        Assert.Equal(10.0, snapshot2.LastSelectedDelayMs);
        Assert.False(snapshot2.LastSelectedDelayWasLocal);

        // Genuine local refined estimate selected must report LastSelectedDelayWasLocal = true.
        var localRefined = new RenderDelayEstimate(HasEstimate: true, DelaySamples: 320.0, Confidence: 0.95, IsRefined: true);
        metrics.RecordDelaySelection(in localRefined, in localRefined);
        var snapshot3 = metrics.BuildSnapshot(false, 0f, 0f, false, default, 1, 0, 0, RenderTimelineStatus.Valid, false, guard, 0, 16000);
        Assert.Equal(20.0, snapshot3.LastSelectedDelayMs);
        Assert.True(snapshot3.LastSelectedDelayWasLocal);
    }

    private static void EstablishDelay(RenderAwarePlaybackBargeInDetector detector)
    {
        for (int i = 0; i < 10; i++)
        {
            var frame = CreateHop(i);
            detector.Push(in frame, new RenderDelayHint(40, frame.TimestampTicks, IsStable: true), decisionEnabled: true);
        }
        Assert.True(detector.GetSnapshot().AlignmentReady);
        Assert.True(detector.GetSnapshot().HasObservation);
    }

    private static DuplexAudioFrame CreateHop(int index, RenderTimelineStatus status = RenderTimelineStatus.Valid, uint sampleRate = 16000, uint channels = 1)
    {
        uint frames = sampleRate / 50;
        var samples = new float[frames * channels];
        Array.Fill(samples, (index + 1) * 0.01f);
        long start = index * (long)samples.Length;
        return new DuplexAudioFrame(
            SequenceNumber: index + 1,
            TimestampTicks: (index + 1) * TimeSpan.TicksPerMillisecond * 20,
            SampleRate: sampleRate,
            Channels: channels,
            FrameCount: frames,
            CaptureProcessed: true,
            RenderReference: samples,
            CaptureRaw: samples,
            CaptureBeforeAec: samples,
            CaptureAfterAec: samples,
            StreamEpoch: 1,
            StartSample: start,
            RenderTimeline: new RenderSignalTimeline(1, start, start + samples.Length, status));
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

    [Fact]
    public void ResetStreamClearsStaleExternalDelayHint()
    {
        var clock = new ManualTimeProvider();
        using var detector = new RenderAwarePlaybackBargeInDetector(new(), new(), new StubDtd(), delayEstimator: null, logger: null, timeProvider: clock);
        var frame0 = CreateHop(0) with { TimestampTicks = clock.GetTimestamp() };
        var hint = new RenderDelayHint(40, frame0.TimestampTicks, IsStable: true);
        detector.Push(in frame0, hint, decisionEnabled: true);
        Assert.True(detector.GetSnapshot().AlignmentReady);

        detector.ResetStream();
        clock.Advance(TimeSpan.FromMilliseconds(20));
        var frame1 = CreateHop(0) with { TimestampTicks = clock.GetTimestamp() };
        detector.Push(in frame1, primaryAecDelay: null, decisionEnabled: true);
        Assert.False(detector.GetSnapshot().AlignmentReady);
    }

    private sealed class ManualTimeProvider : TimeProvider
    {
        private long _ticks = TimeSpan.TicksPerSecond * 100;
        public override long TimestampFrequency => TimeSpan.TicksPerSecond;
        public override long GetTimestamp() => _ticks;
        public void Advance(TimeSpan delta) => _ticks += delta.Ticks;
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

    private sealed class StubDtd(bool nearEnd = true) : IRenderAwareDtdService
    {
        private long _frameIndex;
        public float LastRenderSample { get; private set; }
        public int HopLength => 320;
        public int WindowLength => 640;
        public uint SampleRate => 16000;
        public uint ChannelCount => 1;

        public RenderAwareDtdObservation? Process(ReadOnlySpan<float> microphone, ReadOnlySpan<float> render, uint channels, uint sampleRate)
        {
            LastRenderSample = render[0];
            _frameIndex++;
            if (_frameIndex == 1)
                return null;
            float probability = nearEnd ? 0.95f : 0.1f;
            return new RenderAwareDtdObservation(
                probability,
                probability,
                nearEnd,
                _frameIndex - 1,
                TimeSpan.FromMilliseconds((_frameIndex - 1) * 20),
                TimeSpan.FromMilliseconds(20));
        }

        public void Reset() => _frameIndex = 0;
        public void Dispose() { }
    }
}
