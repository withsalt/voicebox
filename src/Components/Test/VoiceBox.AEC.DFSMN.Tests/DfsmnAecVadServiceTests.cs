using Microsoft.Extensions.Options;
using VoiceBox.AEC.DFSMN.Internal;
using VoiceBox.AEC.DFSMN.Models;
using VoiceBox.Core.Services.AudioService.Buffering;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.VadService.Models;
using Xunit;

namespace VoiceBox.AEC.DFSMN.Tests;

public sealed class DfsmnAecVadServiceTests
{
    private const uint SampleRate = 16000;
    private const int HopLength = 320;

    [Theory]
    [InlineData(160)]
    [InlineData(256)]
    [InlineData(320)]
    [InlineData(480)]
    public void ProcessAndPredict_VariousCallbackSizesWithMapperAndAudioTrack_GatesFutureObservationsAndAlignsExactly(int callbackSamples)
    {
        var runner = new SequenceDfsmnRunner([0f, 1f, 1f, 1f, 0f, 0f]);
        using var service = CreateService(runner, minSpeechHops: 2, minSilenceHops: 2, padStartHops: 0, preSpeechPaddingMs: 0);
        var mapper = new BufferedCaptureTimelineMapper();
        var track = new AudioTrack(16_000);

        var probabilities = new List<VadProbabilityEventArgs>();
        var started = new List<VadSpeechEventArgs>();
        var speaking = new List<VadSpeechEventArgs>();
        var ended = new List<VadSpeechEventArgs>();
        service.OnProbability += (_, e) => probabilities.Add(e);
        service.OnSpeechStarted += (_, e) => started.Add(e);
        service.OnSpeaking += (_, e) => speaking.Add(e);
        service.OnSpeechEnded += (_, e) => ended.Add(e);

        // Feed enough input for 6 valid output hops (6 * 320 + 640 delay = 2560 samples).
        int totalInputSamples = 2560;
        long pos = 0;
        long seq = 0;
        float[] render = new float[callbackSamples];
        while (pos < totalInputSamples)
        {
            int len = (int)Math.Min(callbackSamples, totalInputSamples - pos);
            float[] capture = Enumerable.Repeat(0.1f, len).ToArray();
            var range = new CaptureRange(1, ++seq, seq, pos, pos + len, seq);
            pos += len;

            service.Process(capture, render.AsSpan(0, len), channels: 1, SampleRate, in range);
            BufferedCaptureOutput mapped = mapper.Map(in range, len, buffered: true, service.DelaySamples);
            if (!mapped.IsValid)
                continue;

            CaptureRange outputRange = mapped.Timeline.SourceRange;
            AudioSegment outputSeg = AudioSegment.From(in outputRange);
            ReadOnlySpan<float> outSpan = capture.AsSpan(mapped.Timeline.BufferOffset, mapped.Timeline.SampleCount);
            track.Write(outSpan, in outputSeg, mapped.HasDiscontinuity);

            int beforeCount = probabilities.Count;
            service.Predict(outSpan, in outputSeg);
            for (int i = beforeCount; i < probabilities.Count; i++)
            {
                Assert.True(
                    probabilities[i].Segment.EndSampleExclusive <= outputSeg.EndSampleExclusive,
                    $"Emitted future coordinate {probabilities[i].Segment} ahead of delivered {outputSeg}.");
            }
        }

        Assert.Equal(6, probabilities.Count);
        for (int i = 0; i < 6; i++)
            Assert.Equal(new AudioSegment(1, i * HopLength, (i + 1) * HopLength), probabilities[i].Segment);

        Assert.Single(started);
        Assert.Equal(new AudioSegment(1, 320, 960), started[0].SpeechSegment);
        Assert.Equal(4, speaking.Count);
        Assert.Equal(new AudioSegment(1, 320, 960), speaking[0].ChunkSegment);
        Assert.Equal(new AudioSegment(1, 960, 1280), speaking[1].ChunkSegment);
        Assert.Equal(new AudioSegment(1, 1280, 1600), speaking[2].ChunkSegment);
        Assert.Equal(new AudioSegment(1, 1600, 1920), speaking[3].ChunkSegment);

        Assert.Single(ended);
        Assert.Equal(new AudioSegment(1, 320, 1920), ended[0].SpeechSegment);
        Assert.Equal(AudioSegment.Empty, ended[0].ChunkSegment);
        Assert.Equal(TimeSpan.FromSeconds((1920 - 320) / (double)SampleRate), ended[0].Duration);

        float[] verifyBuf = new float[1920];
        foreach (VadSpeechEventArgs ev in speaking)
        {
            bool readOk = track.TryReadRange(ev.ChunkSegment, 0, verifyBuf, out int read, out AudioReadStatus status);
            Assert.True(readOk);
            Assert.Equal(AudioReadStatus.Ok, status);
            Assert.Equal(ev.ChunkSegment.Length, read);
        }
    }

    [Fact]
    public void Predict_AfterSuppressionOrClosedGate_DiscardsStaleQueuedObservationsBeforePredictOrigin()
    {
        // Regression test for P0-1: real-time Process() keeps queuing speech hops while Predict() is paused after ResetVad().
        float[] probs = Enumerable.Repeat(1f, 30).ToArray();
        var runner = new SequenceDfsmnRunner(probs);
        using var service = CreateService(runner, minSpeechHops: 1, minSilenceHops: 2);

        var started = new List<AudioSegment>();
        var probSegments = new List<AudioSegment>();
        service.OnSpeechStarted += (_, e) => started.Add(e.SpeechSegment);
        service.OnProbability += (_, e) => probSegments.Add(e.Segment);

        float[] capture = new float[HopLength];
        float[] render = new float[HopLength];

        // Simulate entering suppression: ResetVad() is called, then 15 hops run through AEC while Predict is skipped.
        service.ResetVad();
        for (int step = 0; step < 15; step++)
        {
            long start = step * HopLength;
            service.Process(capture, render, 1, SampleRate, new CaptureRange(1, step + 1, step + 1, start, start + HopLength, step + 1));
        }

        // First post-suppression Predict starts at sample 10 * HopLength (3200): hops [0, 3200) MUST be discarded!
        long resumeStart = 10 * HopLength;
        service.Predict(new float[HopLength], new AudioSegment(1, resumeStart, resumeStart + HopLength));

        Assert.Single(probSegments);
        Assert.Equal(new AudioSegment(1, resumeStart, resumeStart + HopLength), probSegments[0]);
        Assert.Single(started);
        Assert.Equal(new AudioSegment(1, resumeStart, resumeStart + HopLength), started[0]);
    }

    [Fact]
    public void Predict_NonContiguousWithoutReset_ThrowsInvalidOperationException()
    {
        var runner = new SequenceDfsmnRunner([1f, 1f, 1f, 1f]);
        using var service = CreateService(runner, minSpeechHops: 1);
        service.OnProbability += (_, _) => { };

        float[] capture = new float[HopLength];
        float[] render = new float[HopLength];
        for (int step = 0; step < 4; step++)
            service.Process(capture, render, 1, SampleRate, new CaptureRange(1, step + 1, step + 1, step * HopLength, (step + 1) * HopLength, step + 1));

        service.Predict(new float[HopLength], new AudioSegment(1, 0, HopLength));
        Assert.Throws<InvalidOperationException>(() => service.Predict(new float[HopLength], new AudioSegment(1, 2 * HopLength, 3 * HopLength)));
    }

    [Fact]
    public void Process_InvalidOrDefaultCaptureRange_ThrowsFailFastWithoutCorruptingState()
    {
        var runner = new SequenceDfsmnRunner([1f, 1f]);
        using var service = CreateService(runner, minSpeechHops: 1);
        service.OnProbability += (_, _) => { };

        float[] capture = new float[HopLength];
        float[] render = new float[HopLength];
        CaptureRange defaultRange = default;
        var wrongLengthRange = new CaptureRange(1, 1, 1, 0, HopLength + 1, 1);

        Assert.Throws<ArgumentException>(() => service.Process(capture, render, 1, SampleRate, in defaultRange));
        Assert.Throws<ArgumentException>(() => service.Process(capture, render, 1, SampleRate, in wrongLengthRange));

        // Subsequent valid stream must work cleanly with zero cross-mode contamination.
        var probs = new List<AudioSegment>();
        service.OnProbability += (_, e) => probs.Add(e.Segment);
        service.Process(capture, render, 1, SampleRate, new CaptureRange(1, 1, 1, 0, 320, 1));
        service.Process(capture, render, 1, SampleRate, new CaptureRange(1, 2, 2, 320, 640, 2));
        service.Predict(new float[HopLength], new AudioSegment(1, 0, HopLength));
        Assert.Single(probs);
        Assert.Equal(new AudioSegment(1, 0, HopLength), probs[0]);
    }

    [Fact]
    public void Predict_MultiHopBatch_InterleavesProbabilityAndSpeechEventsChronologicallyPerHop()
    {
        var runner = new SequenceDfsmnRunner([1f, 1f, 0f]);
        using var service = CreateService(runner, minSpeechHops: 1, minSilenceHops: 2);

        var timeline = new List<string>();
        service.OnProbability += (_, e) => timeline.Add($"prob:{e.Segment.StartSample}");
        service.OnSpeechStarted += (_, e) => timeline.Add($"start:{e.SpeechSegment.StartSample}");
        service.OnSpeaking += (_, e) => timeline.Add($"speak:{e.ChunkSegment.StartSample}");

        float[] capture = new float[HopLength];
        float[] render = new float[HopLength];
        for (int step = 0; step < 3; step++)
            service.Process(capture, render, 1, SampleRate, new CaptureRange(1, step + 1, step + 1, step * HopLength, (step + 1) * HopLength, step + 1));

        // Deliver 2 hops in one Predict call -> must emit prob:0, start:0, speak:0, THEN prob:320, speak:320!
        service.Predict(new float[640], new AudioSegment(1, 0, 640));

        Assert.Equal(["prob:0", "start:0", "speak:0", "prob:320", "speak:320"], timeline);
    }

    [Fact]
    public void Predict_AdditionalDownstreamDelay_HoldsObservationUntilAudioArrives()
    {
        var runner = new SequenceDfsmnRunner([1f, 1f]);
        using var service = CreateService(runner, minSpeechHops: 1);
        var probs = new List<AudioSegment>();
        service.OnProbability += (_, e) => probs.Add(e.Segment);

        float[] capture = new float[HopLength];
        float[] render = new float[HopLength];
        service.Process(capture, render, 1, SampleRate, new CaptureRange(1, 1, 1, 0, 320, 1));
        service.Process(capture, render, 1, SampleRate, new CaptureRange(1, 2, 2, 320, 640, 2));

        service.Predict(new float[160], new AudioSegment(1, 0, 160));
        Assert.Empty(probs);

        service.Predict(new float[160], new AudioSegment(1, 160, 320));
        Assert.Single(probs);
        Assert.Equal(new AudioSegment(1, 0, 320), probs[0]);
    }

    [Fact]
    public void Process_EmptyFifoGapOrEpochSwitch_ResetsPipelineAndClearsStaleVadObservations()
    {
        var runner = new SequenceDfsmnRunner([1f, 1f, 1f, 1f]);
        using var service = CreateService(runner, minSpeechHops: 1);
        var probs = new List<AudioSegment>();
        service.OnProbability += (_, e) => probs.Add(e.Segment);

        float[] capture = new float[HopLength];
        float[] render = new float[HopLength];

        service.Process(capture, render, 1, SampleRate, new CaptureRange(1, 1, 1, 0, 320, 1));
        service.Process(capture, render, 1, SampleRate, new CaptureRange(1, 2, 2, 320, 640, 2));

        // Gap on same epoch while _captureFifo.Count == 0 must reset both pipeline and VAD queue.
        service.Process(capture, render, 1, SampleRate, new CaptureRange(1, 4, 4, 960, 1280, 4));
        Assert.Equal(1, runner.ResetCount);

        service.Process(capture, render, 1, SampleRate, new CaptureRange(1, 5, 5, 1280, 1600, 5));
        service.Predict(new float[HopLength], new AudioSegment(1, 960, 1280));

        Assert.Single(probs);
        Assert.Equal(new AudioSegment(1, 960, 1280), probs[0]);
    }

    [Fact]
    public void Process_ProbabilityOnlyToSpeechTransition_UsesUnifiedSmootherWithoutDivergence()
    {
        // SmoothWindowHops = 3, Threshold = 0.55f: hops 1..3 = 1.0 (prob-only), hop 4 = 0.0 (speech attached).
        // Unified smoother -> (1 + 1 + 0) / 3 = 0.667 >= 0.55 -> BOTH OnProbability.IsSpeech AND speech state machine agree!
        var runner = new SequenceDfsmnRunner([1f, 1f, 1f, 0f]);
        using var service = CreateService(runner, smoothWindowHops: 3, minSpeechHops: 1, minSilenceHops: 2);

        var probs = new List<VadProbabilityEventArgs>();
        var started = new List<AudioSegment>();
        service.OnProbability += (_, e) => probs.Add(e);

        float[] capture = new float[HopLength];
        float[] render = new float[HopLength];
        for (int step = 0; step < 4; step++)
            service.Process(capture, render, 1, SampleRate, new CaptureRange(1, step + 1, step + 1, step * HopLength, (step + 1) * HopLength, step + 1));

        // Attach speech subscriber AFTER hops 0..2 were enqueued as probability-only.
        service.OnSpeechStarted += (_, e) => started.Add(e.SpeechSegment);
        service.Predict(new float[3 * HopLength], new AudioSegment(1, 0, 3 * HopLength));
        Assert.Equal(3, probs.Count);
        Assert.Empty(started);

        // Hop 3 (raw prob = 0.0) processed while speech subscriber is attached -> smoothed = 2/3 -> triggers SpeechStarted!
        service.Process(capture, render, 1, SampleRate, new CaptureRange(1, 5, 5, 4 * HopLength, 5 * HopLength, 5));
        service.Predict(new float[HopLength], new AudioSegment(1, 3 * HopLength, 4 * HopLength));
        Assert.Equal(4, probs.Count);
        Assert.True(probs[3].IsSpeech);
        Assert.Single(started);
        Assert.Equal(new AudioSegment(1, 3 * HopLength, 4 * HopLength), started[0]);
    }

    [Fact]
    public void Predict_PaddingAndMaxSpeechHops_ComputesExactBacktrackedCoordinates()
    {
        // PadStartHops=1 (20ms), PreSpeechPaddingMs=40ms (2 hops) -> total 3 hops backtrack before first speech hop.
        // Hops 0..4 silence, hops 5..7 speech (MaxSpeechHops=3 -> ends at hop 7), hop 8 silence (no ghost utterance!).
        var runner = new SequenceDfsmnRunner([0f, 0f, 0f, 0f, 0f, 1f, 1f, 1f, 0f]);
        using var service = CreateService(runner, minSpeechHops: 2, minSilenceHops: 2, padStartHops: 1, preSpeechPaddingMs: 40, maxSpeechHops: 3);

        var started = new List<AudioSegment>();
        var ended = new List<AudioSegment>();
        service.OnSpeechStarted += (_, e) => started.Add(e.SpeechSegment);
        service.OnSpeechEnded += (_, e) => ended.Add(e.SpeechSegment);

        float[] capture = new float[HopLength];
        float[] render = new float[HopLength];
        for (int step = 0; step < 10; step++)
            service.Process(capture, render, 1, SampleRate, new CaptureRange(1, step + 1, step + 1, step * HopLength, (step + 1) * HopLength, step + 1));

        service.Predict(new float[9 * HopLength], new AudioSegment(1, 0, 9 * HopLength));

        // Speech detected at hop 6 (1-based hop 7, [1920, 2240)): start hop = 7 - 2 + 1 - 3 = 3 (0-based index 2 -> sample 640).
        Assert.Single(started);
        Assert.Equal(new AudioSegment(1, 640, 2240), started[0]);
        // MaxSpeechHops=3 triggers on hop 7 (0-based index 7 -> end 2560); hop 8 silence does not create a ghost utterance.
        Assert.Single(ended);
        Assert.Equal(new AudioSegment(1, 640, 2560), ended[0]);
    }

    [Fact]
    public void Predict_ReentrantResetVadAndDisposeInsideCallback_StopsRemainingDispatch()
    {
        var runner = new SequenceDfsmnRunner([1f, 1f, 1f]);
        using var service = CreateService(runner, minSpeechHops: 1);

        int probCount = 0;
        int speechCount = 0;
        service.OnProbability += (_, _) =>
        {
            if (++probCount == 1)
                service.ResetVad();
        };
        service.OnSpeaking += (_, _) => speechCount++;

        float[] capture = new float[HopLength];
        float[] render = new float[HopLength];
        for (int step = 0; step < 3; step++)
            service.Process(capture, render, 1, SampleRate, new CaptureRange(1, step + 1, step + 1, step * HopLength, (step + 1) * HopLength, step + 1));

        service.Predict(new float[640], new AudioSegment(1, 0, 640));
        Assert.Equal(1, probCount);
        Assert.Equal(0, speechCount);

        // Reentrant Dispose stops remaining dispatch and subsequent Predict throws ObjectDisposedException.
        var runner2 = new SequenceDfsmnRunner([1f, 1f, 1f]);
        var disposableService = CreateService(runner2, minSpeechHops: 1);
        int disposedProbs = 0;
        disposableService.OnProbability += (_, _) =>
        {
            if (++disposedProbs == 1)
                disposableService.Dispose();
        };
        for (int step = 0; step < 3; step++)
        {
            var range = new CaptureRange(1, step + 1, step + 1, step * HopLength, (step + 1) * HopLength, step + 1);
            disposableService.Process(capture, render, 1, SampleRate, in range);
        }

        disposableService.Predict(new float[640], new AudioSegment(1, 0, 640));
        Assert.Equal(1, disposedProbs);
        Assert.Throws<ObjectDisposedException>(() => disposableService.Predict(new float[HopLength], new AudioSegment(1, 640, 960)));
    }

    [Fact]
    public void DfsmnAecService_ProcessWithCaptureRange_DetectsEmptyFifoDiscontinuity()
    {
        var runner = new SequenceDfsmnRunner([0f, 0f, 0f], hasVad: false);
        var options = Options.Create(new DfsmnAecOptions());
        using var aec = new DfsmnAecService(options, runner, MvnTransform.Identity(DfsmnAecOptions.DefaultFeatureDim));

        float[] capture = new float[HopLength];
        float[] render = new float[HopLength];
        aec.Process(capture, render, 1, SampleRate, new CaptureRange(1, 1, 1, 0, 320, 1));
        aec.Process(capture, render, 1, SampleRate, new CaptureRange(1, 2, 2, 320, 640, 2));
        Assert.Equal(0, runner.ResetCount);

        aec.Process(capture, render, 1, SampleRate, new CaptureRange(2, 1, 1, 0, 320, 3));
        Assert.Equal(1, runner.ResetCount);
    }

    private static DfsmnAecVadService CreateService(
        IDfsmnMaskRunner runner,
        int smoothWindowHops = 1,
        int minSpeechHops = 2,
        int minSilenceHops = 2,
        int padStartHops = 0,
        int preSpeechPaddingMs = 0,
        int maxSpeechHops = 1500)
    {
        var options = Options.Create(new DfsmnAecVadOptions
        {
            Vad = new DfsmnVadOptions
            {
                Enabled = true,
                SmoothWindowHops = smoothWindowHops,
                SpeechThreshold = 0.55f,
                MinSpeechHops = minSpeechHops,
                MinSilenceHops = minSilenceHops,
                PadStartHops = padStartHops,
                PreSpeechPaddingMs = preSpeechPaddingMs,
                MaxSpeechHops = maxSpeechHops,
            },
        });
        return new DfsmnAecVadService(options, runner, MvnTransform.Identity(DfsmnAecOptions.DefaultFeatureDim));
    }

    private sealed class SequenceDfsmnRunner(float[] probabilities, bool hasVad = true) : IDfsmnMaskRunner
    {
        private int _index;

        public int FeatureDim => DfsmnAecOptions.DefaultFeatureDim;
        public int MaskBins => DfsmnAecOptions.DefaultMaskBins;
        public bool HasVadProbabilities => hasVad;
        public int ResetCount { get; private set; }

        public void Run(ReadOnlySpan<float> features, int frames, Span<float> masks) => masks.Fill(1f);

        public void Run(ReadOnlySpan<float> features, int frames, Span<float> masks, Span<float> vadProbabilities)
        {
            masks.Fill(1f);
            for (int i = 0; i < frames; i++)
                vadProbabilities[i] = _index < probabilities.Length ? probabilities[_index++] : 0f;
        }

        public void Reset() => ResetCount++;

        public void Dispose() { }
    }
}
