using Microsoft.Extensions.Options;
using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.VadService.Models;
using VoiceBox.VAD.FireRed.Models;
using Xunit;

namespace VoiceBox.VAD.FireRed.Tests;

public sealed class FireRedVoiceActivityDetectServiceTests
{
    private const int SampleRate = 16000;
    private const int FrameShift = 160;
    private const int FrameLength = 400;

    [Theory]
    [InlineData(0)]
    [InlineData(2)]
    public void Constructor_NonMonoChannelCount_ThrowsNotSupportedException(uint channels)
    {
        var options = Options.Create(new FireRedVadOptions
        {
            SampleRate = SampleRate,
            ChannelCount = channels,
        });

        Assert.Throws<NotSupportedException>(() => CreateVad(options, new SequenceFireRedRunner([])));
    }

    [Fact]
    public void Constructor_InvalidOptions_ThrowsAndDoesNotMutateCallerPadStartFrame()
    {
        Assert.Throws<ArgumentException>(
            () => CreateVad(new FireRedVadOptions { SampleRate = 8000 }, new SequenceFireRedRunner([])));
        Assert.Throws<ArgumentOutOfRangeException>(
            () => CreateVad(new FireRedVadOptions { SmoothWindowSize = 0 }, new SequenceFireRedRunner([])));
        Assert.Throws<ArgumentOutOfRangeException>(
            () => CreateVad(new FireRedVadOptions { MaxSpeechFrame = -1 }, new SequenceFireRedRunner([])));

        var options = new FireRedVadOptions { SmoothWindowSize = 5, PadStartFrame = 2 };
        using var vad = CreateVad(options, new SequenceFireRedRunner([]));
        Assert.Equal(2, options.PadStartFrame);
    }

    [Fact]
    public void FeedAudio_400SampleWindowWith160Shift_EmitsStrictlyFrameShiftProbabilitySegments()
    {
        var runner = new SequenceFireRedRunner([0.1f, 0.2f, 0.9f, 0.9f]);
        using var vad = CreateVad(new FireRedVadOptions { SmoothWindowSize = 1, PadStartFrame = 1 }, runner);

        var probs = new List<VadProbabilityEventArgs>();
        vad.OnProbability += (_, e) => probs.Add(e);

        const long origin = 1000;
        float[] chunk160 = new float[160];

        vad.FeedAudio(chunk160, new AudioSegment(1, origin, origin + 160));
        Assert.Empty(probs);

        vad.FeedAudio(chunk160, new AudioSegment(1, origin + 160, origin + 320));
        Assert.Empty(probs);

        vad.FeedAudio(chunk160, new AudioSegment(1, origin + 320, origin + 480));
        Assert.Single(probs);
        Assert.Equal(1, probs[0].FrameIndex);
        Assert.Equal(new AudioSegment(1, origin, origin + FrameShift), probs[0].Segment);
        Assert.Equal(TimeSpan.FromMilliseconds(10), probs[0].FrameDuration);

        vad.FeedAudio(chunk160, new AudioSegment(1, origin + 480, origin + 640));
        Assert.Equal(2, probs.Count);
        Assert.Equal(new AudioSegment(1, origin + FrameShift, origin + 2 * FrameShift), probs[1].Segment);
    }

    [Fact]
    public void FeedAudio_PreSpeechPadding_DoesNotDoublePadWithPadStartFrameAndClampsAtPreviousEnd()
    {
        // Utterance 1: frames 51..58 speech, frames 59..60 silence -> ends at frame 60 (9600).
        // Utterance 2: frames 63..70 speech (gap of 2 silence frames = 320 samples), frames 71..72 silence -> ends at frame 72 (11520).
        // With PreSpeechPaddingMs = 300ms (4800 samples):
        //   Utterance 1 starts at Min(rawStart=7200, detectionEnd(9280)-4800=4480) = 4480 (no double pad to 3680).
        //   Utterance 2's pre-pad reaches 11200-4800=6400, which MUST clamp strictly at previous end 9600!
        float[] probsA = new float[74];
        Array.Fill(probsA, 1f, 50, 8); // frames 51..58
        Array.Fill(probsA, 1f, 62, 8); // frames 63..70
        var runnerA = new SequenceFireRedRunner(probsA);
        using var vadA = CreateVad(
            new FireRedVadOptions
            {
                SmoothWindowSize = 1,
                PadStartFrame = 5,
                MinSpeechFrame = 8,
                MinSilenceFrame = 2,
                PreSpeechPaddingMs = 300,
                MaxSpeechFrame = 3000,
            },
            runnerA);

        var startedA = new List<VadSpeechEventArgs>();
        var speakingA = new List<VadSpeechEventArgs>();
        var endedA = new List<VadSpeechEventArgs>();
        vadA.OnSpeechStarted += (_, e) => startedA.Add(e);
        vadA.OnSpeaking += (_, e) => speakingA.Add(e);
        vadA.OnSpeechEnded += (_, e) => endedA.Add(e);

        int totalSamplesA = FrameLength + (probsA.Length - 1) * FrameShift;
        vadA.FeedAudio(new float[totalSamplesA], new AudioSegment(1, 0, totalSamplesA));

        Assert.Equal(2, startedA.Count);
        Assert.Equal(new AudioSegment(1, 4480, 9280), startedA[0].SpeechSegment);
        Assert.Equal(new AudioSegment(1, 9600, 11200), startedA[1].SpeechSegment);

        Assert.Equal(2, endedA.Count);
        Assert.Equal(new AudioSegment(1, 4480, 9600), endedA[0].SpeechSegment);
        Assert.Equal(new AudioSegment(1, 9600, 11520), endedA[1].SpeechSegment);
        Assert.Equal(AudioSegment.Empty, endedA[0].ChunkSegment);
        Assert.Equal(TimeSpan.FromSeconds((9600 - 4480) / (double)SampleRate), endedA[0].Duration);

        // Utterance 1 Speaking chunks: [4480, 9280) + [9280, 9600); Utterance 2 Speaking chunks: [9600, 11200) + [11200, 11520).
        Assert.Equal(4, speakingA.Count);
        Assert.Equal(new AudioSegment(1, 4480, 9280), speakingA[0].ChunkSegment);
        Assert.Equal(new AudioSegment(1, 9280, 9600), speakingA[1].ChunkSegment);
        Assert.Equal(new AudioSegment(1, 9600, 11200), speakingA[2].ChunkSegment);
        Assert.Equal(new AudioSegment(1, 11200, 11520), speakingA[3].ChunkSegment);

        // Case B: PreSpeechPaddingMs = 50ms (800 samples) -> smaller than PadStart+MinSpeech -> rawStart (7200) wins.
        var runnerB = new SequenceFireRedRunner(probsA);
        using var vadB = CreateVad(
            new FireRedVadOptions
            {
                SmoothWindowSize = 1,
                PadStartFrame = 5,
                MinSpeechFrame = 8,
                MinSilenceFrame = 2,
                PreSpeechPaddingMs = 50,
                MaxSpeechFrame = 3000,
            },
            runnerB);

        var startedB = new List<AudioSegment>();
        vadB.OnSpeechStarted += (_, e) => startedB.Add(e.SpeechSegment);
        vadB.FeedAudio(new float[totalSamplesA], new AudioSegment(1, 0, totalSamplesA));

        Assert.Equal(2, startedB.Count);
        Assert.Equal(new AudioSegment(1, 7200, 9280), startedB[0]);
    }

    [Fact]
    public void FeedAudio_MaxSpeechFrameFollowedBySilence_DoesNotEmitGhostUtterance()
    {
        // 4 speech frames hit MaxSpeechFrame=4 at frame 4 ([0, 640)); frames 5..8 are silence -> must NOT start a ghost utterance!
        float[] probs = [1f, 1f, 1f, 1f, 0f, 0f, 0f, 0f];
        var runner = new SequenceFireRedRunner(probs);
        using var vad = CreateVad(
            new FireRedVadOptions
            {
                SmoothWindowSize = 1,
                PadStartFrame = 1,
                MinSpeechFrame = 1,
                MinSilenceFrame = 2,
                PreSpeechPaddingMs = 0,
                MaxSpeechFrame = 4,
            },
            runner);

        var started = new List<AudioSegment>();
        var ended = new List<AudioSegment>();
        vad.OnSpeechStarted += (_, e) => started.Add(e.SpeechSegment);
        vad.OnSpeechEnded += (_, e) => ended.Add(e.SpeechSegment);

        int totalSamples = FrameLength + (probs.Length - 1) * FrameShift;
        vad.FeedAudio(new float[totalSamples], new AudioSegment(1, 0, totalSamples));

        Assert.Single(started);
        Assert.Equal(new AudioSegment(1, 0, 160), started[0]);
        Assert.Single(ended);
        Assert.Equal(new AudioSegment(1, 0, 640), ended[0]);
    }

    [Fact]
    public void FeedAudio_MaxSpeechFrameContinuousSpeechAndSingleFrameLimit_SplitsCleanlyWithoutLockup()
    {
        // Continuous speech with MaxSpeechFrame = 1: frames 1..6 must emit 3 clean non-overlapping utterances instead of locking up.
        float[] probs = [1f, 1f, 1f, 1f, 1f, 1f];
        var runner = new SequenceFireRedRunner(probs);
        using var vad = CreateVad(
            new FireRedVadOptions
            {
                SmoothWindowSize = 1,
                PadStartFrame = 1,
                MinSpeechFrame = 1,
                MinSilenceFrame = 2,
                PreSpeechPaddingMs = 0,
                MaxSpeechFrame = 1,
            },
            runner);

        var started = new List<AudioSegment>();
        var ended = new List<AudioSegment>();
        vad.OnSpeechStarted += (_, e) => started.Add(e.SpeechSegment);
        vad.OnSpeechEnded += (_, e) => ended.Add(e.SpeechSegment);

        int totalSamples = FrameLength + (probs.Length - 1) * FrameShift;
        vad.FeedAudio(new float[totalSamples], new AudioSegment(1, 0, totalSamples));

        Assert.Equal(3, started.Count);
        Assert.Equal(3, ended.Count);
        Assert.Equal(new AudioSegment(1, 0, 320), ended[0]);
        Assert.Equal(new AudioSegment(1, 320, 640), ended[1]);
        Assert.Equal(new AudioSegment(1, 640, 960), ended[2]);
    }

    [Fact]
    public void FeedAudio_ProbabilityOnlyToSpeechTransition_PreservesUnifiedSmootherAndResetsSpeechStateOnDetach()
    {
        // SmoothWindowSize = 5: first 5 frames = 1.0 (probability-only), frame 6 = 0.0 (speech attached).
        // Unified smoother must report 4/5 = 0.8f (IsSpeech = true), not 0.0f!
        float[] probs = [1f, 1f, 1f, 1f, 1f, 0f, 1f, 1f];
        var runner = new SequenceFireRedRunner(probs);
        using var vad = CreateVad(
            new FireRedVadOptions
            {
                SmoothWindowSize = 5,
                SpeechThreshold = 0.55f,
                PadStartFrame = 1,
                MinSpeechFrame = 1,
                MinSilenceFrame = 2,
                PreSpeechPaddingMs = 0,
            },
            runner);

        var observedProbs = new List<VadProbabilityEventArgs>();
        var started = new List<AudioSegment>();
        EventHandler<VadSpeechEventArgs> startHandler = (_, e) => started.Add(e.SpeechSegment);
        vad.OnProbability += (_, e) => observedProbs.Add(e);

        // First 5 frames: probability-only.
        int firstLen = FrameLength + 4 * FrameShift;
        vad.FeedAudio(new float[firstLen], new AudioSegment(1, 0, firstLen));
        Assert.Equal(5, observedProbs.Count);
        Assert.Equal(1.0f, observedProbs[^1].SmoothedProbability, precision: 4);

        // Attach speech subscriber for frame 6 (raw prob = 0.0 -> smoothed = 0.8 >= 0.55 -> triggers speech!).
        vad.OnSpeechStarted += startHandler;
        vad.FeedAudio(new float[FrameShift], new AudioSegment(1, firstLen, firstLen + FrameShift));
        Assert.Equal(6, observedProbs.Count);
        Assert.Equal(0.8f, observedProbs[^1].SmoothedProbability, precision: 4);
        Assert.True(observedProbs[^1].IsSpeech);
        Assert.Single(started);

        // Detach speech while probability stays active (frame 7), then re-attach (frame 8) -> clean new SpeechStarted!
        vad.OnSpeechStarted -= startHandler;
        vad.FeedAudio(new float[FrameShift], new AudioSegment(1, firstLen + FrameShift, firstLen + 2 * FrameShift));
        vad.OnSpeechStarted += startHandler;
        vad.FeedAudio(new float[FrameShift], new AudioSegment(1, firstLen + 2 * FrameShift, firstLen + 3 * FrameShift));
        Assert.Equal(2, started.Count);
        Assert.Equal(new AudioSegment(1, 7 * FrameShift, 8 * FrameShift), started[1]);
    }

    [Fact]
    public void FeedAudio_ZeroSubscribersAfterUnsubscribeAndRunnerFailureAndReentrantControls_BehaveCorrectly()
    {
        float[] probs = Enumerable.Repeat(1f, 20).ToArray();
        var runner = new SequenceFireRedRunner(probs);
        using var vad = CreateVad(
            new FireRedVadOptions
            {
                SmoothWindowSize = 1,
                PadStartFrame = 1,
                MinSpeechFrame = 1,
                MinSilenceFrame = 2,
                PreSpeechPaddingMs = 0,
            },
            runner);

        // Runner throws on first call -> timeline/remainder must NOT be mutated.
        runner.ThrowNext = true;
        var probsSeen = new List<AudioSegment>();
        EventHandler<VadProbabilityEventArgs> probHandler = (_, e) => probsSeen.Add(e.Segment);
        vad.OnProbability += probHandler;

        Assert.Throws<InvalidOperationException>(() => vad.FeedAudio(new float[FrameLength], new AudioSegment(1, 0, FrameLength)));
        Assert.Empty(probsSeen);

        // Retrying the exact same segment succeeds with exact origin=0.
        runner.ThrowNext = false;
        vad.FeedAudio(new float[FrameLength], new AudioSegment(1, 0, FrameLength));
        Assert.Single(probsSeen);
        Assert.Equal(new AudioSegment(1, 0, FrameShift), probsSeen[0]);

        // Detaching all subscribers then feeding a gap resets cleanly instead of throwing.
        vad.OnProbability -= probHandler;
        vad.FeedAudio(new float[FrameShift], new AudioSegment(2, 5000, 5000 + FrameShift));
        Assert.Equal(1, runner.ResetCount);

        // Reentrant Reset inside callback stops tail.
        int speakingCount = 0;
        EventHandler<VadSpeechEventArgs> resetHandler = (_, _) =>
        {
            if (++speakingCount == 1)
                vad.Reset();
        };
        vad.OnSpeaking += resetHandler;
        int len = FrameLength + 10 * FrameShift;
        vad.FeedAudio(new float[len], new AudioSegment(3, 0, len));
        Assert.Equal(1, speakingCount);
        Assert.Equal(2, runner.ResetCount);
        vad.OnSpeaking -= resetHandler;

        // Reentrant FeedAudio throws Fail-Fast.
        vad.OnSpeaking += (_, _) => vad.FeedAudio(new float[FrameShift], new AudioSegment(4, FrameLength, FrameLength + FrameShift));
        Assert.Throws<InvalidOperationException>(() => vad.FeedAudio(new float[FrameLength], new AudioSegment(4, 0, FrameLength)));
    }

    private static FireRedVoiceActivityDetectService CreateVad(FireRedVadOptions options, IFireRedVadRunner runner)
        => CreateVad(Options.Create(options), runner);

    private static FireRedVoiceActivityDetectService CreateVad(IOptions<FireRedVadOptions> options, IFireRedVadRunner runner)
    {
        float[] means = new float[KaldiFbankExtractor.NumBins];
        float[] invStd = Enumerable.Repeat(1f, KaldiFbankExtractor.NumBins).ToArray();
        return new FireRedVoiceActivityDetectService(options, runner, means, invStd);
    }

    private sealed class SequenceFireRedRunner(float[] probabilities) : IFireRedVadRunner
    {
        private int _index;

        public bool ThrowNext { get; set; }
        public int ResetCount { get; private set; }

        public float[] Run(float[][] fbankFrames)
        {
            if (ThrowNext)
                throw new InvalidOperationException("Simulated runner failure.");

            float[] result = new float[fbankFrames.Length];
            for (int i = 0; i < result.Length; i++)
                result[i] = _index < probabilities.Length ? probabilities[_index++] : 0f;
            return result;
        }

        public void ResetCaches()
        {
            ResetCount++;
            _index = 0;
        }

        public void Dispose() { }
    }
}
