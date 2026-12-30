using Microsoft.Extensions.Options;
using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.VadService.Models;
using VoiceBox.VAD.Silero.Models;
using Xunit;

namespace VoiceBox.VAD.Silero.Tests;

public sealed class SileroVoiceActivityDetectServiceTests
{
    private const int SampleRate = 16000;
    private const int WindowSamples = 512;

    [Theory]
    [InlineData(0)]
    [InlineData(2)]
    public void Constructor_NonMonoChannelCount_ThrowsNotSupportedException(uint channels)
    {
        var options = Options.Create(new SileroVadOptions
        {
            SampleRate = SampleRate,
            ChannelCount = channels,
        });

        Assert.Throws<NotSupportedException>(() => new SileroVoiceActivityDetectService(options, new RecordingSileroRunner()));
    }

    [Theory]
    [InlineData(1999)]
    [InlineData(2000)]
    [InlineData(2001)]
    [InlineData(2500)]
    [InlineData(10000)]
    public void FeedAudio_LongAudioAcrossTwoSecondBoundary_EmitsExactContiguousSegments(int durationMs)
    {
        int totalSamples = durationMs * SampleRate / 1000;
        float[] input = Enumerable.Range(1, totalSamples).Select(static i => (float)i).ToArray();
        var runner = new RecordingSileroRunner();
        using var vad = CreateVad(runner, maxSpeechDurationMs: 0);
        var chunks = new List<AudioSegment>();
        var probs = new List<AudioSegment>();
        vad.OnSpeaking += (_, e) => chunks.Add(e.ChunkSegment);
        vad.OnProbability += (_, e) => probs.Add(e.Segment);

        vad.FeedAudio(input, new AudioSegment(1, 0, totalSamples));

        int expectedWindows = totalSamples / WindowSamples;
        Assert.Equal(expectedWindows, runner.Windows.Count);
        Assert.Equal(expectedWindows, chunks.Count);
        Assert.Equal(expectedWindows, probs.Count);

        float[] observedInRunner = runner.Windows.SelectMany(static w => w).ToArray();
        float[] expectedSamples = input.AsSpan(0, expectedWindows * WindowSamples).ToArray();
        Assert.Equal(expectedSamples, observedInRunner);

        for (int i = 0; i < expectedWindows; i++)
        {
            var expectedSeg = new AudioSegment(1, i * WindowSamples, (i + 1) * WindowSamples);
            Assert.Equal(expectedSeg, chunks[i]);
            Assert.Equal(expectedSeg, probs[i]);
        }
    }

    [Fact]
    public void FeedAudio_LongAudioWithPreExistingRemainder_PreservesRemainderAndExactCoordinates()
    {
        const int remainderLen = 300;
        const int burstLen = SampleRate * 2;
        float[] remainder = Enumerable.Range(1, remainderLen).Select(static i => (float)i).ToArray();
        float[] burst = Enumerable.Range(remainderLen + 1, burstLen).Select(static i => (float)i).ToArray();

        var runner = new RecordingSileroRunner();
        using var vad = CreateVad(runner, maxSpeechDurationMs: 0);
        var chunks = new List<AudioSegment>();
        vad.OnSpeaking += (_, e) => chunks.Add(e.ChunkSegment);

        vad.FeedAudio(remainder, new AudioSegment(2, 1000, 1000 + remainderLen));
        Assert.Empty(runner.Windows);
        Assert.Empty(chunks);

        vad.FeedAudio(burst, new AudioSegment(2, 1000 + remainderLen, 1000 + remainderLen + burstLen));

        int expectedWindows = (remainderLen + burstLen) / WindowSamples;
        Assert.Equal(expectedWindows, runner.Windows.Count);
        Assert.Equal(expectedWindows, chunks.Count);
        Assert.Equal(new AudioSegment(2, 1000, 1000 + WindowSamples), chunks[0]);
        Assert.Equal(new AudioSegment(2, 1000 + (expectedWindows - 1) * WindowSamples, 1000 + expectedWindows * WindowSamples), chunks[^1]);
    }

    [Fact]
    public void FeedAudio_PreSpeechPaddingAndMaxSpeech_RespectsOriginAndPreviousUtteranceEnd()
    {
        // PreSpeechPaddingMs = 64ms -> 1024 samples (2 windows); MaxSpeechDurationMs = 96ms -> 1536 samples (3 windows).
        var runner = new SequenceSileroRunner([0f, 0f, 0f, 1f, 1f, 1f, 1f, 0f, 0f]);
        using var vad = CreateVad(runner, preSpeechPaddingMs: 64, minSilenceDurationMs: 64, maxSpeechDurationMs: 96);

        var started = new List<VadSpeechEventArgs>();
        var speaking = new List<VadSpeechEventArgs>();
        var ended = new List<VadSpeechEventArgs>();
        vad.OnSpeechStarted += (_, e) => started.Add(e);
        vad.OnSpeaking += (_, e) => speaking.Add(e);
        vad.OnSpeechEnded += (_, e) => ended.Add(e);

        const long origin = 500;
        float[] input = new float[9 * WindowSamples];
        vad.FeedAudio(input, new AudioSegment(1, origin, origin + input.Length));

        // Window 3 (index 3, [origin+1536, origin+2048)) triggers speech with 1024-sample pre-pad -> [origin+512, origin+2048).
        // Length = 1536 == maxSpeechSamples, so it immediately emits SpeechEnded at origin+2048!
        Assert.Equal(2, started.Count);
        Assert.Equal(new AudioSegment(1, origin + 512, origin + 2048), started[0].SpeechSegment);
        Assert.Equal(started[0].SpeechSegment, started[0].ChunkSegment);

        Assert.Equal(2, ended.Count);
        Assert.Equal(new AudioSegment(1, origin + 512, origin + 2048), ended[0].SpeechSegment);
        Assert.Equal(AudioSegment.Empty, ended[0].ChunkSegment);
        Assert.Equal(TimeSpan.FromSeconds(1536 / (double)SampleRate), ended[0].Duration);

        // Next speech starts at window 4 ([origin+2048, origin+2560)): pre-pad MUST clamp to previous end (origin+2048).
        Assert.Equal(new AudioSegment(1, origin + 2048, origin + 2560), started[1].SpeechSegment);
        // Continues through windows 5, 6 (length hits 1536 -> MaxSpeech at window 6 -> origin+3584).
        Assert.Equal(new AudioSegment(1, origin + 2048, origin + 3584), ended[1].SpeechSegment);
    }

    [Fact]
    public void FeedAudio_ZeroSubscribersThenSubscribe_AnchorsCleanlyAndEnforcesContiguity()
    {
        var runner = new RecordingSileroRunner();
        using var vad = CreateVad(runner);

        // Without subscribers, FeedAudio returns early without anchoring timeline.
        vad.FeedAudio(new float[512], new AudioSegment(1, 0, 512));
        Assert.Empty(runner.Windows);

        var chunks = new List<AudioSegment>();
        vad.OnSpeaking += (_, e) => chunks.Add(e.ChunkSegment);

        // Attaching later at non-contiguous offset 2000 anchors cleanly.
        vad.FeedAudio(new float[512], new AudioSegment(1, 2000, 2512));
        Assert.Single(chunks);
        Assert.Equal(new AudioSegment(1, 2000, 2512), chunks[0]);

        // Once anchored, a non-contiguous gap must fail fast until Reset().
        Assert.Throws<InvalidOperationException>(() => vad.FeedAudio(new float[512], new AudioSegment(1, 3000, 3512)));

        vad.Reset();
        vad.FeedAudio(new float[512], new AudioSegment(1, 3000, 3512));
        Assert.Equal(2, chunks.Count);
        Assert.Equal(new AudioSegment(1, 3000, 3512), chunks[1]);
    }

    [Fact]
    public void FeedAudio_ReentrantResetInsideCallback_StopsProcessingRemainingTail()
    {
        float[] input = Enumerable.Repeat(0.5f, 40_000).ToArray();
        var runner = new RecordingSileroRunner();
        using var vad = CreateVad(runner);
        int speakingCallbacks = 0;
        vad.OnSpeaking += (_, _) =>
        {
            if (++speakingCallbacks == 1)
                vad.Reset();
        };

        vad.FeedAudio(input, new AudioSegment(1, 0, input.Length));

        Assert.Equal(1, speakingCallbacks);
        Assert.Single(runner.Windows);
        Assert.Equal(1, runner.ResetCount);
    }

    [Fact]
    public void FeedAudio_ReentrantDisposeInsideCallback_ExitsCleanlyWithoutProcessingTail()
    {
        float[] input = Enumerable.Repeat(0.5f, 40_000).ToArray();
        var runner = new RecordingSileroRunner();
        var vad = CreateVad(runner);
        int speakingCallbacks = 0;
        vad.OnSpeaking += (_, _) =>
        {
            if (++speakingCallbacks == 1)
                vad.Dispose();
        };

        vad.FeedAudio(input, new AudioSegment(1, 0, input.Length));

        Assert.Equal(1, speakingCallbacks);
        Assert.Single(runner.Windows);
    }

    [Fact]
    public void FeedAudio_8kHzAndSilenceTriggeredSpeechEnd_Uses256SampleWindows()
    {
        var runner = new SequenceSileroRunner([1f, 0f, 0f]);
        var options = Options.Create(new SileroVadOptions
        {
            SampleRate = 8000,
            ChannelCount = 1,
            PreSpeechPaddingMs = 0,
            MinSilenceDurationMs = 64,
            MaxSpeechDurationMs = 0,
        });
        using var vad = new SileroVoiceActivityDetectService(options, runner);

        var started = new List<AudioSegment>();
        var ended = new List<AudioSegment>();
        vad.OnSpeechStarted += (_, e) => started.Add(e.SpeechSegment);
        vad.OnSpeechEnded += (_, e) => ended.Add(e.SpeechSegment);

        vad.FeedAudio(new float[768], new AudioSegment(1, 0, 768));

        Assert.Single(started);
        Assert.Equal(new AudioSegment(1, 0, 256), started[0]);
        Assert.Single(ended);
        Assert.Equal(new AudioSegment(1, 0, 768), ended[0]);
    }

    [Fact]
    public void FeedAudio_UnsubscribeAllThenGap_ResetsCleanlyWithoutThrowing()
    {
        var runner = new RecordingSileroRunner();
        using var vad = CreateVad(runner);
        EventHandler<VadSpeechEventArgs> handler = (_, _) => { };
        vad.OnSpeaking += handler;

        vad.FeedAudio(new float[512], new AudioSegment(1, 0, 512));
        vad.OnSpeaking -= handler;

        // Zero subscribers with non-contiguous epoch/start must reset cleanly rather than throwing.
        vad.FeedAudio(new float[512], new AudioSegment(2, 1024, 1536));
        Assert.Single(runner.Windows);
        Assert.Equal(1, runner.ResetCount);

        var chunks = new List<AudioSegment>();
        vad.OnSpeaking += (_, e) => chunks.Add(e.ChunkSegment);
        vad.FeedAudio(new float[512], new AudioSegment(2, 2048, 2560));
        Assert.Single(chunks);
        Assert.Equal(new AudioSegment(2, 2048, 2560), chunks[0]);
    }

    [Fact]
    public void FeedAudio_SpeechDetachAndReattachWhileProbabilitySubscribed_ResetsOpenUtteranceCleanly()
    {
        var runner = new RecordingSileroRunner();
        using var vad = CreateVad(runner, preSpeechPaddingMs: 0, maxSpeechDurationMs: 0);

        var started = new List<AudioSegment>();
        EventHandler<VadSpeechEventArgs> startHandler = (_, e) => started.Add(e.SpeechSegment);
        vad.OnProbability += (_, _) => { };
        vad.OnSpeechStarted += startHandler;

        vad.FeedAudio(new float[512], new AudioSegment(1, 0, 512));
        Assert.Single(started);

        // Detach speech while probability remains active; advance 2 windows.
        vad.OnSpeechStarted -= startHandler;
        vad.FeedAudio(new float[1024], new AudioSegment(1, 512, 1536));

        // Re-attach speech: must fire OnSpeechStarted for a clean new utterance starting at 1536.
        vad.OnSpeechStarted += startHandler;
        vad.FeedAudio(new float[512], new AudioSegment(1, 1536, 2048));
        Assert.Equal(2, started.Count);
        Assert.Equal(new AudioSegment(1, 1536, 2048), started[1]);
    }

    [Fact]
    public void FeedAudio_ReentrantFeedAudioAndInvalidEmptySegment_ThrowFailFast()
    {
        var runner = new RecordingSileroRunner();
        using var vad = CreateVad(runner);

        Assert.Throws<ArgumentException>(() => vad.FeedAudio(ReadOnlySpan<float>.Empty, new AudioSegment(-1, 500, 100)));

        vad.OnSpeaking += (_, _) => vad.FeedAudio(new float[512], new AudioSegment(1, 512, 1024));
        Assert.Throws<InvalidOperationException>(() => vad.FeedAudio(new float[512], new AudioSegment(1, 0, 512)));
    }

    private static SileroVoiceActivityDetectService CreateVad(
        ISileroVadRunner runner,
        int preSpeechPaddingMs = 300,
        int minSilenceDurationMs = 300,
        int maxSpeechDurationMs = 30000)
    {
        var options = Options.Create(new SileroVadOptions
        {
            SampleRate = SampleRate,
            ChannelCount = 1,
            PreSpeechPaddingMs = preSpeechPaddingMs,
            MinSilenceDurationMs = minSilenceDurationMs,
            MaxSpeechDurationMs = maxSpeechDurationMs,
        });
        return new SileroVoiceActivityDetectService(options, runner);
    }

    private sealed class RecordingSileroRunner : ISileroVadRunner
    {
        public List<float[]> Windows { get; } = [];
        public int ResetCount { get; private set; }

        public float[] Call(float[][] audio, int sampleRate)
        {
            Windows.Add(audio[0].ToArray());
            return [1.0f];
        }

        public void ResetStates() => ResetCount++;

        public void Dispose() { }
    }

    private sealed class SequenceSileroRunner(float[] probabilities) : ISileroVadRunner
    {
        private int _index;

        public float[] Call(float[][] audio, int sampleRate)
            => [_index < probabilities.Length ? probabilities[_index++] : 0f];

        public void ResetStates() => _index = 0;

        public void Dispose() { }
    }
}
