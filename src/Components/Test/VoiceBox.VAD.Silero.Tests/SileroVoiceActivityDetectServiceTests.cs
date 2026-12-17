using Microsoft.Extensions.Options;
using VoiceBox.VAD.Silero;
using VoiceBox.VAD.Silero.Models;
using Xunit;

namespace VoiceBox.VAD.Silero.Tests;

public sealed class SileroVoiceActivityDetectServiceTests
{
    private const int SampleRate = 16000;
    private const int WindowSamples = 512;

    [Theory]
    [InlineData(1999)]
    [InlineData(2000)]
    [InlineData(2001)]
    [InlineData(2500)]
    [InlineData(10000)]
    public void Predict_LongAudioAcrossTwoSecondBoundary_PreservesEveryWindowWithoutHeadTruncation(int durationMs)
    {
        int totalSamples = durationMs * SampleRate / 1000;
        float[] input = Enumerable.Range(1, totalSamples).Select(static i => (float)i).ToArray();
        var runner = new RecordingSileroRunner();
        using var vad = CreateVad(runner);
        var emitted = new List<float[]>();
        vad.OnSpeaking += (_, e) => emitted.Add(e.Data);

        vad.Predict(input);

        int expectedWindows = totalSamples / WindowSamples;
        Assert.Equal(expectedWindows, runner.Windows.Count);
        Assert.Equal(expectedWindows, emitted.Count);

        float[] observedInRunner = runner.Windows.SelectMany(static w => w).ToArray();
        float[] expectedSamples = input.AsSpan(0, expectedWindows * WindowSamples).ToArray();
        Assert.Equal(expectedSamples, observedInRunner);
        Assert.Equal(expectedSamples, emitted.SelectMany(static c => c).ToArray());
    }

    [Fact]
    public void Predict_LongAudioWithPreExistingRemainder_PreservesRemainderAndAllSubsequentWindows()
    {
        const int remainderLen = 300;
        const int burstLen = SampleRate * 2;
        float[] remainder = Enumerable.Range(1, remainderLen).Select(static i => (float)i).ToArray();
        float[] burst = Enumerable.Range(remainderLen + 1, burstLen).Select(static i => (float)i).ToArray();

        var runner = new RecordingSileroRunner();
        using var vad = CreateVad(runner);
        vad.OnSpeaking += (_, _) => { };

        vad.Predict(remainder);
        Assert.Empty(runner.Windows);

        vad.Predict(burst);

        int expectedWindows = (remainderLen + burstLen) / WindowSamples;
        Assert.Equal(expectedWindows, runner.Windows.Count);
        float[] flattened = runner.Windows.SelectMany(static w => w).ToArray();
        float[] expected = Enumerable.Range(1, expectedWindows * WindowSamples).Select(static i => (float)i).ToArray();
        Assert.Equal(expected, flattened);
    }

    [Fact]
    public void Predict_ReentrantResetInsideCallback_StopsProcessingRemainingTailAfterTwoSeconds()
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

        vad.Predict(input);

        Assert.Equal(1, speakingCallbacks);
        Assert.Single(runner.Windows);
        Assert.Equal(1, runner.ResetCount);
    }

    [Fact]
    public void Predict_ReentrantDisposeInsideCallback_ExitsCleanlyWithoutProcessingTail()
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

        vad.Predict(input);

        Assert.Equal(1, speakingCallbacks);
        Assert.Single(runner.Windows);
    }

    private static SileroVoiceActivityDetectService CreateVad(ISileroVadRunner runner)
    {
        var options = Options.Create(new SileroVadOptions
        {
            SampleRate = SampleRate,
            VADModelPath = typeof(SileroVoiceActivityDetectServiceTests).Assembly.Location,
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
}
