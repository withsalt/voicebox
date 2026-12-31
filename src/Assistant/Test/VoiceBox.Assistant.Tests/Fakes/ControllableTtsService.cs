using System.Runtime.CompilerServices;
using VoiceBox.Core.Services.TtsService;
using VoiceBox.Core.Services.TtsService.Models;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class ControllableTtsService : IStreamingTtsService
{
    private const int SampleRate = 16000;

    public int OutputSampleRate => SampleRate;
    public int OutputChannels => 1;
    public volatile bool HoldPlayback;
    public TaskCompletionSource<bool> PlaybackEntered { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);

    public IReadOnlyList<TtsVoice> ListVoices() => [new TtsVoice { Name = "test" }];
    public TtsVoice? GetDefaultVoice() => new TtsVoice { Name = "test" };

    public Task<TtsResult> SynthesizeAsync(string text, TtsSynthesisOptions? options = null, CancellationToken ct = default)
        => Task.FromResult(new TtsResult { Samples = new float[320], SampleRate = OutputSampleRate, Channels = 1, Voice = "test" });

    public async IAsyncEnumerable<TtsAudioChunk> SynthesizeStreamAsync(
        string text,
        TtsSynthesisOptions? options = null,
        [EnumeratorCancellation] CancellationToken ct = default)
    {
        yield return new TtsAudioChunk
        {
            Samples = new float[320],
            SampleRate = OutputSampleRate,
            Channels = 1,
            IsFinal = !HoldPlayback,
            EmittedSeconds = 0.02,
        };
        if (HoldPlayback)
        {
            PlaybackEntered.TrySetResult(true);
            await Task.Delay(Timeout.InfiniteTimeSpan, ct).ConfigureAwait(false);
        }
    }

    public void Dispose() { }
}
