using System.Runtime.CompilerServices;
using VoiceBox.Core.Services.TtsService;
using VoiceBox.Core.Services.TtsService.Models;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class FakeTtsService : IStreamingTtsService
{
    public int OutputSampleRate => 16000;
    public int OutputChannels => 1;
    public bool Disposed { get; private set; }

    public IReadOnlyList<TtsVoice> ListVoices() => [new TtsVoice { Name = "test" }];
    public TtsVoice? GetDefaultVoice() => new TtsVoice { Name = "test" };

    public Task<TtsResult> SynthesizeAsync(string text, TtsSynthesisOptions? options = null, CancellationToken ct = default)
    {
        ct.ThrowIfCancellationRequested();
        return Task.FromResult(new TtsResult
        {
            Samples = new float[320],
            SampleRate = OutputSampleRate,
            Channels = OutputChannels,
            Voice = "test",
        });
    }

    public async IAsyncEnumerable<TtsAudioChunk> SynthesizeStreamAsync(
        string text,
        TtsSynthesisOptions? options = null,
        [EnumeratorCancellation] CancellationToken ct = default)
    {
        await Task.Yield();
        ct.ThrowIfCancellationRequested();
        float[] samples = new float[320];
        yield return new TtsAudioChunk
        {
            Samples = samples,
            SampleRate = OutputSampleRate,
            Channels = OutputChannels,
            IsFinal = true,
            EmittedSeconds = samples.Length / (double)OutputSampleRate,
        };
    }

    public void Dispose() => Disposed = true;
}
