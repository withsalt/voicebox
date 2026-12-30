using VoiceBox.Core.Services.TtsService.Models;

namespace VoiceBox.Core.Services.TtsService
{
    public interface IStreamingTtsService : ITtsService
    {
        IAsyncEnumerable<TtsAudioChunk> SynthesizeStreamAsync(string text, TtsSynthesisOptions? options = null, CancellationToken ct = default);
    }
}
