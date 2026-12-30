using VoiceBox.Core.Services.TTSService.Models;

namespace VoiceBox.Core.Services.TTSService
{
    public interface IStreamingTtsService : ITtsService
    {
        IAsyncEnumerable<TtsAudioChunk> SynthesizeStreamAsync(string text, TtsSynthesisOptions? options = null, CancellationToken ct = default);
    }
}
