using VoiceBox.Core.Services.ASRService.Models;

namespace VoiceBox.Core.Services.ASRService
{
    public interface IStreamingAsrService : IAsrService
    {
        IAsyncEnumerable<AsrResult> StreamResultsAsync(string sessionId, CancellationToken ct = default);
    }
}
