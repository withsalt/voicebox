using VoiceBox.Core.Services.AsrService.Models;

namespace VoiceBox.Core.Services.AsrService
{
    public interface IStreamingAsrService : IAsrService
    {
        IAsyncEnumerable<AsrResult> StreamResultsAsync(string sessionId, CancellationToken ct = default);
    }
}
