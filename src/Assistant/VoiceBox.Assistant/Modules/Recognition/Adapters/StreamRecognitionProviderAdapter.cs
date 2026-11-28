using System.Runtime.CompilerServices;
using VoiceBox.Assistant.Modules.Recognition.Contracts;
using VoiceBox.Assistant.Modules.Recognition.Models;
using VoiceBox.Core.Services.ASRService;
using VoiceBox.Core.Services.ASRService.Models;

namespace VoiceBox.Assistant.Modules.Recognition.Adapters;

/// <summary>
/// Thin anti-corruption adapter over <see cref="IStreamASRService"/>. This is the only type in
/// <c>Modules/Recognition</c> that touches <c>VoiceBox.Core.Services.ASRService</c> contracts or
/// mutable <see cref="AsrResult"/> instances.
/// </summary>
internal sealed class StreamRecognitionProviderAdapter : IRecognitionProviderAdapter
{
    private readonly IStreamASRService _service;

    public StreamRecognitionProviderAdapter(IStreamASRService service) => _service = service ?? throw new ArgumentNullException(nameof(service));

    public async Task<string> StartSessionAsync(CancellationToken cancellationToken)
    {
        SessionInfo session = await _service.StartSessionAsync(cancellationToken).ConfigureAwait(false);
        return session.SessionId;
    }

    public void FeedAudio(string sessionId, ReadOnlySpan<float> audio) => _service.FeedAudio(sessionId, audio);

    public async IAsyncEnumerable<RecognitionTranscriptSnapshot> ReadStreamResultsAsync(
        string sessionId,
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        await foreach (AsrResult item in _service.GetStreamResultAsync(sessionId, cancellationToken).ConfigureAwait(false))
        {
            if (item is null)
                continue;

            yield return MapSnapshot(item);
        }
    }

    public async Task<RecognitionTranscriptSnapshot?> FinishSessionAsync(string sessionId, CancellationToken cancellationToken)
    {
        AsrResult? result = await _service.FinishSessionAsync(sessionId, cancellationToken).ConfigureAwait(false);
        return result is null ? null : MapSnapshot(result);
    }

    public Task CancelSessionAsync(string sessionId, CancellationToken cancellationToken) => _service.CancelSessionAsync(sessionId, cancellationToken);

    private static RecognitionTranscriptSnapshot MapSnapshot(AsrResult result)
        => new(result.Text ?? string.Empty, result.CommittedText, result.UncommittedText, result.Language ?? string.Empty);
}
