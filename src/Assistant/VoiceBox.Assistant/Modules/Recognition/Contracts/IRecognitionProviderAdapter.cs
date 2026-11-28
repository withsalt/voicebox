using VoiceBox.Assistant.Modules.Recognition.Models;

namespace VoiceBox.Assistant.Modules.Recognition.Contracts;

internal interface IRecognitionProviderAdapter
{
    Task<string> StartSessionAsync(CancellationToken cancellationToken);

    void FeedAudio(string sessionId, ReadOnlySpan<float> audio);

    IAsyncEnumerable<RecognitionTranscriptSnapshot> ReadStreamResultsAsync(string sessionId, CancellationToken cancellationToken);

    Task<RecognitionTranscriptSnapshot?> FinishSessionAsync(string sessionId, CancellationToken cancellationToken);

    /// <summary>
    /// Cancels an active or abandoned provider session without running final utterance decoding.
    /// The cancellation token bounds the caller's wait while provider teardown continues cleanly.
    /// </summary>
    Task CancelSessionAsync(string sessionId, CancellationToken cancellationToken);
}
