namespace VoiceBox.Assistant.Modules.Recognition.Contracts;

/// <summary>
/// Narrow control-plane interface to the recognition session manager. Isolates
/// <c>RecognitionHandler</c> and <c>WakeupHandler</c> from internal ASR provider and capture-ledger
/// changes during streaming ASR convergence.
/// </summary>
internal interface IRecognitionSessionControl
{
    Task PrepareAsync(long turnId, long operationId, CancellationToken cancellationToken);

    ValueTask DrainAudioAsync();

    Task StartAudioPump(CancellationToken cancellationToken);

    bool TryGetProviderSession(long turnId, out long operationId, out string? sessionId);

    void ReleaseCaptureTurn(long turnId);

    void OpenPreview(long turnId, string? sessionId = null);

    Task CancelSessionAsync(string sessionId);
}
