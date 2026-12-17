using System.Runtime.CompilerServices;
using VoiceBox.Core.Services.ASRService;
using VoiceBox.Core.Services.ASRService.Models;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class FakeAsrService : IStreamASRService
{
    private readonly object _audioLock = new();
    private readonly List<float[]> _fedChunks = [];
    private long _sessionSequence;

    public string ResultText { get; set; } = "你好世界";
    public IReadOnlyList<string> PreviewSnapshots { get; set; } = [];
    public TaskCompletionSource<bool>? StreamPreviewEmitted { get; set; }
    public TaskCompletionSource<bool>? StartSessionEntered { get; set; }
    public TaskCompletionSource<bool>? StartSessionGate { get; set; }
    public TaskCompletionSource<bool>? FinishSessionEntered { get; set; }
    public TaskCompletionSource<bool>? FinishSessionGate { get; set; }
    public int StartCount { get; private set; }
    public int FinishCount { get; private set; }
    public int CancelCount { get; private set; }
    public bool Disposed { get; private set; }

    public IReadOnlyList<float[]> FedChunks
    {
        get
        {
            lock (_audioLock)
                return _fedChunks.ToArray();
        }
    }

    public async Task<SessionInfo> StartSessionAsync(CancellationToken ct = default)
    {
        ct.ThrowIfCancellationRequested();
        StartSessionEntered?.TrySetResult(true);
        if (StartSessionGate is { } gate)
            await gate.Task.WaitAsync(ct).ConfigureAwait(false);
        StartCount++;
        return new SessionInfo($"asr-{Interlocked.Increment(ref _sessionSequence)}");
    }

    public void FeedAudio(string sessionId, ReadOnlySpan<float> audioData)
    {
        if (audioData.IsEmpty)
            return;

        lock (_audioLock)
            _fedChunks.Add(audioData.ToArray());
    }

    public async IAsyncEnumerable<AsrResult> GetStreamResultAsync(string sessionId, [EnumeratorCancellation] CancellationToken ct = default)
    {
        foreach (string preview in PreviewSnapshots)
        {
            ct.ThrowIfCancellationRequested();
            yield return new AsrResult { Text = preview };
            await Task.Yield();
        }

        StreamPreviewEmitted?.TrySetResult(true);
    }

    public async Task<AsrResult?> FinishSessionAsync(string sessionId, CancellationToken ct = default)
    {
        ct.ThrowIfCancellationRequested();
        FinishSessionEntered?.TrySetResult(true);
        if (FinishSessionGate is { } gate)
            await gate.Task.WaitAsync(ct).ConfigureAwait(false);
        FinishCount++;
        return new AsrResult { Text = ResultText };
    }

    public Task CancelSessionAsync(string sessionId, CancellationToken ct = default)
    {
        CancelCount++;
        return Task.CompletedTask;
    }

    public void Dispose() => Disposed = true;
}
