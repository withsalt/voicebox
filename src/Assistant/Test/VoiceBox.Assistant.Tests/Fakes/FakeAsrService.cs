using System.Runtime.CompilerServices;
using VoiceBox.Core.Services.ASRService;
using VoiceBox.Core.Services.ASRService.Models;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class FakeAsrService : IStreamASRService
{
    private long _sessionSequence;

    public string ResultText { get; set; } = "你好世界";
    public IReadOnlyList<string> PreviewSnapshots { get; set; } = [];
    public TaskCompletionSource<bool>? StreamPreviewEmitted { get; set; }
    public int StartCount { get; private set; }
    public int FinishCount { get; private set; }
    public int CancelCount { get; private set; }
    public bool Disposed { get; private set; }

    public Task<SessionInfo> StartSessionAsync(CancellationToken ct = default)
    {
        ct.ThrowIfCancellationRequested();
        StartCount++;
        return Task.FromResult(new SessionInfo($"asr-{Interlocked.Increment(ref _sessionSequence)}"));
    }

    public void FeedAudio(string sessionId, ReadOnlySpan<float> audioData)
    {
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

    public Task<AsrResult?> FinishSessionAsync(string sessionId, CancellationToken ct = default)
    {
        ct.ThrowIfCancellationRequested();
        FinishCount++;
        return Task.FromResult<AsrResult?>(new AsrResult { Text = ResultText });
    }

    public Task CancelSessionAsync(string sessionId, CancellationToken ct = default)
    {
        CancelCount++;
        return Task.CompletedTask;
    }

    public void Dispose() => Disposed = true;
}
