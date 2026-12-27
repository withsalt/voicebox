using VoiceBox.Core.Services.ASRService;
using VoiceBox.Core.Services.ASRService.Models;

namespace VoiceBox.Assistant.Speaker.Benchmark.Harness;

internal sealed class BenchmarkStubAsrService : IStreamASRService
{
    private long _session;

    public Task<SessionInfo> StartSessionAsync(CancellationToken ct = default)
    {
        ct.ThrowIfCancellationRequested();
        return Task.FromResult(new SessionInfo($"e2e-asr-{Interlocked.Increment(ref _session)}"));
    }

    public void FeedAudio(string sessionId, ReadOnlySpan<float> audioData)
    {
    }

    public IAsyncEnumerable<AsrResult> GetStreamResultAsync(string sessionId, CancellationToken ct = default) => AsyncEnumerable.Empty<AsrResult>();

    public Task<AsrResult?> FinishSessionAsync(string sessionId, CancellationToken ct = default)
    {
        ct.ThrowIfCancellationRequested();
        return Task.FromResult<AsrResult?>(new AsrResult { Text = "测试语音" });
    }

    public Task CancelSessionAsync(string sessionId, CancellationToken ct = default)
    {
        ct.ThrowIfCancellationRequested();
        return Task.CompletedTask;
    }

    public void Dispose()
    {
    }
}
