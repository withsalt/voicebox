using VoiceBox.Core.Services.AsrService;
using VoiceBox.Core.Services.AsrService.Models;

namespace VoiceBox.Assistant.Speaker.Benchmark.Harness;

internal sealed class BenchmarkStubAsrService : IStreamingAsrService
{
    private long _session;

    public Task<SessionInfo> StartSessionAsync(CancellationToken ct = default)
    {
        ct.ThrowIfCancellationRequested();
        return Task.FromResult(new SessionInfo($"e2e-asr-{Interlocked.Increment(ref _session)}"));
    }

    public void FeedAudio(ReadOnlySpan<float> samples, string sessionId)
    {
    }

    public IAsyncEnumerable<AsrResult> StreamResultsAsync(string sessionId, CancellationToken ct = default) => AsyncEnumerable.Empty<AsrResult>();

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
