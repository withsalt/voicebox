using System.Runtime.CompilerServices;
using VoiceBox.Core.Services.LlmService;
using VoiceBox.Core.Services.LlmService.Models;

namespace VoiceBox.Assistant.Speaker.Benchmark.Harness;

internal sealed class BenchmarkStubLlmService : IStreamingLlmService
{
    public Task<LlmCompletionResult> CompleteAsync(IReadOnlyList<ChatMessage> messages, LlmCompleteOptions? options = null, CancellationToken ct = default)
    {
        ct.ThrowIfCancellationRequested();
        return Task.FromResult(new LlmCompletionResult { Text = "正在播放。" });
    }

    public async IAsyncEnumerable<LlmTextChunk> StreamAsync(
        IReadOnlyList<ChatMessage> messages,
        LlmCompleteOptions? options = null,
        [EnumeratorCancellation] CancellationToken ct = default)
    {
        await Task.Yield();
        ct.ThrowIfCancellationRequested();
        yield return new LlmTextChunk
        {
            Text = "正在播放。",
            Kind = LlmChunkKind.Text,
            IsFinal = true,
        };
    }

    public void Dispose()
    {
    }
}
