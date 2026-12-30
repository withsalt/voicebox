using System.Runtime.CompilerServices;
using VoiceBox.Assistant.Speaker.Benchmark.Models;
using VoiceBox.Core.Services.TtsService;
using VoiceBox.Core.Services.TtsService.Models;

namespace VoiceBox.Assistant.Speaker.Benchmark.Harness;

internal sealed class BenchmarkStubTtsService : IStreamingTtsService
{
    private readonly bool _holdPlayback;
    private TaskCompletionSource _release = CompletedRelease();

    public BenchmarkStubTtsService(bool holdPlayback)
    {
        _holdPlayback = holdPlayback;
    }

    public int OutputSampleRate => SpeakerBenchmarkOptions.TargetSampleRate;
    public int OutputChannels => 1;

    public void BeginCase()
        => Interlocked.Exchange(ref _release, _holdPlayback ? new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously) : CompletedRelease());

    public void ReleaseCase() => Volatile.Read(ref _release).TrySetResult();

    public IReadOnlyList<TtsVoice> ListVoices() => [new TtsVoice { Name = "benchmark" }];

    public TtsVoice? GetDefaultVoice() => new() { Name = "benchmark" };

    public Task<TtsResult> SynthesizeAsync(string text, TtsSynthesisOptions? options = null, CancellationToken ct = default)
    {
        ct.ThrowIfCancellationRequested();
        return Task.FromResult(new TtsResult
        {
            Samples = new float[320],
            SampleRate = OutputSampleRate,
            Channels = OutputChannels,
            Voice = "benchmark",
        });
    }

    public async IAsyncEnumerable<TtsAudioChunk> SynthesizeStreamAsync(
        string text,
        TtsSynthesisOptions? options = null,
        [EnumeratorCancellation] CancellationToken ct = default)
    {
        Task release = Volatile.Read(ref _release).Task;
        await Task.Yield();
        ct.ThrowIfCancellationRequested();
        int chunkSamples = _holdPlayback ? OutputSampleRate / 5 : 320;
        yield return new TtsAudioChunk
        {
            Samples = new float[chunkSamples],
            SampleRate = OutputSampleRate,
            Channels = OutputChannels,
            IsFinal = !_holdPlayback,
            EmittedSeconds = chunkSamples / (double)OutputSampleRate,
        };
        if (_holdPlayback)
            await release.WaitAsync(ct).ConfigureAwait(false);
    }

    public void Dispose() => ReleaseCase();

    private static TaskCompletionSource CompletedRelease()
    {
        var tcs = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        tcs.SetResult();
        return tcs;
    }
}
