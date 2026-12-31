using System.Runtime.CompilerServices;
using VoiceBox.Core.Services.TtsService;
using VoiceBox.Core.Services.TtsService.Models;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class FakeTtsService : IStreamingTtsService
{
    private readonly Lock _sync = new();
    private readonly List<string> _synthesizedSentences = [];
    private readonly List<TtsSynthesisOptions?> _synthesizedOptions = [];

    public int OutputSampleRate { get; set; } = 16000;

    public int OutputChannels { get; set; } = 1;

    public int ChunkSampleCount { get; set; } = 640;

    public bool FailAfterFirstChunk { get; set; }

    public IReadOnlyList<TtsAudioChunk>? ScriptedChunks { get; set; }

    public bool Disposed { get; private set; }

    public IReadOnlyList<string> SynthesizedSentences
    {
        get { lock (_sync) return [.. _synthesizedSentences]; }
    }

    public IReadOnlyList<TtsSynthesisOptions?> SynthesizedOptions
    {
        get { lock (_sync) return [.. _synthesizedOptions]; }
    }

    public IReadOnlyList<TtsVoice> ListVoices() => [new TtsVoice { Name = "test" }];

    public TtsVoice? GetDefaultVoice() => new TtsVoice { Name = "test" };

    public Task<TtsResult> SynthesizeAsync(string text, TtsSynthesisOptions? options = null, CancellationToken ct = default)
        => Task.FromResult(new TtsResult
        {
            Samples = new float[ChunkSampleCount],
            SampleRate = OutputSampleRate,
            Channels = OutputChannels,
            Voice = options?.Voice ?? "default",
        });

    public async IAsyncEnumerable<TtsAudioChunk> SynthesizeStreamAsync(
        string text,
        TtsSynthesisOptions? options = null,
        [EnumeratorCancellation] CancellationToken ct = default)
    {
        lock (_sync)
        {
            _synthesizedSentences.Add(text);
            _synthesizedOptions.Add(options);
        }

        await Task.Yield();
        ct.ThrowIfCancellationRequested();

        if (ScriptedChunks is { Count: > 0 } scripted)
        {
            for (int i = 0; i < scripted.Count; i++)
            {
                ct.ThrowIfCancellationRequested();
                yield return scripted[i];
            }

            if (FailAfterFirstChunk)
                throw new InvalidOperationException("simulated TTS stream fault");
            yield break;
        }

        var samples = new float[ChunkSampleCount];
        for (int i = 0; i < samples.Length; i++)
            samples[i] = (i % 64) * 0.01f;

        yield return new TtsAudioChunk
        {
            Samples = samples,
            SampleRate = OutputSampleRate,
            Channels = OutputChannels,
            IsFinal = !FailAfterFirstChunk,
            EmittedSeconds = OutputSampleRate > 0 ? (double)ChunkSampleCount / (OutputSampleRate * Math.Max(1, OutputChannels)) : 0.0,
        };

        if (FailAfterFirstChunk)
            throw new InvalidOperationException("simulated TTS stream fault");
    }

    public void Dispose() => Disposed = true;
}
