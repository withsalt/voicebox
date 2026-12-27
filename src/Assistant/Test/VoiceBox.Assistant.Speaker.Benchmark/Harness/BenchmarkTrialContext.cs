using System.Collections.Concurrent;
using VoiceBox.Assistant.Speaker.Benchmark.Audio;
using VoiceBox.Assistant.Speaker.Benchmark.Models;

namespace VoiceBox.Assistant.Speaker.Benchmark.Harness;

/// <summary>
/// Read-only shared static asset cache across trials. Deliberately holds ZERO mutable DSP,
/// clock, APM, DTD, or inference state so every trial executes in complete isolation regardless
/// of execution order or process count.
/// </summary>
internal sealed class BenchmarkTrialContext : IDisposable
{
    private const int SampleRate = SpeakerBenchmarkOptions.TargetSampleRate;
    private readonly ConcurrentDictionary<string, float[]> _sharedAudioCache = new(StringComparer.OrdinalIgnoreCase);

    public float[]? LoadAudio(string datasetRoot, string? relPath)
    {
        if (string.IsNullOrWhiteSpace(relPath))
            return null;

        string normalized = relPath.Replace('\\', '/');
        bool isSharedStatic = normalized.StartsWith("assets/rirs/", StringComparison.OrdinalIgnoreCase)
            || normalized.StartsWith("assets/noises/", StringComparison.OrdinalIgnoreCase)
            || normalized.StartsWith("assets/farend_tts/", StringComparison.OrdinalIgnoreCase);
        if (isSharedStatic && _sharedAudioCache.TryGetValue(normalized, out float[]? cached))
            return cached;

        string full = Path.Combine(datasetRoot, relPath);
        if (!File.Exists(full))
            return null;

        float[] samples = WaveAudioCodec.LoadMono(full, SampleRate).Samples;
        if (isSharedStatic)
            _sharedAudioCache.TryAdd(normalized, samples);
        return samples;
    }

    public static string? ResolveKwsModelDir(SpeakerBenchmarkOptions options)
    {
        if (!string.IsNullOrWhiteSpace(options.KwsModelDir))
            return Directory.Exists(options.KwsModelDir) ? options.KwsModelDir : null;

        const string defaultSherpaKws = @"E:\ML\Audio\voicebox_models\v1\kws\sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01";
        return Directory.Exists(defaultSherpaKws) ? defaultSherpaKws : null;
    }

    public void Dispose()
    {
        _sharedAudioCache.Clear();
    }
}
