using System.Collections.Concurrent;
using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.APM.WebRtc;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Contracts;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Controllers;
using VoiceBox.Assistant.Speaker.Benchmark.Audio;
using VoiceBox.Assistant.Speaker.Benchmark.Models;

namespace VoiceBox.Assistant.Speaker.Benchmark.Harness;

internal sealed class BenchmarkTrialContext : IDisposable
{
    private const int SampleRate = SpeakerBenchmarkOptions.TargetSampleRate;

    private readonly ConcurrentDictionary<string, float[]> _sharedAudioCache = new(StringComparer.OrdinalIgnoreCase);
    private IPlaybackBargeInDetector? _bargeInDetector;
    private bool _detectorSpeakerCondConfigured;
    private bool _detectorLinearAecConfigured;
    private bool _disposed;

    public BenchmarkTrialContext()
    {
        Clock = new BenchmarkVirtualClock();
        Apm = SpeakerProfileEnrollmentRunner.CreateProductionApm();
        ClockedAec = new ClockedAecServiceAdapter(Apm, Apm, Clock);
    }

    public BenchmarkVirtualClock Clock { get; }

    public WebRtcApmService Apm { get; }

    public ClockedAecServiceAdapter ClockedAec { get; }

    public IPlaybackBargeInDetector GetOrCreateBargeInDetector(VoiceAssistantBargeInOptions bargeInOptions, bool enableLinearAecForSpeaker)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        bool wantCond = bargeInOptions.EnableSpeakerConditioning;
        if (_bargeInDetector is not null
            && _detectorSpeakerCondConfigured == wantCond
            && _detectorLinearAecConfigured == enableLinearAecForSpeaker)
        {
            _bargeInDetector.ResetStream();
            _bargeInDetector.ResetDecisionState();
            _bargeInDetector.ResetSpeakerState();
            _bargeInDetector.ClearSpeakerEmbedding();
            return _bargeInDetector;
        }

        _bargeInDetector?.Dispose();
        var factory = new RenderAwarePlaybackBargeInDetectorFactory(
            bargeInOptions,
            new WebRtcAec3DelayEstimatorFactory(),
            NullLogger.Instance,
            Clock,
            enableLinearAecForSpeaker: enableLinearAecForSpeaker);
        _bargeInDetector = factory.Create();
        _detectorSpeakerCondConfigured = wantCond;
        _detectorLinearAecConfigured = enableLinearAecForSpeaker;
        return _bargeInDetector;
    }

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

    public void Dispose()
    {
        if (_disposed)
            return;
        _disposed = true;
        _bargeInDetector?.Dispose();
        _bargeInDetector = null;
        ClockedAec.Dispose();
        Apm.Dispose();
        _sharedAudioCache.Clear();
    }
}
