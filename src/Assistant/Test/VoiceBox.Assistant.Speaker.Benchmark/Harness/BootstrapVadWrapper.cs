using VoiceBox.Assistant.Speaker.Benchmark.Models;
using VoiceBox.Core.Services.VadService;
using VoiceBox.Core.Services.VadService.Models;

namespace VoiceBox.Assistant.Speaker.Benchmark.Harness;

internal sealed class BootstrapVadWrapper : IVoiceActivityDetectService
{
    private readonly IVoiceActivityDetectService _inner;
    private int _realSpeechEvents;

    public BootstrapVadWrapper(IVoiceActivityDetectService inner)
    {
        _inner = inner ?? throw new ArgumentNullException(nameof(inner));
        _inner.OnSpeechStarted += (_, args) =>
        {
            Interlocked.Increment(ref _realSpeechEvents);
            OnSpeechStarted?.Invoke(this, args);
        };
        _inner.OnSpeaking += (_, args) => OnSpeaking?.Invoke(this, args);
        _inner.OnSpeechEnded += (_, args) => OnSpeechEnded?.Invoke(this, args);
        _inner.OnProbability += (_, args) => OnProbability?.Invoke(this, args);
    }

    public bool SawRealSpeechStart => Volatile.Read(ref _realSpeechEvents) > 0;

    public event EventHandler<EventArgs>? OnSpeechStarted;
    public event EventHandler<VADEventArgs>? OnSpeaking;
    public event EventHandler<VADEventArgs>? OnSpeechEnded;
    public event EventHandler<VadProbabilityEventArgs>? OnProbability;

    public void Predict(ReadOnlySpan<float> audioData) => _inner.Predict(audioData);

    public void Reset()
    {
        Interlocked.Exchange(ref _realSpeechEvents, 0);
        _inner.Reset();
    }

    public void EmitBootstrapUtterance()
    {
        var audio = new float[SpeakerBenchmarkOptions.TargetSampleRate * 400 / 1000];
        Array.Fill(audio, 0.1f);
        OnSpeechStarted?.Invoke(this, EventArgs.Empty);
        OnSpeaking?.Invoke(this, new VADEventArgs(audio, VADEventDataType.Chunk));
        OnSpeechEnded?.Invoke(this, new VADEventArgs([], VADEventDataType.End, TimeSpan.FromMilliseconds(400)));
    }

    public void Dispose() => _inner.Dispose();
}
