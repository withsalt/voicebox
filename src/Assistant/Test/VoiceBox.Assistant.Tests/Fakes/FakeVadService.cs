using VoiceBox.Core.Services.VadService;
using VoiceBox.Core.Services.VadService.Models;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class FakeVadService : IVoiceActivityDetectService
{
    public bool Disposed { get; private set; }
    public int ResetCount { get; private set; }
    public int PredictCount { get; private set; }

    public event EventHandler<VADEventArgs>? OnSpeechEnded;
    public event EventHandler<EventArgs>? OnSpeechStarted;
    public event EventHandler<VADEventArgs>? OnSpeaking;
    public event EventHandler<VadProbabilityEventArgs>? OnProbability;

    public void Predict(ReadOnlySpan<float> audioData) => PredictCount++;

    public void EmitProbability(VadProbabilityEventArgs args) => OnProbability?.Invoke(this, args);

    public void EmitSpeechStarted() => OnSpeechStarted?.Invoke(this, EventArgs.Empty);

    public void EmitSpeaking(float[] samples) => OnSpeaking?.Invoke(this, new VADEventArgs(samples, VADEventDataType.Chunk));

    public void EmitSpeechEnded(TimeSpan duration) => OnSpeechEnded?.Invoke(this, new VADEventArgs([], VADEventDataType.End, duration));

    public void Reset() => ResetCount++;

    public void Dispose() => Disposed = true;
}
