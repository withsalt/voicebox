using VoiceBox.Core.Services.AudioService.Buffering;
using VoiceBox.Core.Services.VadService.Models;

namespace VoiceBox.Core.Services.VadService;

public interface IVoiceActivityDetectService : IDisposable
{
    event EventHandler<VadSpeechEventArgs>? OnSpeechStarted;

    event EventHandler<VadSpeechEventArgs>? OnSpeaking;

    event EventHandler<VadSpeechEventArgs>? OnSpeechEnded;

    event EventHandler<VadProbabilityEventArgs>? OnProbability;

    void Predict(ReadOnlySpan<float> audioData, in AudioSegment segment);

    void Reset();
}
