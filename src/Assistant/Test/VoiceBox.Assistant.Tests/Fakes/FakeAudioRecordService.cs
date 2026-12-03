using VoiceBox.Core.Services.AudioService;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class FakeAudioRecordService : IAudioRecordService
{
    public AudioOptionsBase Options { get; } = new TestAudioOptions();
    public bool IsRecording { get; private set; }
    public AudioServiceState State => IsRecording ? AudioServiceState.Active : AudioServiceState.Idle;
    public int StartCount { get; private set; }
    public int StopCount { get; private set; }
    public bool Disposed { get; private set; }

    public event Action<ReadOnlySpan<float>>? OnDataAvailable;
    public event EventHandler<AudioErrorEventArgs>? OnError { add { } remove { } }
    public event EventHandler<AudioXrunEventArgs>? OnXrun { add { } remove { } }

    public IReadOnlyList<AudioDevice> ListAudioDevices(AudioDeviceType? deviceType = null, bool enumAllDevices = false) => [];
    public int GetDefaultInputDevice() => 0;

    public Task StartRecordingAsync(int deviceIndex = -1, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        IsRecording = true;
        StartCount++;
        return Task.CompletedTask;
    }

    public Task StopRecordingAsync(CancellationToken cancellationToken = default)
    {
        IsRecording = false;
        StopCount++;
        return Task.CompletedTask;
    }

    public Task SwitchDeviceAsync(int deviceIndex, CancellationToken cancellationToken = default) => Task.CompletedTask;

    public void EmitData(ReadOnlySpan<float> samples) => OnDataAvailable?.Invoke(samples);

    public void Dispose() => Disposed = true;
}
