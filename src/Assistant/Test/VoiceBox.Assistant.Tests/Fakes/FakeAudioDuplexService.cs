using VoiceBox.Core.Services.AudioService;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class FakeAudioDuplexService : IAudioDuplexService
{
    public AudioOptionsBase Options { get; } = new TestAudioOptions();
    public bool IsRecording { get; private set; }
    public bool IsPlaying { get; private set; }
    public int CurrentQueueSize => 0;
    public AudioServiceState State => IsRecording ? AudioServiceState.Active : AudioServiceState.Idle;
    public bool EnableAec { get; set; } = true;
    public bool EnableDnr { get; set; }
    public bool EnableHighPassFilter { get; set; }

    public event Action<ReadOnlySpan<float>>? OnDataAvailable { add { } remove { } }
    public event EventHandler<AudioErrorEventArgs>? OnError { add { } remove { } }
    public event EventHandler<AudioXrunEventArgs>? OnXrun { add { } remove { } }
    public event EventHandler? OnPlaybackCompleted { add { } remove { } }
    public event EventHandler<AudioQueueOverflowEventArgs>? OnQueueOverflow { add { } remove { } }
    public event DuplexAudioFrameHandler? OnDuplexAudioFrame;
    public event ProcessedCaptureFrameHandler? OnProcessedCaptureFrame;

    public void EmitDuplexFrame(in DuplexAudioFrame frame) => OnDuplexAudioFrame?.Invoke(in frame);

    public void EmitProcessedCapture(float[] audio)
    {
        var range = new CaptureRange(1, 1, 1, 0, audio.Length, 1);
        var frame = new ProcessedCaptureFrame(range, 16000, 1, audio, DelaySamples: 0, HasDiscontinuity: false);
        OnProcessedCaptureFrame?.Invoke(in frame);
    }

    public IReadOnlyList<AudioDevice> ListAudioDevices(AudioDeviceType? deviceType = null, bool enumAllDevices = false) => [];
    public int GetDefaultInputDevice() => 0;
    public int GetDefaultOutputDevice() => 0;
    public Task StartRecordingAsync(int deviceIndex = -1, CancellationToken cancellationToken = default) => Task.CompletedTask;
    public Task StopRecordingAsync(CancellationToken cancellationToken = default) => Task.CompletedTask;
    public Task StartPlayingAsync(int deviceIndex = -1, CancellationToken cancellationToken = default) => Task.CompletedTask;
    public Task StopPlayingAsync(CancellationToken cancellationToken = default) => Task.CompletedTask;
    public Task SwitchDeviceAsync(int deviceIndex, CancellationToken cancellationToken = default) => Task.CompletedTask;
    public void ClearQueue() { }
    public bool TryEnqueue(ReadOnlySpan<float> data, out int droppedSamples) { droppedSamples = 0; return true; }
    public Task StartAsync(int inputDeviceIndex = -1, int outputDeviceIndex = -1, CancellationToken cancellationToken = default) { IsRecording = true; return Task.CompletedTask; }
    public Task StopAsync(CancellationToken cancellationToken = default) { IsRecording = false; IsPlaying = false; return Task.CompletedTask; }
    public void Dispose() { }
}
