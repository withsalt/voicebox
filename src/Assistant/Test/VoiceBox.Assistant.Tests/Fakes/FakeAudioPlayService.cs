using VoiceBox.Core.Services.AudioService;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class FakeAudioPlayService : IAudioPlayService
{
    private int _enqueuedSamples;
    private bool _started;

    public AudioOptionsBase Options { get; } = new TestAudioOptions();
    public bool IsPlaying { get; private set; }
    public int CurrentQueueSize { get; private set; }
    public AudioServiceState State => _started ? AudioServiceState.Active : AudioServiceState.Idle;
    public int StartCount { get; private set; }
    public int StopCount { get; private set; }
    public int ClearQueueCount { get; private set; }
    public int EnqueuedSamples => Volatile.Read(ref _enqueuedSamples);
    public bool AutoCompletePlayback { get; set; } = true;
    public float Gain { get; private set; } = 1.0f;
    public bool Disposed { get; private set; }

    public event EventHandler? OnPlaybackCompleted;
    public event EventHandler<AudioQueueOverflowEventArgs>? OnQueueOverflow { add { } remove { } }
    public event EventHandler<AudioErrorEventArgs>? OnError { add { } remove { } }
    public event EventHandler<AudioXrunEventArgs>? OnXrun { add { } remove { } }

    public IReadOnlyList<AudioDevice> ListAudioDevices(AudioDeviceType? deviceType = null, bool enumAllDevices = false) => [];
    public int GetDefaultOutputDevice() => 0;

    public Task StartPlayingAsync(int deviceIndex = -1, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        _started = true;
        StartCount++;
        return Task.CompletedTask;
    }

    public Task StopPlayingAsync(CancellationToken cancellationToken = default)
    {
        _started = false;
        IsPlaying = false;
        CurrentQueueSize = 0;
        StopCount++;
        return Task.CompletedTask;
    }

    public Task SwitchDeviceAsync(int deviceIndex, CancellationToken cancellationToken = default) => Task.CompletedTask;

    public void ClearQueue()
    {
        IsPlaying = false;
        CurrentQueueSize = 0;
        ClearQueueCount++;
    }

    public bool TryEnqueue(ReadOnlySpan<float> data, out int droppedSamples)
    {
        droppedSamples = 0;
        Interlocked.Add(ref _enqueuedSamples, data.Length);
        IsPlaying = true;
        CurrentQueueSize++;
        if (AutoCompletePlayback)
        {
            CurrentQueueSize = 0;
            IsPlaying = false;
            _ = Task.Run(() => OnPlaybackCompleted?.Invoke(this, EventArgs.Empty));
        }
        return true;
    }

    public void CompletePlayback()
    {
        CurrentQueueSize = 0;
        IsPlaying = false;
        OnPlaybackCompleted?.Invoke(this, EventArgs.Empty);
    }

    public void SetPlaybackGain(float gain) => Gain = gain;

    public void Dispose() => Disposed = true;
}
