using VoiceBox.Core.Services.AudioService;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class FakeAudioPlayService : IAudioPlayService
{
    private int _enqueuedSamples;
    private bool _started;
    private volatile bool _autoCompletePlayback = true;

    public AudioOptionsBase Options { get; } = new TestAudioOptions();
    public bool IsPlaying { get; private set; }
    public int QueueSize { get; private set; }
    public AudioServiceState State => _started ? AudioServiceState.Active : AudioServiceState.Idle;
    public int StartCount { get; private set; }
    public int StopCount { get; private set; }
    public int ClearQueueCount { get; private set; }
    public int EnqueuedSamples => Volatile.Read(ref _enqueuedSamples);
    public bool AutoCompletePlayback { get => _autoCompletePlayback; set => _autoCompletePlayback = value; }
    public float Gain { get; private set; } = 1.0f;
    public bool Disposed { get; private set; }

    public event EventHandler? PlaybackCompleted;
    public event EventHandler<AudioQueueOverflowEventArgs>? QueueOverflowed { add { } remove { } }
    public event EventHandler<AudioErrorEventArgs>? ErrorOccurred { add { } remove { } }
    public event EventHandler<AudioXrunEventArgs>? XrunOccurred { add { } remove { } }

    public IReadOnlyList<AudioDevice> ListAudioDevices(AudioDeviceType? deviceType = null, bool includeAllBackends = false) => [];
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
        QueueSize = 0;
        StopCount++;
        return Task.CompletedTask;
    }

    public Task SwitchDeviceAsync(int deviceIndex, CancellationToken cancellationToken = default) => Task.CompletedTask;

    public void ClearQueue()
    {
        IsPlaying = false;
        QueueSize = 0;
        ClearQueueCount++;
    }

    public bool TryEnqueue(ReadOnlySpan<float> data, out int droppedSamples)
    {
        droppedSamples = 0;
        Interlocked.Add(ref _enqueuedSamples, data.Length);
        IsPlaying = true;
        QueueSize++;
        if (AutoCompletePlayback)
        {
            QueueSize = 0;
            IsPlaying = false;
            _ = Task.Run(() => PlaybackCompleted?.Invoke(this, EventArgs.Empty));
        }
        return true;
    }

    public void CompletePlayback()
    {
        QueueSize = 0;
        IsPlaying = false;
        PlaybackCompleted?.Invoke(this, EventArgs.Empty);
    }

    public void SetPlaybackGain(float gain) => Gain = gain;

    public void Dispose() => Disposed = true;
}
