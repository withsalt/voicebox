using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.AudioService;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class FakeAudioRecordService : IAudioRecordService
{
    private readonly Lock _emitLock = new();
    private long _emittedSamples;

    public AudioOptionsBase Options { get; } = new TestAudioOptions();
    public bool IsRecording { get; private set; }
    public AudioServiceState State => IsRecording ? AudioServiceState.Active : AudioServiceState.Idle;
    public int StartCount { get; private set; }
    public int StopCount { get; private set; }
    public bool ThrowOnStart { get; set; }
    public TaskCompletionSource? StartGate { get; set; }
    public TaskCompletionSource? StartEntered { get; set; }
    public bool Disposed { get; private set; }

    public event Action<ReadOnlySpan<float>>? AudioCaptured;
    public bool HasSubscribers => AudioCaptured is not null;
    public event EventHandler<AudioErrorEventArgs>? ErrorOccurred { add { } remove { } }
    public event EventHandler<AudioXrunEventArgs>? XrunOccurred { add { } remove { } }

    public IReadOnlyList<AudioDevice> ListAudioDevices(AudioDeviceType? deviceType = null, bool includeAllBackends = false) => [];
    public int GetDefaultInputDevice() => 0;

    public async Task StartRecordingAsync(int deviceIndex = -1, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        StartEntered?.TrySetResult();
        if (StartGate is { } gate)
            await gate.Task.WaitAsync(cancellationToken).ConfigureAwait(false);
        if (ThrowOnStart)
            throw new InvalidOperationException("Simulated record start failure.");
        IsRecording = true;
        StartCount++;
    }

    public Task StopRecordingAsync(CancellationToken cancellationToken = default)
    {
        IsRecording = false;
        StopCount++;
        return Task.CompletedTask;
    }

    public Task SwitchDeviceAsync(int deviceIndex, CancellationToken cancellationToken = default) => Task.CompletedTask;

    public AudioSegment EmitData(ReadOnlySpan<float> samples)
    {
        if (samples.IsEmpty)
            return AudioSegment.Empty;

        lock (_emitLock)
        {
            Action<ReadOnlySpan<float>>? handler = AudioCaptured;
            if (handler is null)
                return AudioSegment.Empty;

            if (!IsRecording)
            {
                handler.Invoke(samples);
                return AudioSegment.Empty;
            }

            long start = _emittedSamples;
            long end = checked(start + samples.Length);
            _emittedSamples = end;
            handler.Invoke(samples);
            return new AudioSegment(1, start, end);
        }
    }

    public void Dispose() => Disposed = true;
}
