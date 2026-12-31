using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.AudioService;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class ControllableDuplexService : IAudioDuplexService
{
    private readonly Lock _lock = new();
    private long _sequence;
    private long _capturePosition;
    private int _clearQueueCount;
    private volatile bool _stoppedOrDisposed;

    public AudioOptionsBase Options { get; } = new TestAudioOptions();
    public bool IsRecording { get; private set; }
    public bool IsPlaying { get; private set; }
    public int QueueSize => 0;
    public AudioServiceState State => IsRecording ? AudioServiceState.Active : AudioServiceState.Idle;
    public bool EnableAec { get; set; } = true;
    public bool EnableDnr { get; set; }
    public bool EnableHpf { get; set; }
    public long CurrentCapturePosition { get { lock (_lock) return _capturePosition; } }
    public int ClearQueueCount => Volatile.Read(ref _clearQueueCount);
    public volatile bool HoldPlaying;
    public Action? OnTryEnqueue { get; set; }

    public event Action<ReadOnlySpan<float>>? AudioCaptured { add { } remove { } }
    public event EventHandler<AudioErrorEventArgs>? ErrorOccurred { add { } remove { } }
    public event EventHandler<AudioXrunEventArgs>? XrunOccurred { add { } remove { } }
    public event EventHandler? PlaybackCompleted;
    public event EventHandler<AudioQueueOverflowEventArgs>? QueueOverflowed { add { } remove { } }
    public event DuplexAudioFrameHandler? DuplexFrameCaptured;
    public event ProcessedCaptureFrameHandler? ProcessedCaptureFrameReady;

    public AudioSegment EmitIdentityAndProcessed(float[] samples)
    {
        lock (_lock)
        {
            long seq = ++_sequence;
            long start = _capturePosition;
            long end = checked(start + samples.Length);
            _capturePosition = end;
            var range = new CaptureRange(1, seq, seq, start, end, seq * TimeSpan.TicksPerMillisecond * 20);
            var duplexFrame = new DuplexAudioFrame(
                seq,
                range.TimestampTicks,
                Options.SampleRate,
                Options.ChannelCount,
                (uint)samples.Length,
                false,
                ReadOnlyMemory<float>.Empty,
                samples,
                samples,
                samples,
                StreamEpoch: 1,
                StartSample: start);
            DuplexFrameCaptured?.Invoke(in duplexFrame);
            var processed = new ProcessedCaptureFrame(range, Options.SampleRate, Options.ChannelCount, samples, DelaySamples: 0, HasDiscontinuity: false);
            ProcessedCaptureFrameReady?.Invoke(in processed);
            return AudioSegment.From(in range);
        }
    }

    public AudioSegment EmitDuplexAndProcessed(float[] nearEnd, float[] render)
    {
        lock (_lock)
        {
            long seq = ++_sequence;
            long start = _capturePosition;
            long end = checked(start + nearEnd.Length);
            _capturePosition = end;
            var range = new CaptureRange(1, seq, seq, start, end, seq * TimeSpan.TicksPerMillisecond * 20);
            var duplexFrame = new DuplexAudioFrame(
                seq,
                range.TimestampTicks,
                Options.SampleRate,
                Options.ChannelCount,
                (uint)nearEnd.Length,
                true,
                render,
                nearEnd,
                nearEnd,
                nearEnd,
                StreamEpoch: 1,
                StartSample: start);
            DuplexFrameCaptured?.Invoke(in duplexFrame);
            var processed = new ProcessedCaptureFrame(range, Options.SampleRate, Options.ChannelCount, nearEnd, DelaySamples: 0, HasDiscontinuity: false);
            ProcessedCaptureFrameReady?.Invoke(in processed);
            return AudioSegment.From(in range);
        }
    }

    public IReadOnlyList<AudioDevice> ListAudioDevices(AudioDeviceType? deviceType = null, bool includeAllBackends = false) => [];
    public int GetDefaultInputDevice() => 0;
    public int GetDefaultOutputDevice() => 0;
    public Task StartRecordingAsync(int deviceIndex = -1, CancellationToken cancellationToken = default) => Task.CompletedTask;
    public Task StopRecordingAsync(CancellationToken cancellationToken = default) => Task.CompletedTask;
    public Task StartPlayingAsync(int deviceIndex = -1, CancellationToken cancellationToken = default) => Task.CompletedTask;
    public Task StopPlayingAsync(CancellationToken cancellationToken = default) => Task.CompletedTask;
    public Task SwitchDeviceAsync(int deviceIndex, CancellationToken cancellationToken = default) => Task.CompletedTask;

    public void ClearQueue()
    {
        Interlocked.Increment(ref _clearQueueCount);
        lock (_lock)
            IsPlaying = false;
    }

    public bool TryEnqueue(ReadOnlySpan<float> data, out int droppedSamples)
    {
        droppedSamples = 0;
        bool shouldAutoComplete;
        lock (_lock)
        {
            IsPlaying = true;
            shouldAutoComplete = !HoldPlaying && !_stoppedOrDisposed;
        }

        OnTryEnqueue?.Invoke();

        if (shouldAutoComplete)
        {
            _ = Task.Run(() =>
            {
                lock (_lock)
                {
                    if (HoldPlaying || _stoppedOrDisposed)
                        return;
                    IsPlaying = false;
                }
                PlaybackCompleted?.Invoke(this, EventArgs.Empty);
            });
        }

        return true;
    }

    public void CompletePlayback()
    {
        lock (_lock)
        {
            if (_stoppedOrDisposed)
                return;
            IsPlaying = false;
        }
        PlaybackCompleted?.Invoke(this, EventArgs.Empty);
    }

    public Task StartAsync(int inputDeviceIndex = -1, int outputDeviceIndex = -1, CancellationToken cancellationToken = default)
    {
        lock (_lock)
        {
            _stoppedOrDisposed = false;
            IsRecording = true;
        }
        return Task.CompletedTask;
    }

    public Task StopAsync(CancellationToken cancellationToken = default)
    {
        lock (_lock)
        {
            _stoppedOrDisposed = true;
            IsRecording = false;
            IsPlaying = false;
        }
        return Task.CompletedTask;
    }

    public void Dispose()
    {
        lock (_lock)
        {
            _stoppedOrDisposed = true;
            IsRecording = false;
            IsPlaying = false;
        }
    }
}
