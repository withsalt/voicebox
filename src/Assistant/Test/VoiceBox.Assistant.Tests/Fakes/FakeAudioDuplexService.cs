using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.AudioService;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class FakeAudioDuplexService : IAudioDuplexService
{
    private readonly Lock _emitLock = new();
    private long _sequence;
    private long _capturePosition;

    public AudioOptionsBase Options { get; } = new TestAudioOptions();
    public bool IsRecording { get; private set; }
    public bool IsPlaying { get; private set; }
    public int QueueSize => 0;
    public AudioServiceState State => IsRecording ? AudioServiceState.Active : AudioServiceState.Idle;
    public bool EnableAec { get; set; } = true;
    public bool EnableDnr { get; set; }
    public bool EnableHpf { get; set; }
    public bool ThrowOnProcessedSubscribe { get; set; }
    public bool HasProcessedSubscribers => _processedCaptureFrameReady is not null;
    public bool HasDuplexSubscribers => DuplexFrameCaptured is not null;

    private ProcessedCaptureFrameHandler? _processedCaptureFrameReady;

    public event Action<ReadOnlySpan<float>>? AudioCaptured { add { } remove { } }
    public event EventHandler<AudioErrorEventArgs>? ErrorOccurred { add { } remove { } }
    public event EventHandler<AudioXrunEventArgs>? XrunOccurred { add { } remove { } }
    public event EventHandler? PlaybackCompleted { add { } remove { } }
    public event EventHandler<AudioQueueOverflowEventArgs>? QueueOverflowed { add { } remove { } }
    public event DuplexAudioFrameHandler? DuplexFrameCaptured;
    public event ProcessedCaptureFrameHandler? ProcessedCaptureFrameReady
    {
        add
        {
            if (ThrowOnProcessedSubscribe)
                throw new InvalidOperationException("simulated processed subscribe failure");
            _processedCaptureFrameReady += value;
        }
        remove => _processedCaptureFrameReady -= value;
    }

    public void EmitDuplexFrame(in DuplexAudioFrame frame) => DuplexFrameCaptured?.Invoke(in frame);

    public AudioSegment EmitIdentityAndProcessed(float[] audio)
    {
        if (audio.Length == 0)
            return AudioSegment.Empty;

        lock (_emitLock)
        {
            long seq = ++_sequence;
            long start = _capturePosition;
            long end = checked(start + audio.Length);
            _capturePosition = end;
            var range = new CaptureRange(1, seq, seq, start, end, seq * TimeSpan.TicksPerMillisecond * 20);
            var duplexFrame = new DuplexAudioFrame(
                seq,
                range.TimestampTicks,
                Options.SampleRate,
                Options.ChannelCount,
                (uint)audio.Length,
                false,
                ReadOnlyMemory<float>.Empty,
                audio,
                audio,
                audio,
                StreamEpoch: 1,
                StartSample: start);
            DuplexFrameCaptured?.Invoke(in duplexFrame);
            var frame = new ProcessedCaptureFrame(range, Options.SampleRate, Options.ChannelCount, audio, DelaySamples: 0, HasDiscontinuity: false);
            _processedCaptureFrameReady?.Invoke(in frame);
            return AudioSegment.From(in range);
        }
    }

    public AudioSegment EmitProcessedCapture(float[] audio, bool hasDiscontinuity = false)
    {
        if (audio.Length == 0)
            return AudioSegment.Empty;

        lock (_emitLock)
        {
            ProcessedCaptureFrameHandler? handler = _processedCaptureFrameReady;
            if (handler is null)
                return AudioSegment.Empty;

            long seq = ++_sequence;
            long start = _capturePosition;
            long end = checked(start + audio.Length);
            _capturePosition = end;
            var range = new CaptureRange(1, seq, seq, start, end, seq);
            var frame = new ProcessedCaptureFrame(range, Options.SampleRate, Options.ChannelCount, audio, DelaySamples: 0, HasDiscontinuity: hasDiscontinuity);
            handler.Invoke(in frame);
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
    public void ClearQueue() { }
    public bool TryEnqueue(ReadOnlySpan<float> data, out int droppedSamples) { droppedSamples = 0; return true; }
    public Task StartAsync(int inputDeviceIndex = -1, int outputDeviceIndex = -1, CancellationToken cancellationToken = default)
    {
        IsRecording = true;
        return Task.CompletedTask;
    }
    public Task StopAsync(CancellationToken cancellationToken = default) { IsRecording = false; IsPlaying = false; return Task.CompletedTask; }
    public void Dispose() { }
}
