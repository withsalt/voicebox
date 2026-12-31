using VoiceBox.Assistant.Runtime.Diagnostics;
using VoiceBox.Core.Services.AecService;
using VoiceBox.Core.Services.AudioService;
using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Speaker.Benchmark.Harness;

internal sealed class BenchmarkDuplexIngress : IAudioDuplexService, ICapturePositionProvider
{
    private readonly IAcousticEchoCancellationService _aecService;
    private readonly TimeProvider _timeProvider;
    private readonly BufferedCaptureTimelineMapper _captureTimelineMapper = new();
    private readonly AudioDevice _virtualMicDevice;
    private readonly object _playbackSync = new();
    private readonly bool _holdPlayback;
    private long _streamEpoch;
    private long _sequence;
    private long _capturePosition;
    private long _measuredOriginSample;
    private long _renderStreamEpoch;
    private long _renderPosition;
    private bool _playbackHeld;
    private bool _disposed;

    public BenchmarkDuplexIngress(
        IAcousticEchoCancellationService aecService,
        TimeProvider timeProvider,
        string? captureDeviceName = null,
        uint sampleRate = 16000,
        uint channels = 1,
        bool holdPlayback = true)
    {
        _aecService = aecService ?? throw new ArgumentNullException(nameof(aecService));
        _timeProvider = timeProvider ?? throw new ArgumentNullException(nameof(timeProvider));
        _holdPlayback = holdPlayback;
        Options = new BenchmarkAudioOptions
        {
            SampleRate = sampleRate,
            ChannelCount = channels,
            SampleFormat = SampleFormat.Float32,
        };
        _virtualMicDevice = new AudioDevice(
            Id: 0,
            Name: string.IsNullOrWhiteSpace(captureDeviceName) ? SpeakerProfileEnrollmentRunner.DefaultCaptureDeviceName : captureDeviceName,
            IsDefault: true,
            MaxInputChannels: (int)channels,
            MaxOutputChannels: (int)channels,
            DefaultSampleRate: sampleRate,
            DeviceType: AudioDeviceType.Input,
            HostApi: HostApiType.WASAPI);
    }

    public AudioOptionsBase Options { get; }
    public bool IsRecording { get; private set; }
    public bool IsPlaying => Volatile.Read(ref _playbackHeld);
    public int QueueSize => Volatile.Read(ref _playbackHeld) ? 1600 : 0;
    public AudioServiceState State { get; private set; } = AudioServiceState.Idle;
    public bool EnableAec { get; set; } = true;
    public bool EnableDnr { get; set; }
    public bool EnableHpf { get; set; } = true;
    public float PlaybackGain { get; private set; } = 1f;
    public long CurrentCaptureSamplePosition => Math.Max(0, Volatile.Read(ref _capturePosition) - Volatile.Read(ref _measuredOriginSample));
    public int CaptureProcessorDelaySamples => EnableAec ? Math.Max(0, _aecService.DelaySamples) : 0;

    public event Action<ReadOnlySpan<float>>? AudioCaptured;
    public event EventHandler? PlaybackCompleted;
    public event EventHandler<AudioQueueOverflowEventArgs>? QueueOverflowed { add { } remove { } }
    public event EventHandler<AudioErrorEventArgs>? ErrorOccurred { add { } remove { } }
    public event EventHandler<AudioXrunEventArgs>? XrunOccurred { add { } remove { } }
    public event DuplexAudioFrameHandler? DuplexFrameCaptured;
    public event ProcessedCaptureFrameHandler? ProcessedCaptureFrameReady;

    public IReadOnlyList<AudioDevice> ListAudioDevices(AudioDeviceType? deviceType = null, bool includeAllBackends = false) => [_virtualMicDevice];

    public int GetDefaultInputDevice() => 0;

    public int GetDefaultOutputDevice() => 0;

    public Task StartAsync(int inputDeviceIndex = -1, int outputDeviceIndex = -1, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        cancellationToken.ThrowIfCancellationRequested();
        _aecService.Reset();
        _streamEpoch = checked(_streamEpoch + 1);
        _sequence = 0;
        _capturePosition = 0;
        _measuredOriginSample = 0;
        _renderStreamEpoch = checked(_renderStreamEpoch + 1);
        _renderPosition = 0;
        _captureTimelineMapper.Reset();
        Volatile.Write(ref _playbackHeld, false);
        PlaybackGain = 1f;
        IsRecording = true;
        State = AudioServiceState.Active;
        return Task.CompletedTask;
    }

    public Task StopAsync(CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        IsRecording = false;
        Volatile.Write(ref _playbackHeld, false);
        PlaybackGain = 1f;
        State = AudioServiceState.Idle;
        return Task.CompletedTask;
    }

    public Task StartRecordingAsync(int deviceIndex = -1, CancellationToken cancellationToken = default) => StartAsync(deviceIndex, -1, cancellationToken);
    public Task StopRecordingAsync(CancellationToken cancellationToken = default) => StopAsync(cancellationToken);
    public Task StartPlayingAsync(int deviceIndex = -1, CancellationToken cancellationToken = default) => StartAsync(-1, deviceIndex, cancellationToken);
    public Task StopPlayingAsync(CancellationToken cancellationToken = default) => StopAsync(cancellationToken);
    public Task SwitchDeviceAsync(int deviceIndex, CancellationToken cancellationToken = default) => Task.CompletedTask;

    public bool TryEnqueue(ReadOnlySpan<float> data, out int droppedSamples)
    {
        if (State != AudioServiceState.Active)
        {
            droppedSamples = data.Length;
            return false;
        }
        droppedSamples = 0;
        if (_holdPlayback)
        {
            Volatile.Write(ref _playbackHeld, true);
        }
        else
        {
            // Non-barge-in multi-turn scenes (e.g. WarmSessionSecurity) play a stub reply between turns;
            // complete playback immediately so PlaybackDrainWaiter reopens InputGate for Turn 2.
            Volatile.Write(ref _playbackHeld, false);
            PlaybackCompleted?.Invoke(this, EventArgs.Empty);
        }
        return true;
    }

    public void ClearQueue()
    {
        bool wasPlaying;
        lock (_playbackSync)
        {
            wasPlaying = _playbackHeld;
            Volatile.Write(ref _playbackHeld, false);
        }
        if (wasPlaying)
            PlaybackCompleted?.Invoke(this, EventArgs.Empty);
    }

    public void CompletePlayback() => ClearQueue();

    public void SetPlaybackGain(float gain) => PlaybackGain = Math.Clamp(gain, 0f, 1f);

    public CaptureRange PushFrame(ReadOnlySpan<float> microphone, ReadOnlySpan<float> render)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (State != AudioServiceState.Active)
            throw new InvalidOperationException("Benchmark duplex ingress is not active.");

        long renderStart = _renderPosition;
        _renderPosition = checked(_renderPosition + render.Length);
        var renderTimeline = new RenderSignalTimeline(_renderStreamEpoch, renderStart, _renderPosition, RenderTimelineStatus.Valid, HasDiscontinuity: false);

        float[] raw = microphone.ToArray();
        float[] beforeAec = raw.ToArray();
        float[] afterAec = beforeAec.ToArray();
        float[] renderCopy = render.ToArray();
        int delay = CaptureProcessorDelaySamples;
        long start = _capturePosition;
        long seq = checked(++_sequence);
        _capturePosition = checked(_capturePosition + afterAec.Length);
        long ts = _timeProvider.GetTimestamp();
        var range = new CaptureRange(_streamEpoch, seq, seq, start, _capturePosition, ts);
        if (EnableAec)
        {
            AudioSegment segment = AudioSegment.From(in range);
            _aecService.Process(afterAec, renderCopy, in segment);
        }
        BufferedCaptureOutput captureOutput = _captureTimelineMapper.Map(in range, afterAec.Length, buffered: EnableAec && delay > 0, delay, hasDiscontinuity: false);
        CaptureSignalTimeline callbackTl = CaptureSignalTimeline.FromWholeBuffer(in range, afterAec.Length);
        var timeline = new DuplexCaptureTimeline(callbackTl, callbackTl, captureOutput.Timeline);

        var duplex = new DuplexAudioFrame(
            SequenceNumber: seq,
            TimestampTicks: ts,
            SampleRate: Options.SampleRate,
            Channels: Options.ChannelCount,
            FrameCount: (uint)(afterAec.Length / Options.ChannelCount),
            CaptureProcessed: EnableAec,
            RenderReference: renderCopy,
            CaptureRaw: raw,
            CaptureBeforeAec: beforeAec,
            CaptureAfterAec: afterAec,
            StreamEpoch: _streamEpoch,
            StartSample: start,
            HasDiscontinuity: captureOutput.MappingReset,
            Timeline: timeline,
            RenderTimeline: renderTimeline,
            PlaybackGain: PlaybackGain);
        DuplexFrameCaptured?.Invoke(in duplex);

        if (!captureOutput.IsValid)
            return range;

        var processedAudio = new ReadOnlyMemory<float>(afterAec, captureOutput.BufferOffset, captureOutput.SampleCount);
        var processed = new ProcessedCaptureFrame(
            captureOutput.SourceRange,
            Options.SampleRate,
            Options.ChannelCount,
            processedAudio,
            DelaySamples: checked((int)Math.Min(int.MaxValue, Math.Max(0, range.EndSampleExclusive - captureOutput.SourceRange.EndSampleExclusive))),
            HasDiscontinuity: captureOutput.HasDiscontinuity);
        ProcessedCaptureFrameReady?.Invoke(in processed);
        AudioCaptured?.Invoke(processedAudio.Span);
        return range;
    }

    public AudioSegment PeekNextBootstrapSegment(int sampleCount)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (State != AudioServiceState.Active)
            throw new InvalidOperationException("Benchmark duplex ingress is not active.");
        if (sampleCount <= 0)
            throw new ArgumentOutOfRangeException(nameof(sampleCount), "Bootstrap frame length must be positive.");
        if (_capturePosition != 0 || _sequence != 0)
            throw new InvalidOperationException("Bootstrap frame can only be pushed before any capture frames.");

        return new AudioSegment(_streamEpoch, 0, sampleCount);
    }

    public void PushBootstrapProcessedFrame(float[] audio)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (State != AudioServiceState.Active)
            throw new InvalidOperationException("Benchmark duplex ingress is not active.");
        if (audio.Length == 0)
            throw new ArgumentException("Bootstrap frame cannot be empty.", nameof(audio));
        if (_capturePosition != 0 || _sequence != 0)
            throw new InvalidOperationException("Bootstrap frame can only be pushed before any capture frames.");

        // Keep bootstrap and measured frames on the same continuous capture epoch so measured frame 0
        // never triggers a spurious TimelineReset/CaptureDiscontinuity; CurrentCaptureSamplePosition
        // subtracts _measuredOriginSample so evaluated coordinates stay 0-based.
        long sequence = checked(++_sequence);
        long end = checked(_capturePosition + audio.Length);
        _capturePosition = end;
        Volatile.Write(ref _measuredOriginSample, end);
        var range = new CaptureRange(_streamEpoch, sequence, sequence, 0, end, _timeProvider.GetTimestamp());
        var processed = new ProcessedCaptureFrame(range, Options.SampleRate, Options.ChannelCount, audio, DelaySamples: 0, HasDiscontinuity: false);
        ProcessedCaptureFrameReady?.Invoke(in processed);
        AudioCaptured?.Invoke(audio);
    }

    public void Dispose()
    {
        if (_disposed)
            return;
        _disposed = true;
        IsRecording = false;
        Volatile.Write(ref _playbackHeld, false);
        State = AudioServiceState.Idle;
    }

    private sealed class BenchmarkAudioOptions : AudioOptionsBase
    {
    }
}
