using Microsoft.Extensions.Options;
using VoiceBox.AEC.DFSMN.Internal;
using VoiceBox.AEC.DFSMN.Models;
using VoiceBox.Core.Services.AcousticProcessing;
using VoiceBox.Core.Services.AECService;
using VoiceBox.Core.Services.AudioService.Buffering;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.VadService;
using VoiceBox.Core.Services.VadService.Models;

namespace VoiceBox.AEC.DFSMN;

/// <summary>
/// Combined DFSMN AEC + near-end VAD service. One model invocation per ready hop produces
/// both the AEC spectral mask and the near-end VAD probability, emitting timeline coordinates
/// gated strictly to audio delivered to <see cref="Predict"/>.
/// </summary>
public sealed class DfsmnAecVadService : IAcousticEchoCancellationService, IAcousticProcessingMetricsSource, IVoiceActivityDetectService, IDfsmnPipelineObserver
{
    private readonly record struct HopDispatch(
        bool HasProbability,
        NearendVadProbabilityObservation Probability,
        int NotificationStart,
        int NotificationCount);

    private readonly object _lock = new();
    private readonly DfsmnAecVadOptions _options;
    private readonly DfsmnAecPipeline _pipeline;
    private readonly DfsmnVadObservationQueue _observations;
    private readonly NearendVadStateMachine _vadStateMachine;
    private readonly List<NearendVadNotification> _notifications = [];
    private readonly List<HopDispatch> _dispatches = [];

    private bool _hasPredictTimeline;
    private long _predictEpoch;
    private long _predictStartSample;
    private long _predictExpectedNextSample;

    private long _resetVersion;
    private int _disposedFlag;

    public DfsmnAecVadService(IOptions<DfsmnAecVadOptions> options)
    {
        ArgumentNullException.ThrowIfNull(options);
        _options = options.Value ?? throw new ArgumentException("DFSMN AEC+VAD options value cannot be null.", nameof(options));
        _options.Validate();

        _pipeline = new DfsmnAecPipeline(_options, maskRunner: null, mvn: null, requireVadOutput: true);
        _observations = CreateObservationQueue(_options, _pipeline.HopLength);
        _vadStateMachine = new NearendVadStateMachine(_options.Vad, _pipeline.HopLength, (int)_options.SampleRate);
    }

    internal DfsmnAecVadService(IOptions<DfsmnAecVadOptions> options, IDfsmnMaskRunner runner, MvnTransform mvn)
    {
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(runner);
        ArgumentNullException.ThrowIfNull(mvn);

        _options = options.Value ?? throw new ArgumentException("DFSMN AEC+VAD options value cannot be null.", nameof(options));
        _options.Validate();

        _pipeline = new DfsmnAecPipeline(_options, runner, mvn, requireVadOutput: true);
        _observations = CreateObservationQueue(_options, _pipeline.HopLength);
        _vadStateMachine = new NearendVadStateMachine(_options.Vad, _pipeline.HopLength, (int)_options.SampleRate);
    }

    public event EventHandler<VadSpeechEventArgs>? OnSpeechStarted;
    public event EventHandler<VadSpeechEventArgs>? OnSpeaking;
    public event EventHandler<VadSpeechEventArgs>? OnSpeechEnded;
    public event EventHandler<VadProbabilityEventArgs>? OnProbability;

    public int FrameSize => _pipeline.HopLength;

    public int DelaySamples => _pipeline.DelaySamples;

    bool IDfsmnPipelineObserver.ShouldObserveHops => HasVadSubscribers();

    public void Process(Span<float> capture, ReadOnlySpan<float> render, uint channels, uint sampleRate, in CaptureRange captureRange)
    {
        lock (_lock)
        {
            if (_disposedFlag != 0)
                return;

            _pipeline.Process(capture, render, channels, sampleRate, in captureRange, observer: this);
        }
    }

    public void Predict(ReadOnlySpan<float> audioData, in AudioSegment segment)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposedFlag) != 0, nameof(DfsmnAecVadService));

        if (audioData.IsEmpty)
        {
            if (segment != default && (!segment.IsValid || segment.Length != 0))
                throw new ArgumentException($"Segment ({segment}) must be empty when audioData is empty.", nameof(segment));
            return;
        }

        if (!segment.IsNonEmpty || segment.Length != audioData.Length)
            throw new ArgumentException($"Segment ({segment}) must be valid and match audioData length ({audioData.Length}).", nameof(segment));

        HopDispatch[]? dispatches = null;
        NearendVadNotification[]? notifications = null;
        long resetVersion;

        lock (_lock)
        {
            ObjectDisposedException.ThrowIf(_disposedFlag != 0, nameof(DfsmnAecVadService));

            bool hasProbabilitySubscribers = OnProbability is not null;
            bool hasSpeechSubscribers = HasSpeechSubscribers();
            if (!hasProbabilitySubscribers && !hasSpeechSubscribers)
            {
                if (_hasPredictTimeline || _observations.Count > 0)
                    ResetVadLocked();
                return;
            }

            if (_hasPredictTimeline && (segment.StreamEpoch != _predictEpoch || segment.StartSample != _predictExpectedNextSample))
            {
                throw new InvalidOperationException(
                    $"DFSMN VAD requires contiguous Predict() audio without Reset(). " +
                    $"Expected epoch={_predictEpoch}, start={_predictExpectedNextSample}; got {segment}.");
            }

            if (!_hasPredictTimeline)
            {
                _hasPredictTimeline = true;
                _predictEpoch = segment.StreamEpoch;
                _predictStartSample = segment.StartSample;
            }

            _predictExpectedNextSample = segment.EndSampleExclusive;
            resetVersion = _resetVersion;
            _notifications.Clear();
            _dispatches.Clear();

            while (_observations.TryPeek(out _, out AudioSegment obsSegment, out _))
            {
                if (obsSegment.StreamEpoch < segment.StreamEpoch)
                {
                    _observations.TryDequeue(out _, out _, out _);
                    continue;
                }

                if (obsSegment.StreamEpoch > segment.StreamEpoch)
                    break;

                // Discard observations produced before the current Predict window started (e.g., while suppressed
                // or gated closed) so suppressed/overrun audio never bursts out on resumption.
                if (obsSegment.StartSample < _predictStartSample)
                {
                    _observations.TryDequeue(out _, out _, out _);
                    continue;
                }

                // Gate dequeue by segment.EndSampleExclusive so observations produced ahead of
                // _outputFifo / DNR latency never emit future coordinates before audio reaches AudioBuffer.
                if (obsSegment.EndSampleExclusive > segment.EndSampleExclusive)
                    break;

                _observations.TryDequeue(out float probability, out AudioSegment readySegment, out bool driveStateMachine);
                int notifStart = _notifications.Count;
                NearendVadProbabilityObservation observation = driveStateMachine && hasSpeechSubscribers
                    ? _vadStateMachine.ProcessHop(probability, in readySegment, _notifications)
                    : _vadStateMachine.ObserveProbabilityOnly(probability, in readySegment);
                int notifCount = _notifications.Count - notifStart;

                if (hasProbabilitySubscribers || notifCount > 0)
                    _dispatches.Add(new HopDispatch(hasProbabilitySubscribers, observation, notifStart, notifCount));
            }

            if (_dispatches.Count > 0)
            {
                dispatches = _dispatches.ToArray();
                _dispatches.Clear();
                if (_notifications.Count > 0)
                {
                    notifications = _notifications.ToArray();
                    _notifications.Clear();
                }
            }
        }

        if (dispatches is null)
            return;

        // Dispatch chronologically hop-by-hop: OnProbability(hop i) before OnSpeech*(hop i).
        foreach (HopDispatch hop in dispatches)
        {
            if (Volatile.Read(ref _disposedFlag) != 0 || Volatile.Read(ref _resetVersion) != resetVersion)
                return;

            if (hop.HasProbability)
            {
                NearendVadProbabilityObservation probability = hop.Probability;
                RaiseProbability(in probability);
            }

            if (notifications is null || hop.NotificationCount == 0)
                continue;

            int end = hop.NotificationStart + hop.NotificationCount;
            for (int i = hop.NotificationStart; i < end; i++)
            {
                if (Volatile.Read(ref _disposedFlag) != 0 || Volatile.Read(ref _resetVersion) != resetVersion)
                    return;
                RaiseVadNotification(in notifications[i]);
            }
        }
    }

    void IAcousticEchoCancellationService.Reset() => ResetAecAndVad();

    void IVoiceActivityDetectService.Reset() => ResetVad();

    void IDfsmnPipelineObserver.OnTimelineReset() => ResetVadLocked();

    void IDfsmnPipelineObserver.OnHopProcessed(float vadProbability, in AudioSegment hopSegment)
        => _observations.Enqueue(vadProbability, in hopSegment, driveStateMachine: HasSpeechSubscribers());

    public bool TryGetLatestMetrics(out AcousticProcessingMetrics metrics)
    {
        lock (_lock)
        {
            if (_disposedFlag != 0)
            {
                metrics = default;
                return false;
            }

            metrics = _pipeline.Metrics;
            return metrics.TimestampTicks != 0;
        }
    }

    public void ResetAecAndVad()
    {
        lock (_lock)
        {
            if (_disposedFlag != 0)
                return;
            _pipeline.Reset();
            ResetVadLocked();
        }
    }

    public void ResetVad()
    {
        lock (_lock)
        {
            ObjectDisposedException.ThrowIf(_disposedFlag != 0, nameof(DfsmnAecVadService));
            ResetVadLocked();
        }
    }

    public void Dispose()
    {
        lock (_lock)
        {
            if (_disposedFlag != 0)
                return;
            Volatile.Write(ref _disposedFlag, 1);
            Volatile.Write(ref _resetVersion, _resetVersion + 1);
            _pipeline.Dispose();
            _observations.Clear();
            _notifications.Clear();
            _dispatches.Clear();
            _vadStateMachine.Reset();
        }
    }

    private static DfsmnVadObservationQueue CreateObservationQueue(DfsmnAecVadOptions options, int hopLength)
    {
        int preSpeechHops = (int)Math.Ceiling(options.Vad.PreSpeechPaddingMs / (1000.0 * hopLength / options.SampleRate));
        int capacity = Math.Max(
            128,
            Math.Max(options.Vad.MaxSpeechHops, options.Vad.MinSpeechHops + options.Vad.MinSilenceHops) +
            options.Vad.MinSilenceHops +
            options.Vad.PadStartHops +
            preSpeechHops +
            options.Vad.SmoothWindowHops +
            16);
        return new DfsmnVadObservationQueue(capacity);
    }

    private bool HasVadSubscribers() => _options.Vad.Enabled && (HasSpeechSubscribers() || OnProbability is not null);

    private bool HasSpeechSubscribers() => OnSpeechStarted is not null || OnSpeaking is not null || OnSpeechEnded is not null;

    private void RaiseVadNotification(in NearendVadNotification notification)
    {
        var args = new VadSpeechEventArgs(notification.Kind, notification.SpeechSegment, notification.ChunkSegment, notification.Duration);
        switch (notification.Kind)
        {
            case VadSpeechEventKind.SpeechStarted:
                OnSpeechStarted?.Invoke(this, args);
                break;
            case VadSpeechEventKind.Speaking:
                OnSpeaking?.Invoke(this, args);
                break;
            case VadSpeechEventKind.SpeechEnded:
                OnSpeechEnded?.Invoke(this, args);
                break;
        }
    }

    private void RaiseProbability(in NearendVadProbabilityObservation observation)
    {
        EventHandler<VadProbabilityEventArgs>? handler = OnProbability;
        if (handler is null)
            return;

        double hopMs = 1000.0 * _pipeline.HopLength / _options.SampleRate;
        var timestamp = TimeSpan.FromMilliseconds((observation.HopIndex - 1) * hopMs);
        var frameDuration = TimeSpan.FromMilliseconds(hopMs);
        handler.Invoke(this, new VadProbabilityEventArgs(
            observation.Probability,
            observation.SmoothedProbability,
            observation.IsSpeech,
            observation.HopIndex,
            timestamp,
            frameDuration,
            observation.Segment));
    }

    private void ResetVadLocked()
    {
        Volatile.Write(ref _resetVersion, _resetVersion + 1);
        _hasPredictTimeline = false;
        _predictEpoch = 0;
        _predictStartSample = 0;
        _predictExpectedNextSample = 0;
        _observations.Clear();
        _notifications.Clear();
        _dispatches.Clear();
        _vadStateMachine.Reset();
    }
}
