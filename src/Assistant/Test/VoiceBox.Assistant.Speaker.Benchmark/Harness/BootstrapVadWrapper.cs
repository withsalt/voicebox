using VoiceBox.Core.Services.AudioService.Buffering;
using VoiceBox.Core.Services.VadService;
using VoiceBox.Core.Services.VadService.Models;

namespace VoiceBox.Assistant.Speaker.Benchmark.Harness;

internal sealed class BootstrapVadWrapper : IVoiceActivityDetectService
{
    private readonly IVoiceActivityDetectService _inner;
    private int _realSpeechEvents;
    private int _bootstrapArmed;
    private AudioSegment _expectedBootstrapSegment;
    private TimeSpan _bootstrapDuration = TimeSpan.FromMilliseconds(400);

    public BootstrapVadWrapper(IVoiceActivityDetectService inner)
    {
        _inner = inner ?? throw new ArgumentNullException(nameof(inner));
        _inner.OnSpeechStarted += (_, args) =>
        {
            Interlocked.Increment(ref _realSpeechEvents);
            OnSpeechStarted?.Invoke(this, args);
        };
        _inner.OnSpeaking += (_, args) => OnSpeaking?.Invoke(this, args);
        _inner.OnSpeechEnded += (_, args) => OnSpeechEnded?.Invoke(this, args);
        _inner.OnProbability += (_, args) => OnProbability?.Invoke(this, args);
    }

    public bool SawRealSpeechStart => Volatile.Read(ref _realSpeechEvents) > 0;
    public bool IsBootstrapConsumed => Volatile.Read(ref _bootstrapArmed) == 0;

    public event EventHandler<VadSpeechEventArgs>? OnSpeechStarted;
    public event EventHandler<VadSpeechEventArgs>? OnSpeaking;
    public event EventHandler<VadSpeechEventArgs>? OnSpeechEnded;
    public event EventHandler<VadProbabilityEventArgs>? OnProbability;

    public void ArmBootstrapUtterance(AudioSegment expectedSegment, TimeSpan? duration = null)
    {
        if (!expectedSegment.IsNonEmpty)
            throw new ArgumentException("Expected bootstrap segment must be non-empty.", nameof(expectedSegment));

        _expectedBootstrapSegment = expectedSegment;
        _bootstrapDuration = duration ?? TimeSpan.FromMilliseconds(400);
        Volatile.Write(ref _bootstrapArmed, 1);
    }

    public void Predict(ReadOnlySpan<float> audioData, in AudioSegment segment)
    {
        if (segment.IsNonEmpty &&
            Volatile.Read(ref _bootstrapArmed) == 1 &&
            segment == _expectedBootstrapSegment &&
            Interlocked.CompareExchange(ref _bootstrapArmed, 0, 1) == 1)
        {
            OnSpeechStarted?.Invoke(this, new VadSpeechEventArgs(VadSpeechEventKind.SpeechStarted, segment, segment, TimeSpan.Zero));
            OnSpeaking?.Invoke(this, new VadSpeechEventArgs(VadSpeechEventKind.Speaking, segment, segment, TimeSpan.Zero));
            OnSpeechEnded?.Invoke(this, new VadSpeechEventArgs(VadSpeechEventKind.SpeechEnded, segment, AudioSegment.Empty, _bootstrapDuration));
            return;
        }

        _inner.Predict(audioData, in segment);
    }

    public void Reset()
    {
        // Do not wipe _realSpeechEvents: pipeline/barge-in resets during a trial must not erase
        // real speech detections already observed for SawRealSpeechStart telemetry.
        Volatile.Write(ref _bootstrapArmed, 0);
        _expectedBootstrapSegment = AudioSegment.Empty;
        _inner.Reset();
    }

    public void Dispose() => _inner.Dispose();
}
