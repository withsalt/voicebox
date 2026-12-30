using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.VadService;
using VoiceBox.Core.Services.VadService.Models;

namespace VoiceBox.Assistant.Speaker.Benchmark.Harness;

internal sealed class BootstrapVadWrapper : IVoiceActivityDetectionService
{
    private readonly IVoiceActivityDetectionService _inner;
    private int _realSpeechEvents;
    private int _bootstrapArmed;
    private AudioSegment _expectedBootstrapSegment;
    private TimeSpan _bootstrapDuration = TimeSpan.FromMilliseconds(400);

    public BootstrapVadWrapper(IVoiceActivityDetectionService inner)
    {
        _inner = inner ?? throw new ArgumentNullException(nameof(inner));
        _inner.SpeechStarted += (_, args) =>
        {
            Interlocked.Increment(ref _realSpeechEvents);
            SpeechStarted?.Invoke(this, args);
        };
        _inner.Speaking += (_, args) => Speaking?.Invoke(this, args);
        _inner.SpeechEnded += (_, args) => SpeechEnded?.Invoke(this, args);
        _inner.ProbabilityUpdated += (_, args) => ProbabilityUpdated?.Invoke(this, args);
    }

    public bool SawRealSpeechStart => Volatile.Read(ref _realSpeechEvents) > 0;
    public bool IsBootstrapConsumed => Volatile.Read(ref _bootstrapArmed) == 0;

    public event EventHandler<VadSpeechEventArgs>? SpeechStarted;
    public event EventHandler<VadSpeechEventArgs>? Speaking;
    public event EventHandler<VadSpeechEventArgs>? SpeechEnded;
    public event EventHandler<VadProbabilityEventArgs>? ProbabilityUpdated;

    public void ArmBootstrapUtterance(AudioSegment expectedSegment, TimeSpan? duration = null)
    {
        if (!expectedSegment.IsNonEmpty)
            throw new ArgumentException("Expected bootstrap segment must be non-empty.", nameof(expectedSegment));

        _expectedBootstrapSegment = expectedSegment;
        _bootstrapDuration = duration ?? TimeSpan.FromMilliseconds(400);
        Volatile.Write(ref _bootstrapArmed, 1);
    }

    public void FeedAudio(ReadOnlySpan<float> samples, in AudioSegment segment)
    {
        if (segment.IsNonEmpty &&
            Volatile.Read(ref _bootstrapArmed) == 1 &&
            segment == _expectedBootstrapSegment &&
            Interlocked.CompareExchange(ref _bootstrapArmed, 0, 1) == 1)
        {
            SpeechStarted?.Invoke(this, new VadSpeechEventArgs(VadSpeechEventKind.SpeechStarted, segment, segment, TimeSpan.Zero));
            Speaking?.Invoke(this, new VadSpeechEventArgs(VadSpeechEventKind.Speaking, segment, segment, TimeSpan.Zero));
            SpeechEnded?.Invoke(this, new VadSpeechEventArgs(VadSpeechEventKind.SpeechEnded, segment, AudioSegment.Empty, _bootstrapDuration));
            return;
        }

        _inner.FeedAudio(samples, in segment);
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
