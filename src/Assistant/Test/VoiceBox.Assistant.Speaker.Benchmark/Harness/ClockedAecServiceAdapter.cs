using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.AcousticProcessing;
using VoiceBox.Core.Services.AECService;

namespace VoiceBox.Assistant.Speaker.Benchmark.Harness;

internal sealed class ClockedAecServiceAdapter : IAcousticEchoCancellationService, IAcousticProcessingMetricsSource
{
    private readonly IAcousticEchoCancellationService _inner;
    private readonly IAcousticProcessingMetricsSource _metricsSource;
    private readonly TimeProvider _timeProvider;

    public ClockedAecServiceAdapter(IAcousticEchoCancellationService inner, IAcousticProcessingMetricsSource metricsSource, TimeProvider timeProvider)
    {
        _inner = inner ?? throw new ArgumentNullException(nameof(inner));
        _metricsSource = metricsSource ?? throw new ArgumentNullException(nameof(metricsSource));
        _timeProvider = timeProvider ?? throw new ArgumentNullException(nameof(timeProvider));
    }

    public int DelaySamples => _inner.DelaySamples;

    public void Process(Span<float> capture, ReadOnlySpan<float> render, in AudioSegment segment)
        => _inner.Process(capture, render, in segment);

    public void Reset() => _inner.Reset();

    public bool TryGetLatestMetrics(out AcousticProcessingMetrics metrics)
    {
        if (!_metricsSource.TryGetLatestMetrics(out metrics))
            return false;

        metrics = metrics with { TimestampTicks = _timeProvider.GetTimestamp() };
        return true;
    }

    public void Dispose()
    {
        // Caller owns the underlying WebRtcApmService lifetime.
    }
}
