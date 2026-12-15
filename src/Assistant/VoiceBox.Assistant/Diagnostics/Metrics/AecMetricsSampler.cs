using Microsoft.Extensions.Logging;
using VoiceBox.Core.Services.AcousticProcessing;

namespace VoiceBox.Assistant.Diagnostics.Metrics;

/// <summary>
/// Throttled reader for the optional acoustic diagnostics source. Keeps only the latest
/// immutable provider snapshot and is sampled exclusively on the render-reference clock domain.
/// </summary>
internal sealed class AecMetricsSampler
{
    private const int SampleIntervalMs = 20;
    private static readonly TimeSpan SampleInterval = TimeSpan.FromMilliseconds(SampleIntervalMs);

    private readonly IAcousticProcessingMetricsSource? _source;
    private readonly TimeProvider _timeProvider;
    private readonly ILogger _logger;
    private readonly object _lock = new();
    private long _lastSampleTicks;
    private int _hasSampled;
    private AcousticProcessingMetrics _latest;
    private bool _hasLatest;

    public AecMetricsSampler(IAcousticProcessingMetricsSource? source, ILogger logger, TimeProvider? timeProvider = null)
    {
        _source = source;
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
        _timeProvider = timeProvider ?? TimeProvider.System;
    }

    public void SampleIfDue(long observationTimestampTicks = 0)
    {
        IAcousticProcessingMetricsSource? source = _source;
        if (source is null)
            return;

        long now = observationTimestampTicks > 0 ? observationTimestampTicks : _timeProvider.GetTimestamp();
        long last = Volatile.Read(ref _lastSampleTicks);
        if (Volatile.Read(ref _hasSampled) != 0 && _timeProvider.GetElapsedTime(last, now) < SampleInterval)
            return;
        if (Interlocked.CompareExchange(ref _lastSampleTicks, now, last) != last)
            return;
        Volatile.Write(ref _hasSampled, 1);

        try
        {
            if (source.TryGetLatestMetrics(out AcousticProcessingMetrics metrics))
                StoreLatest(metrics, now);
        }
        catch (Exception ex)
        {
            _logger.LogDebug(ex, "读取 AEC 统计失败, 已跳过本次采样。");
        }
    }

    public bool TryGetLatest(out AcousticProcessingMetrics metrics)
    {
        if (_source is null)
        {
            metrics = default;
            return false;
        }

        lock (_lock)
        {
            metrics = _latest;
            return _hasLatest;
        }
    }

    public void Reset()
    {
        if (_source is null)
            return;

        Volatile.Write(ref _lastSampleTicks, 0);
        Volatile.Write(ref _hasSampled, 0);
        lock (_lock)
        {
            _latest = default;
            _hasLatest = false;
        }
    }

    private void StoreLatest(AcousticProcessingMetrics metrics, long observationTimestampTicks)
    {
        if (metrics.TimestampTicks <= 0)
            metrics = metrics with { TimestampTicks = observationTimestampTicks };

        lock (_lock)
        {
            _latest = metrics;
            _hasLatest = true;
        }
    }
}
