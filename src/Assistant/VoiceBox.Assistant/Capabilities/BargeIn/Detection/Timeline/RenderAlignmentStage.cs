using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Models;

namespace VoiceBox.Assistant.Capabilities.BargeIn.Detection.Timeline;

/// <summary>
/// Render-aware 管线延迟对齐阶段：持有外部延迟提示、精估计保持窗口以及延迟来源选择优先级。
/// </summary>
internal sealed class RenderAlignmentStage
{
    private readonly TimeProvider _timeProvider;
    private readonly TimeSpan _delayHintMaxAge;
    private readonly long _refinedEstimateHoldoverSamples;
    private RenderDelayHint? _delayHint;
    private long _lastRefinedEstimateSample = -1;
    private long _lastConsumedHintTimestampTicks;

    public RenderAlignmentStage(TimeProvider timeProvider, int delayHintMaxAgeMs, long refinedEstimateHoldoverSamples)
    {
        _timeProvider = timeProvider ?? throw new ArgumentNullException(nameof(timeProvider));
        _delayHintMaxAge = TimeSpan.FromMilliseconds(delayHintMaxAgeMs);
        _refinedEstimateHoldoverSamples = refinedEstimateHoldoverSamples;
    }

    public RenderDelayHint? DelayHint
    {
        get => _delayHint;
        set => _delayHint = value;
    }

    public long LastRefinedEstimateSample
    {
        get => _lastRefinedEstimateSample;
        set => _lastRefinedEstimateSample = value;
    }

    public void Reset()
    {
        _delayHint = null;
        _lastRefinedEstimateSample = -1;
        _lastConsumedHintTimestampTicks = 0;
    }

    public bool IsFreshDelayHint(RenderDelayHint? hint, long frameTimestampTicks)
    {
        if (hint is not { IsValid: true } value || value.TimestampTicks <= 0 || frameTimestampTicks <= 0)
            return false;

        TimeSpan elapsed = _timeProvider.GetElapsedTime(value.TimestampTicks, frameTimestampTicks);
        return elapsed >= TimeSpan.Zero && elapsed <= _delayHintMaxAge;
    }

    public bool HasRecentRefinedEstimate(long samplePosition)
        => _lastRefinedEstimateSample >= 0
            && samplePosition >= _lastRefinedEstimateSample
            && samplePosition - _lastRefinedEstimateSample <= _refinedEstimateHoldoverSamples;

    public RenderDelayEstimate SelectDelayEstimate(in RenderDelayEstimate localEstimate, long samplePosition)
    {
        if (localEstimate.HasEstimate && localEstimate.IsRefined)
            return localEstimate;
        if (HasRecentRefinedEstimate(samplePosition))
            return default;
        if (localEstimate.HasEstimate && localEstimate.IsCorrelationFallback)
            return localEstimate;
        if (_delayHint is { IsValid: true, IsStable: true } stableHint && TryConsumeHint(stableHint.TimestampTicks))
            return new RenderDelayEstimate(true, stableHint.DelayMilliseconds * 16.0, 0.85, IsRefined: true, IsExternalHint: true);
        if (localEstimate.HasEstimate)
            return localEstimate;
        if (_delayHint is { IsValid: true } hint && TryConsumeHint(hint.TimestampTicks))
            return new RenderDelayEstimate(true, hint.DelayMilliseconds * 16.0, 0.65, IsRefined: false, IsExternalHint: true);
        return localEstimate;
    }

    private bool TryConsumeHint(long timestampTicks)
    {
        if (timestampTicks <= 0 || timestampTicks == _lastConsumedHintTimestampTicks)
            return false;
        _lastConsumedHintTimestampTicks = timestampTicks;
        return true;
    }
}
