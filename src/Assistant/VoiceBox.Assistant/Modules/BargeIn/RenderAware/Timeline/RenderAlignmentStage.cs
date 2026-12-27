using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Models;

namespace VoiceBox.Assistant.Modules.BargeIn.RenderAware.Timeline;

/// <summary>
/// Alignment stage of the render-aware pipeline. Owns the external delay hint, refined
/// estimate holdover window, and priority order for selecting the authoritative delay estimate.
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
        => _lastRefinedEstimateSample >= 0 && samplePosition >= _lastRefinedEstimateSample && samplePosition - _lastRefinedEstimateSample <= _refinedEstimateHoldoverSamples;

    public RenderDelayEstimate SelectDelayEstimate(in RenderDelayEstimate localEstimate, long samplePosition)
    {
        if (localEstimate.HasEstimate && localEstimate.IsRefined)
            return localEstimate;
        if (HasRecentRefinedEstimate(samplePosition))
            return default;
        if (localEstimate.HasEstimate && localEstimate.IsCorrelationFallback)
            return localEstimate;
        if (_delayHint is { IsValid: true, IsStable: true } stableHint && TryConsumeHint(stableHint.TimestampTicks))
            return new RenderDelayEstimate(HasEstimate: true, DelaySamples: stableHint.DelayMilliseconds * 16.0, Confidence: 0.85, IsRefined: true, IsCorrelationFallback: false, IsExternalHint: true);
        if (localEstimate.HasEstimate)
            return localEstimate;
        if (_delayHint is { IsValid: true } hint && TryConsumeHint(hint.TimestampTicks))
            return new RenderDelayEstimate(HasEstimate: true, DelaySamples: hint.DelayMilliseconds * 16.0, Confidence: 0.65, IsRefined: false, IsCorrelationFallback: false, IsExternalHint: true);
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
