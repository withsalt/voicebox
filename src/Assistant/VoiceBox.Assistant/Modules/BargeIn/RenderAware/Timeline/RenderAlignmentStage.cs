using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Models;

namespace VoiceBox.Assistant.Modules.BargeIn.RenderAware.Timeline;

/// <summary>
/// Alignment stage of the render-aware pipeline. Owns the external delay hint, refined
/// estimate holdover window, and priority order for selecting the authoritative delay estimate.
/// </summary>
internal sealed class RenderAlignmentStage
{
    private readonly TimeProvider _timeProvider;
    private readonly int _delayHintMaxAgeMs;
    private readonly long _refinedEstimateHoldoverSamples;
    private RenderDelayHint? _delayHint;
    private long _lastRefinedEstimateSample = -1;

    public RenderAlignmentStage(TimeProvider timeProvider, int delayHintMaxAgeMs, long refinedEstimateHoldoverSamples)
    {
        _timeProvider = timeProvider ?? throw new ArgumentNullException(nameof(timeProvider));
        _delayHintMaxAgeMs = delayHintMaxAgeMs;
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

    public void Reset() => _lastRefinedEstimateSample = -1;

    public bool IsFreshDelayHint(RenderDelayHint? hint, long frameTimestampTicks)
    {
        if (hint is not { IsValid: true } value || value.TimestampTicks <= 0 || frameTimestampTicks <= 0)
            return false;

        TimeSpan elapsed = _timeProvider.GetElapsedTime(value.TimestampTicks, frameTimestampTicks);
        return elapsed >= TimeSpan.Zero && elapsed <= TimeSpan.FromMilliseconds(_delayHintMaxAgeMs);
    }

    public bool HasRecentRefinedEstimate(long samplePosition)
        => _lastRefinedEstimateSample >= 0 && samplePosition >= _lastRefinedEstimateSample && samplePosition - _lastRefinedEstimateSample <= _refinedEstimateHoldoverSamples;

    public RenderDelayEstimate SelectDelayEstimate(in RenderDelayEstimate localEstimate, long samplePosition)
    {
        if (localEstimate.HasEstimate && localEstimate.IsRefined)
            return localEstimate;
        if (localEstimate.HasEstimate && localEstimate.IsCorrelationFallback)
            return localEstimate;
        if (HasRecentRefinedEstimate(samplePosition))
            return default;
        if (_delayHint is { IsValid: true, IsStable: true } stableHint)
            return new RenderDelayEstimate(HasEstimate: true, DelaySamples: stableHint.DelayMilliseconds * 16.0, Confidence: 0.85, IsRefined: true, IsCorrelationFallback: false, IsExternalHint: true);
        if (localEstimate.HasEstimate)
            return localEstimate;
        if (_delayHint is { IsValid: true } hint)
            return new RenderDelayEstimate(HasEstimate: true, DelaySamples: hint.DelayMilliseconds * 16.0, Confidence: 0.65, IsRefined: false, IsCorrelationFallback: false, IsExternalHint: true);
        return localEstimate;
    }
}
