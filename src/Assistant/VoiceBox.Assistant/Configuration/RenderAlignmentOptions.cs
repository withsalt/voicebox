namespace VoiceBox.Assistant.Configuration;

/// <summary>Render-aware 声学延迟对齐内部参数，不对外暴露。</summary>
internal sealed class RenderAlignmentOptions
{
    public int DelayHintMaxAgeMs { get; set; } = 500;
    public int EstimateHoldoverMs { get; set; } = 30000;
    public int MaxTrackedDelayMs { get; set; } = 800;
    public int PathChangeThresholdMs { get; set; } = 40;
    public int DelayUpdateIntervalMs { get; set; } = 100;
    public double MaximumDriftPpm { get; set; } = 250;
    public double MaximumDelaySlewPerSecond { get; set; } = 160;
    public double MinimumAlignmentConfidence { get; set; } = 0.55;

    public RenderAlignmentOptions Clone() => new()
    {
        DelayHintMaxAgeMs = DelayHintMaxAgeMs,
        EstimateHoldoverMs = EstimateHoldoverMs,
        MaxTrackedDelayMs = MaxTrackedDelayMs,
        PathChangeThresholdMs = PathChangeThresholdMs,
        DelayUpdateIntervalMs = DelayUpdateIntervalMs,
        MaximumDriftPpm = MaximumDriftPpm,
        MaximumDelaySlewPerSecond = MaximumDelaySlewPerSecond,
        MinimumAlignmentConfidence = MinimumAlignmentConfidence,
    };
}
