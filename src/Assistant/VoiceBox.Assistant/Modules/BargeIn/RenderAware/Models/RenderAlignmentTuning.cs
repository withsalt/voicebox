namespace VoiceBox.Assistant.Modules.BargeIn.RenderAware.Models;

/// <summary>Render-aware 声学延迟对齐内部参数与常量，不对外暴露。</summary>
internal sealed record RenderAlignmentTuning
{
    public const int DelayHintMaxAgeMs = 500;
    public const int EstimateHoldoverMs = 30000;
    public const int DefaultMaxTrackedDelayMs = 800;
    public const int PathChangeThresholdMs = 40;
    public const int DelayUpdateIntervalMs = 100;
    public const double MaximumDriftPpm = 250;
    public const double MaximumDelaySlewPerSecond = 160;
    public const double MinimumAlignmentConfidence = 0.55;

    public static readonly RenderAlignmentTuning Default = new();

    public int MaxTrackedDelayMs { get; init; } = DefaultMaxTrackedDelayMs;
}
