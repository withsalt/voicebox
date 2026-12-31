namespace VoiceBox.Assistant.Capabilities.BargeIn.Detection.Models;

internal readonly record struct DtdFrameRequest(
    RenderDelayHint? PrimaryAecDelay,
    bool DecisionEnabled,
    bool EchoLearningEnabled,
    bool QualityObservationEnabled,
    bool IncludeDecision,
    TimeSpan DecisionWindow,
    int MinDurationMs,
    float MinRms,
    bool IncludeSnapshot);
