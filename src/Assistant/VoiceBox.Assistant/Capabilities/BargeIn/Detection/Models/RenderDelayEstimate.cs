namespace VoiceBox.Assistant.Capabilities.BargeIn.Detection.Models;

internal readonly record struct RenderDelayEstimate(
    bool HasEstimate,
    double DelaySamples,
    double Confidence,
    bool IsRefined = false,
    bool IsCorrelationFallback = false,
    bool IsExternalHint = false);
