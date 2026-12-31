namespace VoiceBox.Assistant.Capabilities.BargeIn.Detection.Models;

internal readonly record struct RenderAlignmentUpdate(
    bool IsAligned,
    bool PathChanged,
    double DelaySamples,
    double DriftPpm,
    double Confidence,
    long Generation);
