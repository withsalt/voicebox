namespace VoiceBox.Assistant.Capabilities.BargeIn.Detection.Models;

/// <summary>Render-aware DTD 窗口决策的不可变时序护栏参数。</summary>
internal readonly record struct BargeInDecisionParameters(double MinNearendFraction, double MaxEchoFraction, double MinContiguousNearendFraction)
{
    public static BargeInDecisionParameters Default { get; } = new(
        MinNearendFraction: 0.58,
        MaxEchoFraction: 1.0 / 3.0,
        MinContiguousNearendFraction: 1.0 / 3.0);
}
