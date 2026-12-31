namespace VoiceBox.Assistant.Capabilities.BargeIn.Detection.Models;

internal readonly record struct RuntimeEchoProfileSnapshot(
    double Reliability,
    double TrustedEchoDurationMs,
    double RelevantEchoDurationMs,
    double PredictedCaptureRms,
    double PredictedPostAecRms,
    double PredictedResidualRatio,
    float PureEchoSmoothedProbabilityUpper)
{
    public bool IsReliable => Reliability >= 0.75;
}
