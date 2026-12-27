namespace VoiceBox.Assistant.Speaker.Benchmark.Models;

internal sealed record SpeakerThresholdSweepPoint(
    float Threshold,
    float HighConfidenceThreshold,
    double WallSeconds,
    SpeakerSliceMetrics Overall,
    SpeakerSliceMetrics OverallHumanImpostor,
    IReadOnlyList<SpeakerSliceMetrics> ScenarioSlices);
