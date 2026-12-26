namespace VoiceBox.Assistant.Speaker.Benchmark.Models;

internal sealed record SpeakerComparisonRunHeader(
    string Label,
    string ReportPath,
    string GitBranch,
    string GitCommit,
    string AlgorithmFamily,
    string ScoreScale,
    string SpeakerProvider,
    string ModelId,
    float EffectiveThreshold,
    float EffectiveHighConfidenceThreshold);
