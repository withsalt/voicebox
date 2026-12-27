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
    float EffectiveHighConfidenceThreshold,
    string EvalLevel = "Component",
    string EnrollmentProtocol = "production-aligned",
    int WindowSamples = 0,
    int HopSamples = 0,
    bool SpeakerConditionedDtdEnabled = false,
    bool LinearAecForSpeakerEnabled = false,
    int InferenceTimeoutMs = 150);
