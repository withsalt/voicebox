namespace VoiceBox.Assistant.Speaker.Benchmark.Models;

internal sealed record SpeakerAuthMetadata(
    string AlgorithmFamily,
    string ScoreScale,
    string SpeakerProvider,
    string ModelId,
    string ModelDigest,
    int EmbeddingSize,
    int SampleRate,
    int WindowSamples,
    int HopSamples,
    float EffectiveThreshold,
    float EffectiveHighConfidenceThreshold,
    float IndeterminateScoreMargin,
    string? CohortPath,
    string? CohortSha256,
    string ExecutionProvider,
    bool SpeakerConditionedDtdEnabled,
    bool LinearAecForSpeakerEnabled);
