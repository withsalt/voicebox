namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>Validated immutable AS-Norm scoring and streaming pooling parameters derived from <see cref="Api.Configuration.SpeakerScoringOptions"/>.</summary>
internal sealed record SpeakerScoringPolicy(
    float TtsOrthogonalFloor,
    float TtsEchoDominanceMinScore,
    float TtsEchoDominanceMargin,
    float TtsCompetitorPenaltyWeight,
    float QmfDurationReferenceSeconds,
    float QmfDurationFloor,
    int MaxEvaluationWindowSamples,
    int MinPooledSpeechSamples,
    float NearEndMaskMinProbability,
    float RenderActiveRms,
    float LinearAecMinCoverageRatio,
    int MaxCompetitorPrototypes,
    float ShortUtterancePriorThresholdRelaxation = 0.30f,
    bool EnableSessionOwnerAdaptation = true,
    bool EnableDeviceResidualPrior = false,
    string? AsNormCohortPath = null,
    int AsNormTopK = 0,
    float AsNormMinStd = 1e-3f);
