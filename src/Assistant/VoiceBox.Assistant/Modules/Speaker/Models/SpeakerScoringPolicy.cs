namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>Validated immutable scoring and compaction parameters derived from <see cref="Api.Configuration.SpeakerScoringOptions"/>.</summary>
internal sealed record SpeakerScoringPolicy(
    float TtsOrthogonalFloor,
    float TtsEchoDominanceMinScore,
    float TtsEchoDominanceMargin,
    float TtsCompetitorPenaltyWeight,
    float QmfDurationReferenceSeconds,
    float QmfDurationFloor,
    int MaxEvaluationWindowSamples,
    int MinCompactedSpeechSamples,
    float NearEndMaskMinProbability,
    float RenderActiveRms,
    int MaxCompetitorPrototypes,
    float CmnShrinkageReferenceSeconds = 1.0f,
    float ShortUtterancePriorThresholdRelaxation = 0.06f,
    bool EnableSessionOwnerAdaptation = true,
    bool EnableChannelMeanPrior = true,
    float ChannelMeanPriorWeightFrames = 100f,
    bool EnableAsNormShadow = false,
    string? AsNormCohortPath = null,
    int AsNormTopK = 0,
    float AsNormMinStd = 1e-3f,
    float AsNormShadowEarlyThreshold = 2.20f,
    float AsNormShadowLateThreshold = 1.55f);
