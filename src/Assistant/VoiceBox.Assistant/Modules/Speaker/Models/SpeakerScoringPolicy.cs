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
    bool EnableSessionOwnerAdaptation = true);
