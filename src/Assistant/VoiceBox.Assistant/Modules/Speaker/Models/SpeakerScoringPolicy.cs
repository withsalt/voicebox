namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>Validated immutable scoring and compaction parameters derived from <see cref="Api.Configuration.SpeakerScoringOptions"/>.</summary>
internal sealed record SpeakerScoringPolicy(
    int CohortTopK,
    float AsNormWeight,
    float AsNormTargetZ,
    float AsNormScale,
    float AsNormMaxAdjustment,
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
    int MaxCompetitorPrototypes)
{
    public static SpeakerScoringPolicy Default(int sampleRate)
        => new(
            CohortTopK: 30,
            AsNormWeight: 0.25f,
            AsNormTargetZ: 2.5f,
            AsNormScale: 5.0f,
            AsNormMaxAdjustment: 0.20f,
            TtsOrthogonalFloor: 0.55f,
            TtsEchoDominanceMinScore: 0.45f,
            TtsEchoDominanceMargin: 0.12f,
            TtsCompetitorPenaltyWeight: 0.35f,
            QmfDurationReferenceSeconds: 1.0f,
            QmfDurationFloor: 0.40f,
            MaxEvaluationWindowSamples: checked((int)((long)sampleRate * 2000 / 1000)),
            MinCompactedSpeechSamples: checked((int)((long)sampleRate * 200 / 1000)),
            NearEndMaskMinProbability: 0.30f,
            RenderActiveRms: 0.01f,
            MaxCompetitorPrototypes: 4);
}
