namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>Per-candidate AS-Norm shadow observation summarized alongside the unchanged cosine decision.</summary>
internal readonly record struct SpeakerAsNormShadowSummary(
    bool HasScore,
    float BestConsensusZ,
    float BestCentroidZ,
    float BestPrototypeZ,
    float BestTop2Z,
    bool EarlyWindowCleared,
    bool FinalWindowCleared,
    bool BlockedByEchoDominance,
    bool WouldMatch,
    string CohortVersion)
{
    public static SpeakerAsNormShadowSummary Empty => default;
}
