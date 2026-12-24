namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>
/// Independent Z-score scale per-prototype AS-Norm evaluation for one window or fused embedding.
/// Intentionally decoupled from [-1, 1] raw cosine fields so Z-scores are never clamped or mixed
/// with cosine thresholds, margins, or echo-dominance gates.
/// </summary>
internal readonly record struct SpeakerAsNormWindowScore(
    float CentroidZ,
    float BestPrototypeZ,
    float SecondPrototypeZ,
    float Top2MeanZ,
    float ConsensusZ,
    int BestPrototypeIndex,
    bool BlockedByEchoDominance,
    string CohortVersion)
{
    public bool IsValid => float.IsFinite(CentroidZ)
        && float.IsFinite(BestPrototypeZ)
        && float.IsFinite(SecondPrototypeZ)
        && float.IsFinite(Top2MeanZ)
        && float.IsFinite(ConsensusZ)
        && !string.IsNullOrEmpty(CohortVersion);

    /// <summary>Whether this window clears an independent Z-score threshold; echo dominance can never be bypassed.</summary>
    public bool ClearsThreshold(float zThreshold) => IsValid && !BlockedByEchoDominance && float.IsFinite(zThreshold) && ConsensusZ >= zThreshold;
}
