namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>
/// Per-window or per-segment AS-Norm Z-score comparison of one embedding against an owner prototype
/// bank, enriched with optional vector-space TTS orthogonal de-echoing and QMF LLR calibration.
/// All primary score fields live on the unbounded symmetric Z-score scale.
/// </summary>
internal readonly record struct SpeakerWindowScore(
    float CentroidScore,
    float BestPrototypeScore,
    float Top2MeanScore,
    float CalibratedScore = float.NaN,
    float LogLikelihoodRatio = 0f,
    float CompetitorScore = float.NaN,
    float OrthogonalOwnerScore = float.NaN,
    bool IsEchoDominated = false,
    float QualityWeight = 1f,
    float EffectiveCentroidScore = float.NaN,
    float EffectiveBestPrototypeScore = float.NaN,
    float EffectiveTop2MeanScore = float.NaN,
    float RawCosineScore = float.NaN)
{
    /// <summary>Explicit invalid sentinel whose <see cref="IsFinite"/> is guaranteed to be false.</summary>
    public static SpeakerWindowScore Invalid => new(float.NaN, float.NaN, float.NaN, float.NaN, float.NaN, QualityWeight: float.NaN);

    /// <summary>Unmodified AS-Norm multi-prototype consensus Z-score prior to de-echoing or session adaptation.</summary>
    public float RawReported => Math.Max(Top2MeanScore, Math.Min(CentroidScore, BestPrototypeScore));

    /// <summary>Effective reported AS-Norm consensus Z-score: calibrated score when produced by the backend, else raw consensus.</summary>
    public float Reported => float.IsFinite(CalibratedScore) ? CalibratedScore : RawReported;

    public float EffectiveCentroid => float.IsFinite(EffectiveCentroidScore) ? EffectiveCentroidScore : CentroidScore;

    public float EffectiveBest => float.IsFinite(EffectiveBestPrototypeScore) ? EffectiveBestPrototypeScore : BestPrototypeScore;

    public float EffectiveTop2 => float.IsFinite(EffectiveTop2MeanScore) ? EffectiveTop2MeanScore : Top2MeanScore;

    public bool HasCompetitorScore => float.IsFinite(CompetitorScore);

    public bool HasOrthogonalScore => float.IsFinite(OrthogonalOwnerScore);

    /// <summary>
    /// True only for a constructed finite score with positive <see cref="QualityWeight"/>.
    /// <c>default(SpeakerWindowScore)</c> has <c>QualityWeight == 0</c> and therefore always evaluates false.
    /// </summary>
    public bool IsFinite => float.IsFinite(CentroidScore)
        && float.IsFinite(BestPrototypeScore)
        && float.IsFinite(Top2MeanScore)
        && (float.IsNaN(CalibratedScore) || float.IsFinite(CalibratedScore))
        && float.IsFinite(LogLikelihoodRatio)
        && float.IsFinite(QualityWeight)
        && QualityWeight > 0f;

    /// <summary>
    /// Multi-prototype AS-Norm consensus rule: top-2 or (centroid + best) clears Z-score threshold
    /// (algebraically equivalent to <c>ConsensusZ >= threshold</c>); echo dominance never matches.
    /// </summary>
    public bool IsMatch(float threshold)
        => IsFinite && !IsEchoDominated && (EffectiveTop2 >= threshold || (EffectiveCentroid >= threshold && EffectiveBest >= threshold));

    /// <summary>High-confidence AS-Norm match: top-2 clears high Z-score threshold while centroid still supports normal threshold.</summary>
    public bool IsHighConfidence(float threshold, float highConfidenceThreshold)
        => IsFinite && !IsEchoDominated && highConfidenceThreshold > threshold && EffectiveTop2 >= highConfidenceThreshold && EffectiveCentroid >= threshold;

    /// <summary>Clearly below Z-score threshold margin or dominated by active TTS echo.</summary>
    public bool IsRejected(float threshold, float indeterminateMargin)
        => IsFinite && (IsEchoDominated || Reported < threshold - indeterminateMargin);
}
