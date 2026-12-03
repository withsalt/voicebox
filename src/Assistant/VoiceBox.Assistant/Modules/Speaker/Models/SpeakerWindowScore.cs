namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>
/// Per-window or per-segment comparison of one embedding against an owner prototype bank, enriched
/// with optional TTS competitor / orthogonal de-echoing and QMF LLR calibration.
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
    float EffectiveTop2MeanScore = float.NaN)
{
    /// <summary>Raw multi-prototype agreement score prior to backend calibration.</summary>
    public float RawReported => Math.Max(Top2MeanScore, CentroidScore);

    /// <summary>Effective reported score: calibrated score when produced by the backend, else raw.</summary>
    public float Reported => float.IsFinite(CalibratedScore) ? CalibratedScore : RawReported;

    public float EffectiveCentroid => float.IsFinite(EffectiveCentroidScore) ? EffectiveCentroidScore : CentroidScore;

    public float EffectiveBest => float.IsFinite(EffectiveBestPrototypeScore) ? EffectiveBestPrototypeScore : BestPrototypeScore;

    public float EffectiveTop2 => float.IsFinite(EffectiveTop2MeanScore) ? EffectiveTop2MeanScore : Top2MeanScore;

    public bool HasCompetitorScore => float.IsFinite(CompetitorScore);

    public bool HasOrthogonalScore => float.IsFinite(OrthogonalOwnerScore);

    public bool IsFinite => float.IsFinite(CentroidScore)
        && float.IsFinite(BestPrototypeScore)
        && float.IsFinite(Top2MeanScore)
        && (float.IsNaN(CalibratedScore) || float.IsFinite(CalibratedScore))
        && float.IsFinite(LogLikelihoodRatio);

    /// <summary>Multi-prototype agreement rule: top-2 or (centroid + best) clears threshold; echo dominance never matches.</summary>
    public bool IsMatch(float threshold)
        => IsFinite && !IsEchoDominated && (EffectiveTop2 >= threshold || (EffectiveCentroid >= threshold && EffectiveBest >= threshold));

    /// <summary>High-confidence match: top-2 clears high threshold while centroid still supports normal threshold.</summary>
    public bool IsHighConfidence(float threshold, float highConfidenceThreshold)
        => IsFinite && !IsEchoDominated && highConfidenceThreshold > threshold && EffectiveTop2 >= highConfidenceThreshold && EffectiveCentroid >= threshold;

    /// <summary>Clearly below threshold or dominated by active TTS echo.</summary>
    public bool IsRejected(float threshold, float indeterminateMargin)
        => IsFinite && (IsEchoDominated || Reported < threshold - indeterminateMargin);
}
