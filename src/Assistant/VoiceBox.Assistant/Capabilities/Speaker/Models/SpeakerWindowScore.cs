namespace VoiceBox.Assistant.Capabilities.Speaker.Models;

/// <summary>
/// 单窗或单段 AS-Norm 对称 Z-score 打分结果，包含可选矢量空间 TTS 正交去回声与 QMF LLR 校准值。
/// 所有主分数字段均位于无界对称 Z-score 尺度。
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
    /// <summary>显式无效哨兵，保证 <see cref="IsFinite"/> 为 false。</summary>
    public static SpeakerWindowScore Invalid => new(float.NaN, float.NaN, float.NaN, float.NaN, float.NaN, QualityWeight: float.NaN);

    /// <summary>去回声与会话适配前的原始 AS-Norm 多原型共识 Z-score。</summary>
    public float RawReported => Math.Max(Top2MeanScore, Math.Min(CentroidScore, BestPrototypeScore));

    /// <summary>最终对外报告的 AS-Norm 共识 Z-score（有校准值优先返回校准值）。</summary>
    public float Reported => float.IsFinite(CalibratedScore) ? CalibratedScore : RawReported;

    public float EffectiveCentroid => float.IsFinite(EffectiveCentroidScore) ? EffectiveCentroidScore : CentroidScore;

    public float EffectiveBest => float.IsFinite(EffectiveBestPrototypeScore) ? EffectiveBestPrototypeScore : BestPrototypeScore;

    public float EffectiveTop2 => float.IsFinite(EffectiveTop2MeanScore) ? EffectiveTop2MeanScore : Top2MeanScore;

    public bool HasCompetitorScore => float.IsFinite(CompetitorScore);

    public bool HasOrthogonalScore => float.IsFinite(OrthogonalOwnerScore);

    /// <summary>仅当所有主分有限且 <see cref="QualityWeight"/> 为正数时成立；默认零值恒为 false。</summary>
    public bool IsFinite => float.IsFinite(CentroidScore)
        && float.IsFinite(BestPrototypeScore)
        && float.IsFinite(Top2MeanScore)
        && (float.IsNaN(CalibratedScore) || float.IsFinite(CalibratedScore))
        && float.IsFinite(LogLikelihoodRatio)
        && float.IsFinite(QualityWeight)
        && QualityWeight > 0f;

    /// <summary>多原型 AS-Norm 共识规则：Top-2 或 (质心 + 最佳) 达标；回声主导永不通过。</summary>
    public bool IsMatch(float threshold)
        => IsFinite && !IsEchoDominated && (EffectiveTop2 >= threshold || (EffectiveCentroid >= threshold && EffectiveBest >= threshold));

    /// <summary>高置信度 AS-Norm 匹配：Top-2 过强阈值且质心仍过常规阈值。</summary>
    public bool IsHighConfidence(float threshold, float highConfidenceThreshold)
        => IsFinite && !IsEchoDominated && highConfidenceThreshold > threshold && EffectiveTop2 >= highConfidenceThreshold && EffectiveCentroid >= threshold;

    /// <summary>明确低于不确定带下界或被活跃 TTS 回声主导。</summary>
    public bool IsRejected(float threshold, float indeterminateMargin) => IsFinite && (IsEchoDominated || Reported < threshold - indeterminateMargin);
}