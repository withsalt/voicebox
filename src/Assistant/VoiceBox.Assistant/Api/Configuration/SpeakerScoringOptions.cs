namespace VoiceBox.Assistant.Api.Configuration;

/// <summary>
/// 声纹评估机制（扩张紧凑窗、近端掩码）与打分后端（TTS 负类正交去回声、Cohort AS-Norm、QMF 质量校准）参数。
/// 所有参数均提供保守可靠的默认值，不配置外部 Cohort 文件时仍自动启用紧凑扩张窗、TTS 负类与 QMF 校准。
/// </summary>
public sealed class SpeakerScoringOptions
{
    /// <summary>可选的背景说话人 Cohort 文件路径（speaker-cohort-v1 JSON），用于 AS-Norm 归一化。null/空字符串表示不启用 Cohort。</summary>
    public string? CohortPath { get; set; }

    /// <summary>AS-Norm 自适应选取的最相近背景冒充者数量 Top-K。默认 30。</summary>
    public int CohortTopK { get; set; } = 30;

    /// <summary>Cohort AS-Norm 调整量映射到校准得分的权重。默认 0.25。</summary>
    public float AsNormWeight { get; set; } = 0.25f;

    /// <summary>AS-Norm Z-score 的中立枢轴（高于该值表示显著优于最接近的冒充者）。默认 2.5。</summary>
    public float AsNormTargetZ { get; set; } = 2.5f;

    /// <summary>AS-Norm Z-score 缩放分母。默认 5.0。</summary>
    public float AsNormScale { get; set; } = 5.0f;

    /// <summary>Cohort AS-Norm 允许对得分施加的最大绝对修正幅度（防止异常 Cohort 强行拉穿阈值）。默认 0.20。</summary>
    public float AsNormMaxAdjustment { get; set; } = 0.20f;

    /// <summary>TTS 负类子空间正交投影的正则化下限，防止高回声占比时放大噪声。默认 0.55。</summary>
    public float TtsOrthogonalFloor { get; set; } = 0.55f;

    /// <summary>触发回声主导判定的最低 TTS 负类余弦相似度。默认 0.45。</summary>
    public float TtsEchoDominanceMinScore { get; set; } = 0.45f;

    /// <summary>触发回声主导判定所需的 TTS 相似度超出原始主人相似度的最小裕度。默认 0.12。</summary>
    public float TtsEchoDominanceMargin { get; set; } = 0.12f;

    /// <summary>未通过正交去回声挽救的超额 TTS 亲和度惩罚权重。默认 0.35。</summary>
    public float TtsCompetitorPenaltyWeight { get; set; } = 0.35f;

    /// <summary>QMF 时长置信度达到 1.0 的参考有效语音时长（秒）。默认 1.0。</summary>
    public float QmfDurationReferenceSeconds { get; set; } = 1.0f;

    /// <summary>极短有效语音上的 QMF 时长可靠性下限。默认 0.40。</summary>
    public float QmfDurationFloor { get; set; } = 0.40f;

    /// <summary>单次紧凑扩张窗推理覆盖的最大有效语音时长（毫秒），兼顾长窗精度与推理时延。默认 2000。</summary>
    public int MaxEvaluationWindowMs { get; set; } = 2000;

    /// <summary>紧凑语音段可执行推理的最短有效语音时长（毫秒）。默认 200。</summary>
    public int MinCompactedSpeechMs { get; set; } = 200;

    /// <summary>双讲近端掩码中，远端播放活跃时保留帧所需的最低 DTD 近端概率。默认 0.30。</summary>
    public float NearEndMaskMinProbability { get; set; } = 0.30f;

    /// <summary>判定远端播放（RenderReference）声学活跃的 RMS 门槛。默认 0.01。</summary>
    public float RenderActiveRms { get; set; } = 0.01f;

    /// <summary>在线 TTS 负类原型库的滚动容量；0 表示禁用在线 TTS 负类学习。默认 4。</summary>
    public int MaxCompetitorPrototypes { get; set; } = 4;

    internal string? ResolveCohortPath()
        => string.IsNullOrWhiteSpace(CohortPath)
            ? null
            : Path.GetFullPath(Path.IsPathRooted(CohortPath) ? CohortPath : Path.Combine(AppContext.BaseDirectory, CohortPath));

    internal SpeakerScoringOptions Clone() => new()
    {
        CohortPath = CohortPath,
        CohortTopK = CohortTopK,
        AsNormWeight = AsNormWeight,
        AsNormTargetZ = AsNormTargetZ,
        AsNormScale = AsNormScale,
        AsNormMaxAdjustment = AsNormMaxAdjustment,
        TtsOrthogonalFloor = TtsOrthogonalFloor,
        TtsEchoDominanceMinScore = TtsEchoDominanceMinScore,
        TtsEchoDominanceMargin = TtsEchoDominanceMargin,
        TtsCompetitorPenaltyWeight = TtsCompetitorPenaltyWeight,
        QmfDurationReferenceSeconds = QmfDurationReferenceSeconds,
        QmfDurationFloor = QmfDurationFloor,
        MaxEvaluationWindowMs = MaxEvaluationWindowMs,
        MinCompactedSpeechMs = MinCompactedSpeechMs,
        NearEndMaskMinProbability = NearEndMaskMinProbability,
        RenderActiveRms = RenderActiveRms,
        MaxCompetitorPrototypes = MaxCompetitorPrototypes,
    };
}
