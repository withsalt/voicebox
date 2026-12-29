namespace VoiceBox.Assistant.Api.Configuration;

/// <summary>
/// 流式区间池化、播放期双流切换、双讲近端掩码与 AS-Norm 打分后端（背景库、TTS 负类向量正交去回声、QMF 质量校准）参数。
/// 在线验证强制启用 AS-Norm（缺失或不匹配背景库时构建期失败）。
/// </summary>
public sealed class SpeakerScoringOptions
{
    /// <summary>TTS 负类子空间向量正交投影的正则化下限，防止高回声占比时放大噪声。默认 0.55。</summary>
    public float TtsOrthogonalFloor { get; set; } = 0.55f;

    /// <summary>触发回声主导判定的最低 TTS 负类原始余弦相似度。默认 0.45。</summary>
    public float TtsEchoDominanceMinScore { get; set; } = 0.45f;

    /// <summary>触发回声主导判定所需的 TTS 原始相似度超出主人原始相似度的最小裕度。默认 0.05。</summary>
    public float TtsEchoDominanceMargin { get; set; } = 0.05f;

    /// <summary>未通过正交去回声挽救的超额 TTS 亲和度在 AS-Norm Z-score 尺度上的惩罚权重。默认 1.50。</summary>
    public float TtsCompetitorPenaltyWeight { get; set; } = 1.50f;

    /// <summary>QMF 时长置信度达到 1.0 的参考有效语音时长（秒）。默认 1.0。</summary>
    public float QmfDurationReferenceSeconds { get; set; } = 1.0f;

    /// <summary>极短有效语音上的 QMF 时长可靠性下限。默认 0.40。</summary>
    public float QmfDurationFloor { get; set; } = 0.40f;

    /// <summary>单次流式渐进池化回看的最大音频时长（毫秒），与 Stage 3 LMFT 4s 训练窗对齐。默认 4000。</summary>
    public int MaxEvaluationWindowMs { get; set; } = 4000;

    /// <summary>流式区间允许池化生成有效 embedding 的最短有效语音时长（毫秒，12×20ms）。默认 240。</summary>
    public int MinPooledSpeechMs { get; set; } = 240;

    /// <summary>双讲近端掩码中，远端播放活跃时保留步长所需的最低 DTD 近端概率。默认 0.30。</summary>
    public float NearEndMaskMinProbability { get; set; } = 0.30f;

    /// <summary>判定远端播放（RenderReference）声学活跃的 RMS 门槛。默认 0.01。</summary>
    public float RenderActiveRms { get; set; } = 0.01f;

    /// <summary>播放期优先选用 Linear-AEC 流式特征环所需的最低收敛步长覆盖率。默认 0.70。</summary>
    public float LinearAecMinCoverageRatio { get; set; } = 0.70f;

    /// <summary>在线 TTS 负类原型库的滚动容量；0 表示禁用在线 TTS 负类学习。默认 6。</summary>
    public int MaxCompetitorPrototypes { get; set; } = 6;

    /// <summary>
    /// 是否在物理采集设备完全匹配时启用注册期保存的设备残差先验替代全局 FBank 均值。
    /// 默认关闭（冻结全局均值在跨设备测试上已优于无收缩设备先验）。
    /// </summary>
    public bool EnableDeviceResidualPrior { get; set; }

    /// <summary>可选外部 AS-Norm 背景库（VBXC 二进制格式）路径；为空时必须使用当前 speaker provider 随模型携带的背景库。</summary>
    public string? AsNormCohortPath { get; set; }

    /// <summary>AS-Norm 取最相似背景说话人数 Top-K；0 表示采用背景库文件头默认值（如 200）。</summary>
    public int AsNormTopK { get; set; }

    /// <summary>AS-Norm 背景库标准差下限，低于该值视为异常并拒绝该次评估或 bank。默认 0.001。</summary>
    public float AsNormMinStd { get; set; } = 1e-3f;

    /// <summary>连续对话存在有效近期主人先验时，针对短语音的最大 AS-Norm Z-score 阈值放宽量；0 表示关闭。默认 0.15。</summary>
    public float ShortUtterancePriorThresholdRelaxation { get; set; } = 0.15f;

    /// <summary>是否启用仅驻留内存的会话级主人原型自适应（停机、流重置或显式非本人拒绝时立即清空）。默认开启。</summary>
    public bool EnableSessionOwnerAdaptation { get; set; } = true;

    internal SpeakerScoringOptions Clone() => new()
    {
        TtsOrthogonalFloor = TtsOrthogonalFloor,
        TtsEchoDominanceMinScore = TtsEchoDominanceMinScore,
        TtsEchoDominanceMargin = TtsEchoDominanceMargin,
        TtsCompetitorPenaltyWeight = TtsCompetitorPenaltyWeight,
        QmfDurationReferenceSeconds = QmfDurationReferenceSeconds,
        QmfDurationFloor = QmfDurationFloor,
        MaxEvaluationWindowMs = MaxEvaluationWindowMs,
        MinPooledSpeechMs = MinPooledSpeechMs,
        NearEndMaskMinProbability = NearEndMaskMinProbability,
        RenderActiveRms = RenderActiveRms,
        LinearAecMinCoverageRatio = LinearAecMinCoverageRatio,
        MaxCompetitorPrototypes = MaxCompetitorPrototypes,
        EnableDeviceResidualPrior = EnableDeviceResidualPrior,
        AsNormCohortPath = AsNormCohortPath,
        AsNormTopK = AsNormTopK,
        AsNormMinStd = AsNormMinStd,
        ShortUtterancePriorThresholdRelaxation = ShortUtterancePriorThresholdRelaxation,
        EnableSessionOwnerAdaptation = EnableSessionOwnerAdaptation,
    };
}
