namespace VoiceBox.Assistant.Api.Configuration;

/// <summary>
/// 声纹评估机制（扩张紧凑窗、近端掩码）与打分后端（TTS 负类正交去回声、QMF 质量校准）参数。
/// 所有参数均提供保守可靠的默认值，默认启用紧凑扩张窗、TTS 负类与 QMF 校准。
/// </summary>
public sealed class SpeakerScoringOptions
{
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

    /// <summary>在线 TTS 负类原型库的滚动容量；0 表示禁用在线 TTS 负类学习。默认 6（兼顾干音与真实残余回声原型）。</summary>
    public int MaxCompetitorPrototypes { get; set; } = 6;

    /// <summary>短语音先验收缩 CMN 的时间常数（秒）。0 表示关闭收缩 CMN，退回逐段 CMN。默认 1.0。</summary>
    public float CmnShrinkageReferenceSeconds { get; set; } = 1.0f;

    /// <summary>
    /// 是否在物理采集设备、前端指纹、模型与特征维度完全匹配时，使用注册期保存的干净 FBank 信道均值先验预热首窗 Shrinkage CMN。
    /// 设备未知或失配时自动停用并退回纯动态均值。默认开启。
    /// </summary>
    public bool EnableChannelMeanPrior { get; set; } = true;

    /// <summary>注册期信道均值先验的等效帧权重（10ms/帧）。0 表示停用预热。默认 100。</summary>
    public float ChannelMeanPriorWeightFrames { get; set; } = 100f;

    /// <summary>
    /// 是否在 SingleTalk 路径启用逐原型 AS-Norm 旁路观测（Shadow）。开启后保留原余弦授权逻辑 100% 不变，
    /// 仅在独立 Z-score 尺度记录旁路得分与假设判定；关闭时零额外计算且结果与原版逐位一致。默认关闭。
    /// </summary>
    public bool EnableAsNormShadow { get; set; }

    /// <summary>可选外部 AS-Norm 背景库（VBXC 二进制格式）路径；为空时自动使用当前 speaker provider 随模型携带的背景库。</summary>
    public string? AsNormCohortPath { get; set; }

    /// <summary>AS-Norm 取最相似背景说话人数 Top-K；0 表示采用背景库文件头默认值（如 50）。</summary>
    public int AsNormTopK { get; set; }

    /// <summary>AS-Norm 背景库标准差下限，低于该值视为异常并退出旁路归一化。默认 0.001。</summary>
    public float AsNormMinStd { get; set; } = 1e-3f;

    /// <summary>AS-Norm 旁路早段检查点独立 Z-score 阈值（不与 [-1,1] 余弦阈值混用）。默认 2.20。</summary>
    public float AsNormShadowEarlyThreshold { get; set; } = 2.20f;

    /// <summary>AS-Norm 旁路终态/融合检查点独立 Z-score 阈值（不与 [-1,1] 余弦阈值混用）。默认 1.55。</summary>
    public float AsNormShadowLateThreshold { get; set; } = 1.55f;

    /// <summary>
    /// 连续对话存在有效近期主人先验时，针对短语音（&lt; QmfDurationReferenceSeconds）的最大阈值放宽量。
    /// 仅在已建立近期主人先验且无竞争者/回声主导时生效；0 表示关闭。默认 0.06。
    /// </summary>
    public float ShortUtterancePriorThresholdRelaxation { get; set; } = 0.06f;

    /// <summary>
    /// 是否启用仅驻留内存的会话级主人原型自适应（仅在高置信、无回声的本人匹配后更新，
    /// 停机、流重置或显式非本人拒绝时立即清空，不回写持久化 profile）。默认开启。
    /// </summary>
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
        MinCompactedSpeechMs = MinCompactedSpeechMs,
        NearEndMaskMinProbability = NearEndMaskMinProbability,
        RenderActiveRms = RenderActiveRms,
        MaxCompetitorPrototypes = MaxCompetitorPrototypes,
        CmnShrinkageReferenceSeconds = CmnShrinkageReferenceSeconds,
        EnableChannelMeanPrior = EnableChannelMeanPrior,
        ChannelMeanPriorWeightFrames = ChannelMeanPriorWeightFrames,
        EnableAsNormShadow = EnableAsNormShadow,
        AsNormCohortPath = AsNormCohortPath,
        AsNormTopK = AsNormTopK,
        AsNormMinStd = AsNormMinStd,
        AsNormShadowEarlyThreshold = AsNormShadowEarlyThreshold,
        AsNormShadowLateThreshold = AsNormShadowLateThreshold,
        ShortUtterancePriorThresholdRelaxation = ShortUtterancePriorThresholdRelaxation,
        EnableSessionOwnerAdaptation = EnableSessionOwnerAdaptation,
    };
}
