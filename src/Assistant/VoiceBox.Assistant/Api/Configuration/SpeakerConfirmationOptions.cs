namespace VoiceBox.Assistant.Api.Configuration;

/// <summary>
/// 唤醒、打断与单讲共用的本人确认裁决参数（真因果流式渐进池化 + AS-Norm Z-score 尺度）。
/// 支持 300–400ms 高置信早停（质量门 + 原始余弦地板 + 时长自适应阈值）与 ≥600ms 0%-重叠半段一致性校验；
/// 单讲低分证据在语音结束且流式帧到齐后才裁决拒绝。
/// </summary>
public sealed class SpeakerConfirmationOptions
{
    /// <summary>默认常规判定 AS-Norm Z-score 阈值。</summary>
    public const float DefaultThreshold = 3.00f;

    /// <summary>未显式配置 <see cref="HighConfidenceThreshold"/> 时相对常规阈值的默认 Z-score 增量。</summary>
    public const float DefaultHighConfidenceMargin = 0.80f;

    /// <summary>是否开启在线本人确认。关闭时唤醒、播放期打断与单讲都不做说话人校验。默认关闭。</summary>
    public bool Enable { get; set; }

    /// <summary>常规确认所需的最低有效语音时长（毫秒）。默认 500。</summary>
    public int MinimumSpeechMs { get; set; } = 500;

    /// <summary>高置信早停（Path A）允许的最低有效语音时长（毫秒）。默认 280。</summary>
    public int EarlyExitMinSpeechMs { get; set; } = 280;

    /// <summary>早停区间（<see cref="EarlyExitMinSpeechMs"/> 到 <see cref="MinimumSpeechMs"/>）叠加在 <see cref="HighConfidenceThreshold"/> 上的线性短时附加裕度。默认 0.70。</summary>
    public float EarlyExitShortDurationMarginZ { get; set; } = 0.70f;

    /// <summary>高置信早停要求流式编码器解耦质量门 <c>mean(q_t)</c> 达到的最低均值。默认 0.45。</summary>
    public float EarlyExitMinQualityQ { get; set; } = 0.45f;

    /// <summary>高置信早停要求的原始余弦相似度地板，防止极短段 AS-Norm 统计放大误通过。默认 0.35。</summary>
    public float EarlyExitMinRawCosine { get; set; } = 0.35f;

    /// <summary>触发 0%-重叠前半/后半段一致性校验（H1/H2）的最低有效语音时长（毫秒）。默认 800。</summary>
    public int HalfSplitMinSpeechMs { get; set; } = 800;

    /// <summary>H1/H2 半段一致性地板相对常规阈值的最大容忍差值（要求 <c>min(Z_H1, Z_H2) &gt;= Threshold - HalfSplitFloorMarginZ</c>）。默认 1.20。</summary>
    public float HalfSplitFloorMarginZ { get; set; } = 1.20f;

    /// <summary>AS-Norm Z-score 常规阈值。null 依次采用 <see cref="VoiceAssistantSpeakerOptions.Threshold"/> 与 <see cref="DefaultThreshold"/>。</summary>
    public float? Threshold { get; set; }

    /// <summary>唤醒场景专用的 AS-Norm Z-score 常规阈值覆盖；null 表示沿用 <see cref="Threshold"/>。</summary>
    public float? WakeupThreshold { get; set; }

    /// <summary>播放期打断场景专用的 AS-Norm Z-score 常规阈值覆盖；null 表示沿用 <see cref="Threshold"/>。</summary>
    public float? BargeInThreshold { get; set; }

    /// <summary>常规单讲场景专用的 AS-Norm Z-score 常规阈值覆盖；null 表示沿用 <see cref="Threshold"/>。</summary>
    public float? SingleTalkThreshold { get; set; }

    /// <summary>AS-Norm Z-score 高置信阈值。null 表示常规阈值 + <see cref="DefaultHighConfidenceMargin"/>。</summary>
    public float? HighConfidenceThreshold { get; set; }

    /// <summary>AS-Norm Z-score 低于常规阈值但落在该差值内时记为临界证据，而不是明确 mismatch。默认 0.45。</summary>
    public float IndeterminateScoreMargin { get; set; } = 0.45f;

    /// <summary>等待流式编码器排空待处理音频步长的最大超时（毫秒），超时返回 <c>Unavailable(InferenceTimeout)</c>。默认 150。</summary>
    public int InferenceTimeoutMs { get; set; } = 150;

    /// <summary>近期本人匹配先验的有效时长（毫秒，播放期暂停衰减，显式非本人拒绝立即清空）。0 表示关闭。默认 30000。</summary>
    public int RecentOwnerPriorMs { get; set; } = 30000;

    /// <summary>是否保留"强上游证据（KWS 高置信）"加速路径。默认开启。</summary>
    public bool AllowStrongUpstreamOneVote { get; set; } = true;

    internal SpeakerConfirmationOptions Clone() => new()
    {
        Enable = Enable,
        MinimumSpeechMs = MinimumSpeechMs,
        EarlyExitMinSpeechMs = EarlyExitMinSpeechMs,
        EarlyExitShortDurationMarginZ = EarlyExitShortDurationMarginZ,
        EarlyExitMinQualityQ = EarlyExitMinQualityQ,
        EarlyExitMinRawCosine = EarlyExitMinRawCosine,
        HalfSplitMinSpeechMs = HalfSplitMinSpeechMs,
        HalfSplitFloorMarginZ = HalfSplitFloorMarginZ,
        Threshold = Threshold,
        WakeupThreshold = WakeupThreshold,
        BargeInThreshold = BargeInThreshold,
        SingleTalkThreshold = SingleTalkThreshold,
        HighConfidenceThreshold = HighConfidenceThreshold,
        IndeterminateScoreMargin = IndeterminateScoreMargin,
        InferenceTimeoutMs = InferenceTimeoutMs,
        RecentOwnerPriorMs = RecentOwnerPriorMs,
        AllowStrongUpstreamOneVote = AllowStrongUpstreamOneVote,
    };
}
