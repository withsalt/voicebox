namespace VoiceBox.Assistant.Api.Configuration;

/// <summary>多用户开放集 1:N 说话人验证参数（真因果流式编码 + AS-Norm Z-score）。是否启用由 <c>AddSpeakerVerification(...)</c> 决定。</summary>
public sealed class VoiceAssistantSpeakerOptions
{
    /// <summary>默认常规判定 AS-Norm Z-score 阈值。</summary>
    public const float DefaultThreshold = 3.00f;

    /// <summary>默认多用户 Top-1 相对 Top-2 的最小 AS-Norm 竞争裕度（防串户）。</summary>
    public const float DefaultCompetitorMargin = 0.65f;

    /// <summary>
    /// 目录式多用户声纹注册表根目录（包含 <c>registry.json</c> 与 <c>profiles/{userId}.speaker.v4.json</c>）。
    /// 相对路径以 <see cref="AppContext.BaseDirectory"/> 为基准。
    /// </summary>
    public string RegistryDirectory { get; set; } = Path.Combine("tmp", "speakers");

    /// <summary>说话人判定 AS-Norm Z-score 阈值配置（按唤醒、播放期打断、连续对话单讲分别设置）。默认各项均为 3.00。</summary>
    public VoiceAssistantSpeakerThresholds Threshold { get; set; } = new(DefaultThreshold);

    /// <summary>当存在 2 个及以上注册用户时，Top-1 相对 Top-2 必须满足的最小 Z-score 分差（防止相近声线串户）。默认 0.65。</summary>
    public float CompetitorMargin { get; set; } = DefaultCompetitorMargin;

    /// <summary>常规确认所需的最低有效语音时长（毫秒）。默认 500。</summary>
    public int MinimumSpeechMs { get; set; } = 500;

    /// <summary>近期说话人匹配先验的有效时长（毫秒，播放期暂停衰减，换人切换归属，陌生人拒绝立即清空）。0 表示关闭；默认 30000。</summary>
    public int RecentSpeakerPriorMs { get; set; } = 30000;

    /// <summary>可选外部 AS-Norm 背景库（VBXC 二进制格式）路径；为空时使用 speaker provider 随模型携带的背景库。</summary>
    public string? AsNormCohortPath { get; set; }

    public string ResolveRegistryDirectory()
    {
        if (string.IsNullOrWhiteSpace(RegistryDirectory))
            throw new InvalidOperationException("Speaker.RegistryDirectory cannot be null or whitespace.");
        return Path.GetFullPath(Path.IsPathRooted(RegistryDirectory) ? RegistryDirectory : Path.Combine(AppContext.BaseDirectory, RegistryDirectory));
    }
}

/// <summary>说话人验证各场景的 AS-Norm Z-score 阈值配置；null 表示采用 <see cref="VoiceAssistantSpeakerOptions.DefaultThreshold"/>。</summary>
public record struct VoiceAssistantSpeakerThresholds
{
    public VoiceAssistantSpeakerThresholds(float? threshold)
    {
        WakeupThreshold = threshold;
        BargeInThreshold = threshold;
        SingleTalkThreshold = threshold;
    }

    public VoiceAssistantSpeakerThresholds(float? wakeupThreshold, float? bargeInThreshold, float? singleTalkThreshold)
    {
        WakeupThreshold = wakeupThreshold;
        BargeInThreshold = bargeInThreshold;
        SingleTalkThreshold = singleTalkThreshold;
    }

    /// <summary>唤醒场景的说话人判定 AS-Norm Z-score 阈值。null 表示采用默认值。</summary>
    public float? WakeupThreshold { get; set; }

    /// <summary>播放期打断（barge-in）场景的说话人判定 AS-Norm Z-score 阈值。null 表示采用默认值。</summary>
    public float? BargeInThreshold { get; set; }

    /// <summary>连续对话单讲场景的说话人判定 AS-Norm Z-score 阈值。null 表示采用默认值。</summary>
    public float? SingleTalkThreshold { get; set; }
}
