namespace VoiceBox.Assistant.Api.Configuration;

/// <summary>本人说话人验证参数（真因果流式编码 + AS-Norm Z-score）。是否启用由 <c>AddSpeakerVerification(...)</c> 决定。</summary>
public sealed class VoiceAssistantSpeakerOptions
{
    /// <summary>默认常规判定 AS-Norm Z-score 阈值。</summary>
    public const float DefaultThreshold = 3.00f;

    /// <summary>本人 profile（owner-speaker-profile-v4）文件。相对路径以 <see cref="AppContext.BaseDirectory"/> 为基准。</summary>
    public string ProfilePath { get; set; } = Path.Combine("tmp", "owner-speaker-v4.json");

    /// <summary>本人判定 AS-Norm Z-score 阈值配置（按唤醒、播放期打断、连续对话单讲分别设置）。默认各项均为 3.00。</summary>
    public VoiceAssistantSpeakerThresholds Threshold { get; set; } = new(DefaultThreshold);

    /// <summary>常规确认所需的最低有效语音时长（毫秒）。默认 500。</summary>
    public int MinimumSpeechMs { get; set; } = 500;

    /// <summary>近期本人匹配先验的有效时长（毫秒，播放期暂停衰减，非本人拒绝立即清空）。0 表示关闭；默认 30000。</summary>
    public int RecentOwnerPriorMs { get; set; } = 30000;

    /// <summary>可选外部 AS-Norm 背景库（VBXC 二进制格式）路径；为空时使用 speaker provider 随模型携带的背景库。</summary>
    public string? AsNormCohortPath { get; set; }

    public string ResolveProfilePath()
    {
        if (string.IsNullOrWhiteSpace(ProfilePath))
            throw new InvalidOperationException("Speaker.ProfilePath cannot be null or whitespace.");
        return Path.GetFullPath(Path.IsPathRooted(ProfilePath) ? ProfilePath : Path.Combine(AppContext.BaseDirectory, ProfilePath));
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

    /// <summary>唤醒场景的本人判定 AS-Norm Z-score 阈值。null 表示采用默认值。</summary>
    public float? WakeupThreshold { get; set; }

    /// <summary>播放期打断（barge-in）场景的本人判定 AS-Norm Z-score 阈值。null 表示采用默认值。</summary>
    public float? BargeInThreshold { get; set; }

    /// <summary>连续对话单讲场景的本人判定 AS-Norm Z-score 阈值。null 表示采用默认值。</summary>
    public float? SingleTalkThreshold { get; set; }
}
