namespace VoiceBox.Assistant.Api.Configuration;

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
