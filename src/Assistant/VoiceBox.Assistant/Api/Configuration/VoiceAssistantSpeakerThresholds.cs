namespace VoiceBox.Assistant.Api.Configuration;

/// <summary>按交互阶段划分的不可变声纹认证阈值；为 null 时采用 <see cref="VoiceAssistantSpeakerOptions.DefaultThreshold"/>。</summary>
public readonly record struct VoiceAssistantSpeakerThresholds
{
    public VoiceAssistantSpeakerThresholds()
    {
    }

    public VoiceAssistantSpeakerThresholds(float? threshold)
    {
        Wakeup = threshold;
        BargeIn = threshold;
        SingleTalk = threshold;
    }

    public VoiceAssistantSpeakerThresholds(float? wakeup, float? bargeIn, float? singleTalk)
    {
        Wakeup = wakeup;
        BargeIn = bargeIn;
        SingleTalk = singleTalk;
    }

    public float? Wakeup { get; init; }
    public float? BargeIn { get; init; }
    public float? SingleTalk { get; init; }
}
