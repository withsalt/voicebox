namespace VoiceBox.Assistant.Api.Configuration;

/// <summary>语音助手运行期公开配置。所有嵌套能力配置对象均为只读容器引用，通过属性直接修改。</summary>
public sealed class VoiceAssistantOptions
{
    /// <summary>流式文本切句送入 TTS 的最小字数。</summary>
    public int MinSentenceChars { get; set; } = 8;

    /// <summary>默认 TTS 音色；为 null 时采用合成服务默认音色。</summary>
    public string? TtsVoice { get; set; }

    /// <summary>默认 TTS 语速倍率（1.0 为正常语速）；为 null 时采用合成服务默认语速。</summary>
    public float? TtsSpeed { get; set; }

    /// <summary>播放结束后的尾部保护缓冲时长。</summary>
    public TimeSpan PlaybackTailBuffer { get; set; } = TimeSpan.FromMilliseconds(250);

    /// <summary>播放前的预缓冲时长；设为 <see cref="TimeSpan.Zero"/> 可关闭预缓冲。</summary>
    public TimeSpan PlaybackPreRoll { get; set; } = TimeSpan.FromMilliseconds(250);

    /// <summary>监听态确认有效说话的最小持续时长；与 <see cref="ListeningMinRms"/> 同为 0 时关闭门槛。</summary>
    public TimeSpan ListeningMinDuration { get; set; } = TimeSpan.FromMilliseconds(200);

    /// <summary>监听态确认有效说话的最小 RMS 能量阈值；0 表示仅按时长确认。</summary>
    public float ListeningMinRms { get; set; } = 0.02f;

    public VoiceAssistantWakeupOptions Wakeup { get; } = new();

    public VoiceAssistantBargeInOptions BargeIn { get; } = new();

    public VoiceAssistantSpeakerOptions Speaker { get; } = new();

    public VoiceAssistantUserOptions Users { get; } = new();
}
