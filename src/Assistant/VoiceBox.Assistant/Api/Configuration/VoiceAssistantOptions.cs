namespace VoiceBox.Assistant.Api.Configuration;

/// <summary>语音助手运行参数。</summary>
public sealed class VoiceAssistantOptions
{
    /// <summary>切句最小字数。LLM 流必须累积到该长度且命中标点才会切出一句喂给 TTS。</summary>
    public int MinSentenceChars { get; set; } = 8;

    /// <summary>指定 TTS 音色。null 表示用 TTS 服务的默认音色。</summary>
    public string? TtsVoice { get; set; }

    /// <summary>指定 TTS 语速倍率。null 表示用 TTS 服务的默认语速；1.0 表示正常语速。</summary>
    public float? TtsSpeed { get; set; }

    /// <summary>播放队列排空的额外缓冲时长，加在估算播放时长之后以确保最后一帧出声。默认 250ms。</summary>
    public TimeSpan PlaybackTailBuffer { get; set; } = TimeSpan.FromMilliseconds(250);

    /// <summary>播放预缓冲（抖动缓冲）时长。<see cref="TimeSpan.Zero"/> 表示关闭预缓冲；默认 250ms。</summary>
    public TimeSpan PlaybackPreRoll { get; set; } = TimeSpan.FromMilliseconds(250);

    /// <summary>Idle/连续对话态新语音候选需累计的最低时长。与 <see cref="ListeningMinRms"/> 同为 0 时关闭门槛；默认 200ms。</summary>
    public TimeSpan ListeningMinDuration { get; set; } = TimeSpan.FromMilliseconds(200);

    /// <summary>Idle/连续对话态确认新一轮对话所需的最小累积 RMS。默认 0.02；0 表示仅按时长门槛确认。</summary>
    public float ListeningMinRms { get; set; } = 0.02f;

    /// <summary>唤醒词与唤醒后连续对话参数。是否启用由 <c>AddWakeup(...)</c> 决定。</summary>
    public VoiceAssistantWakeupOptions Wakeup { get; set; } = new();

    /// <summary>可打断回复（barge-in）参数。是否启用由 <c>AddBargeIn(...)</c> 决定。</summary>
    public VoiceAssistantBargeInOptions BargeIn { get; set; } = new();

    /// <summary>多用户说话人验证参数。是否启用由 <c>AddSpeakerVerification(...)</c> 决定。</summary>
    public VoiceAssistantSpeakerOptions Speaker { get; set; } = new();

    /// <summary>多用户槽与上下文隔离参数。</summary>
    public VoiceAssistantUserOptions Users { get; set; } = new();
}
