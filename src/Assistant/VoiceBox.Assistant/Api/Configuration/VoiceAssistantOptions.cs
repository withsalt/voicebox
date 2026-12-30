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

    /// <summary>播放队列排空的额外缓冲毫秒数，加在估算播放时长之后以确保最后一帧出声。</summary>
    public int PlaybackTailBufferMs { get; set; } = 250;

    /// <summary>播放预缓冲（抖动缓冲）毫秒数。0 表示关闭预缓冲；默认 250ms。</summary>
    public int PlaybackPrerollMs { get; set; } = 250;

    /// <summary>是否允许一次唤醒后连续多轮对话。关闭后每轮结束立即回到待唤醒状态。</summary>
    public bool ContinuousConversationEnabled { get; set; } = true;

    /// <summary>连续对话模式下，从最近一次交互起超过该时长无新交互则回到待唤醒。默认 30 秒。</summary>
    public TimeSpan ContinuousConversationIdleTimeout { get; set; } = TimeSpan.FromSeconds(30);

    /// <summary>唤醒门控连续对话模式下用于结束当前对话的词汇。清空列表可关闭结束词功能。</summary>
    public IList<string> EndConversationKeywords { get; set; } = new List<string>
    {
        "再见",
        "拜拜",
        "关机",
        "下次聊",
        "下次再聊",
        "结束对话",
        "停一下",
        "停下来",
    };

    /// <summary>Idle/连续对话态新语音候选需累计的最低时长（毫秒）。与 <see cref="ListeningMinRms"/> 同为 0 时关闭门槛；默认 200ms。</summary>
    public int ListeningMinDurationMs { get; set; } = 200;

    /// <summary>Idle/连续对话态确认新一轮对话所需的最小累积 RMS。默认 0.02；0 表示仅按时长门槛确认。</summary>
    public float ListeningMinRms { get; set; } = 0.02f;

    /// <summary>休眠期间保留最近多少毫秒麦克风音频用于“唤醒词 + 指令”连说回放。默认 2500ms。</summary>
    public int WakeupPreRollMs { get; set; } = 2500;

    /// <summary>可打断回复（barge-in）参数。是否启用由 <c>AddBargeIn(...)</c> 决定。</summary>
    public VoiceAssistantBargeInOptions BargeIn { get; set; } = new();

    /// <summary>多用户说话人验证参数。是否启用由 <c>AddSpeakerVerification(...)</c> 决定。</summary>
    public VoiceAssistantSpeakerOptions Speaker { get; set; } = new();

    /// <summary>多用户槽与上下文隔离参数。</summary>
    public VoiceAssistantUserOptions Users { get; set; } = new();
}
