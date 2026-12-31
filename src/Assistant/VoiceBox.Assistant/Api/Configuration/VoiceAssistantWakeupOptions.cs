namespace VoiceBox.Assistant.Api.Configuration;

/// <summary>语音唤醒与连续对话公开配置。</summary>
public sealed class VoiceAssistantWakeupOptions
{
    /// <summary>唤醒前滚回放缓冲时长（有效范围 [0, 60s]）。</summary>
    public TimeSpan PreRoll { get; set; } = TimeSpan.FromMilliseconds(2500);

    /// <summary>唤醒后是否进入连续对话模式。</summary>
    public bool EnableContinuousConversation { get; set; } = true;

    /// <summary>连续对话空闲超时时长；<see cref="TimeSpan.Zero"/> 表示不超时。</summary>
    public TimeSpan IdleTimeout { get; set; } = TimeSpan.FromSeconds(30);

    /// <summary>命中后退出连续对话并回到待唤醒状态的短语集合；清空列表即禁用结束词。</summary>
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
}
