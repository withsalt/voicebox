namespace VoiceBox.Assistant.Api.Configuration;

/// <summary>唤醒词与唤醒后连续对话运行参数。是否启用由 <c>AddWakeup(...)</c> 决定。</summary>
public sealed class VoiceAssistantWakeupOptions
{
    /// <summary>休眠期间保留最近多少时长麦克风音频用于“唤醒词 + 指令”连说回放。默认 2.5 秒。</summary>
    public TimeSpan PreRoll { get; set; } = TimeSpan.FromMilliseconds(2500);

    /// <summary>是否允许一次唤醒后连续多轮对话。关闭后每轮结束立即回到待唤醒状态。</summary>
    public bool EnableContinuousConversation { get; set; } = true;

    /// <summary>连续对话模式下，从最近一次交互起超过该时长无新交互则回到待唤醒。默认 30 秒。</summary>
    public TimeSpan IdleTimeout { get; set; } = TimeSpan.FromSeconds(30);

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
}
