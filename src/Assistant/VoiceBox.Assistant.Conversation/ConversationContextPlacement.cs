namespace VoiceBox.Assistant.Conversation;

/// <summary>
/// 指定上下文片段在模型 prompt 中的注入位置。
/// </summary>
public enum ConversationContextPlacement
{
    /// <summary>
    /// 附加在本轮用户输入前（默认）。不修改 System 消息与历史前缀，以保护本地 KV Cache 与云端 Prefix Cache。
    /// 片段仅进入本轮模型请求，不写入永久对话历史。
    /// </summary>
    TurnEphemeral = 0,

    /// <summary>
    /// 附加在 System 消息末尾。仅适合在整场会话内保持稳定的背景（例如用户核心画像），
    /// 频繁变动会导致前缀缓存失效。
    /// </summary>
    SystemStable = 1,
}
