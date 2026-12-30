namespace VoiceBox.Assistant.Conversation;

/// <summary>
/// 由 <see cref="IConversationContextProvider"/> 返回的单段附加上下文及其注入位置。
/// </summary>
/// <param name="Content">附加上下文文本；空白字符串表示本轮无附加上下文。</param>
/// <param name="Placement">注入位置。默认 <see cref="ConversationContextPlacement.TurnEphemeral"/> 以保护前缀缓存。</param>
public sealed record ConversationContextFragment(string Content, ConversationContextPlacement Placement = ConversationContextPlacement.TurnEphemeral)
{
    public static ConversationContextFragment Empty { get; } = new(string.Empty);

    public bool IsEmpty => string.IsNullOrWhiteSpace(Content);
}
