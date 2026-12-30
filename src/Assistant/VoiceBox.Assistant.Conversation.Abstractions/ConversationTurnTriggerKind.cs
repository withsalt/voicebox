namespace VoiceBox.Assistant.Conversation.Abstractions;

/// <summary>触发本轮对话的交互方式。</summary>
public enum ConversationTurnTriggerKind
{
    Normal = 0,
    Wakeup = 1,
    BargeIn = 2,
}
