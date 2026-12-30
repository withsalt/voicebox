namespace VoiceBox.Assistant.Conversation.Abstractions;

/// <summary>单轮请求的只读运行期元信息（不进入持久化历史，仅供上下文提供者或审计参考）。</summary>
public sealed record ConversationTurnMetadata(
    ConversationTurnTriggerKind TriggerKind = ConversationTurnTriggerKind.Normal,
    float? VerificationScoreZ = null,
    DateTimeOffset? TimestampUtc = null);
