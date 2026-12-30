namespace VoiceBox.Assistant.Conversation;

/// <summary>
/// 将已有前情摘要与一批较早的已提交轮次合并压缩为紧凑摘要，用于在控制上下文体积的同时保留历史关键信息。
/// </summary>
public interface IConversationCompactor
{
    Task<string> CompactAsync(ConversationCompactionRequest request, CancellationToken cancellationToken = default);
}
