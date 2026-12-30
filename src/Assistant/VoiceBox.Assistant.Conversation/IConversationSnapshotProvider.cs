namespace VoiceBox.Assistant.Conversation;

/// <summary>
/// 导出会话当前的滚动摘要与活动历史快照，配合 <see cref="ConversationBuilder.RestoreSnapshot"/> 实现跨重启续聊。
/// </summary>
public interface IConversationSnapshotProvider
{
    ConversationSessionSnapshot ExportSnapshot();
}
