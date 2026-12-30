namespace VoiceBox.Assistant.Conversation;

/// <summary>
/// 按用户 ID 隔离存储会话上下文快照的持久化契约。
/// 上层可对接本地文件系统（如 <see cref="FileConversationSnapshotStore"/>）、SQLite 或远程数据库。
/// </summary>
public interface IConversationSnapshotStore
{
    /// <summary>读取指定用户的最近会话快照；不存在时返回 null。</summary>
    ValueTask<ConversationSessionSnapshot?> LoadAsync(string userId, CancellationToken cancellationToken = default);

    /// <summary>原子保存指定用户的会话快照。</summary>
    ValueTask SaveAsync(string userId, ConversationSessionSnapshot snapshot, CancellationToken cancellationToken = default);

    /// <summary>删除指定用户的会话快照（不存在时幂等成功）。</summary>
    ValueTask DeleteAsync(string userId, CancellationToken cancellationToken = default);
}
