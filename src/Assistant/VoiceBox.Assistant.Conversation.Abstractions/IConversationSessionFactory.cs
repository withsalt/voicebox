namespace VoiceBox.Assistant.Conversation.Abstractions;

/// <summary>
/// 按用户身份创建独占 <see cref="IConversationSession"/> 的工厂契约。
/// 开启声纹多用户模式时，助手为每个用户槽调用一次（或在休眠淘汰后按需重建），确保不同用户上下文彻底隔离。
/// </summary>
public interface IConversationSessionFactory
{
    /// <summary>为指定用户创建一个独占业务会话实例。返回的会话由调用方管理生命周期并释放。</summary>
    ValueTask<IConversationSession> CreateSessionAsync(ConversationUser user, CancellationToken cancellationToken = default);
}
