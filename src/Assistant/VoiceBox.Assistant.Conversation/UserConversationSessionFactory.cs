using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Core.Services.LlmService;

namespace VoiceBox.Assistant.Conversation;

/// <summary>
/// 默认多用户会话工厂：为每个 <see cref="ConversationUser"/> 构建独立且强绑定 <c>UserId</c> 的
/// <see cref="IConversationSession"/>，可选自动注入 <see cref="UserIdentityContextProvider"/> 与按用户隔离的
/// <see cref="IConversationSnapshotStore"/> 恢复/保存。
/// </summary>
public sealed class UserConversationSessionFactory : IConversationSessionFactory
{
    private readonly IStreamingLlmService _llm;
    private readonly Action<ConversationUser, ConversationBuilder>? _configure;
    private readonly IConversationSnapshotStore? _snapshotStore;
    private readonly ILoggerFactory? _loggerFactory;
    private readonly bool _injectUserIdentity;

    public UserConversationSessionFactory(
        IStreamingLlmService llm,
        Action<ConversationUser, ConversationBuilder>? configure = null,
        IConversationSnapshotStore? snapshotStore = null,
        ILoggerFactory? loggerFactory = null,
        bool injectUserIdentity = true)
    {
        _llm = llm ?? throw new ArgumentNullException(nameof(llm));
        _configure = configure;
        _snapshotStore = snapshotStore;
        _loggerFactory = loggerFactory;
        _injectUserIdentity = injectUserIdentity;
    }

    public async ValueTask<IConversationSession> CreateSessionAsync(ConversationUser user, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(user);
        cancellationToken.ThrowIfCancellationRequested();

        var builder = new ConversationBuilder(_llm)
            .UseConversationId($"user:{user.UserId}")
            .BindUser(user.UserId);

        if (_loggerFactory is not null)
            builder.UseLoggerFactory(_loggerFactory);

        if (_injectUserIdentity)
            builder.AddUserIdentityContext();

        if (_snapshotStore is not null)
        {
            ConversationSessionSnapshot? snapshot = await _snapshotStore.LoadAsync(user.UserId, cancellationToken).ConfigureAwait(false);
            if (snapshot is not null)
                builder.RestoreSnapshot(snapshot);
            builder.UseSnapshotStore(_snapshotStore, user.UserId);
        }

        _configure?.Invoke(user, builder);
        return builder.Build();
    }
}
