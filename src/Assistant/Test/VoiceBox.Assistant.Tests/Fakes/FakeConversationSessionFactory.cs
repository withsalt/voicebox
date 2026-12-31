using System.Collections.Concurrent;
using VoiceBox.Assistant.Conversation.Abstractions;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class FakeConversationSessionFactory(Func<ConversationUser, IConversationSession>? factory = null) : IConversationSessionFactory
{
    public ConcurrentDictionary<string, IConversationSession> SessionsByUserId { get; } = new(StringComparer.Ordinal);
    public ConcurrentQueue<ConversationUser> CreatedUsers { get; } = new();

    public ValueTask<IConversationSession> CreateSessionAsync(ConversationUser user, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(user);
        cancellationToken.ThrowIfCancellationRequested();
        IConversationSession session = factory is not null ? factory(user) : new FakeConversationSession();
        SessionsByUserId[user.UserId] = session;
        CreatedUsers.Enqueue(user);
        return ValueTask.FromResult(session);
    }
}
