using System.Runtime.CompilerServices;
using VoiceBox.Assistant.Conversation.Abstractions;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class FakeConversationSession : IConversationSession
{
    public string ConversationId { get; } = "test-conversation";
    public IReadOnlyList<string> ReplyChunks { get; set; } = ["你好，", "我在。"];
    public bool Disposed { get; private set; }

    public async IAsyncEnumerable<ConversationEvent> StreamAsync(
        ConversationRequest request,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        foreach (string chunk in ReplyChunks)
        {
            cancellationToken.ThrowIfCancellationRequested();
            await Task.Yield();
            yield return new ConversationTextDelta(chunk);
        }

        yield return new ConversationCompleted(string.Concat(ReplyChunks));
    }

    public ValueTask DisposeAsync()
    {
        Disposed = true;
        return ValueTask.CompletedTask;
    }
}
