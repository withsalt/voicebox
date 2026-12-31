using System.Runtime.CompilerServices;
using VoiceBox.Assistant.Conversation.Abstractions;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class ScriptedConversationSession(string conversationId = "conv-test") : IConversationSession
{
    public string ConversationId { get; } = conversationId;

    public Func<ConversationRequest, CancellationToken, IAsyncEnumerable<ConversationEvent>>? StreamHandler { get; set; }

    public IAsyncEnumerable<ConversationEvent> StreamAsync(ConversationRequest request, CancellationToken cancellationToken = default)
        => StreamHandler is not null ? StreamHandler(request, cancellationToken) : DefaultStreamAsync(request, cancellationToken);

    public ValueTask DisposeAsync() => ValueTask.CompletedTask;

    private static async IAsyncEnumerable<ConversationEvent> DefaultStreamAsync(
        ConversationRequest request,
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        await Task.Yield();
        cancellationToken.ThrowIfCancellationRequested();
        string reply = $"回复:{request.Text}";
        yield return new ConversationTextDelta(reply);
        yield return new ConversationCompleted(reply);
    }
}
