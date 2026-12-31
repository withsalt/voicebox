using System.Runtime.CompilerServices;
using System.Threading.Channels;
using VoiceBox.Assistant.Conversation.Abstractions;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class ScriptedBackgroundOutput : IConversationBackgroundOutput
{
    private readonly Channel<ConversationBackgroundMessage> _channel = Channel.CreateUnbounded<ConversationBackgroundMessage>();

    public Task StartAsync(CancellationToken ct = default) => Task.CompletedTask;

    public Task StopAsync() => Task.CompletedTask;

    public ValueTask WriteAsync(ConversationBackgroundMessage message) => _channel.Writer.WriteAsync(message);

    public void Complete() => _channel.Writer.TryComplete();

    public async IAsyncEnumerable<ConversationBackgroundMessage> ReadBackgroundMessagesAsync([EnumeratorCancellation] CancellationToken ct = default)
    {
        await foreach (ConversationBackgroundMessage message in _channel.Reader.ReadAllAsync(ct).ConfigureAwait(false))
            yield return message;
    }
}