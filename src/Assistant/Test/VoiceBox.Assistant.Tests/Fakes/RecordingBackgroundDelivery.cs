using VoiceBox.Assistant.Capabilities.Response.Contracts;
using VoiceBox.Assistant.Conversation.Abstractions;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class RecordingBackgroundDelivery : IBackgroundMessageDelivery
{
    private readonly Lock _sync = new();
    private readonly List<ConversationBackgroundMessage> _delivered = [];

    public TaskCompletionSource FirstDelivered { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);

    public IReadOnlyList<ConversationBackgroundMessage> Delivered
    {
        get { lock (_sync) return [.. _delivered]; }
    }

    public Task DeliverAsync(ConversationBackgroundMessage message, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        lock (_sync)
            _delivered.Add(message);
        FirstDelivered.TrySetResult();
        return Task.CompletedTask;
    }
}
