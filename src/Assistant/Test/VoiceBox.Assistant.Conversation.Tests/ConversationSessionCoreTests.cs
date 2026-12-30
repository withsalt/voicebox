using System.Runtime.CompilerServices;
using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.Conversation.Internal;
using VoiceBox.Assistant.Conversation.Internal.Context;
using VoiceBox.Assistant.Conversation.Internal.Execution;
using Xunit;

namespace VoiceBox.Assistant.Conversation.Tests;

public sealed class ConversationSessionCoreTests
{
    [Fact]
    public async Task StreamAsync_WhenCanceledBeforeCommit_AbortsCommitGateAndRollsBackHistory()
    {
        var options = new LlmConversationOptions { SystemPrompt = "system", MaxHistoryTurns = 4 };
        var contextManager = new ConversationContextManager("conv-1", options, null, [], null, null, NullLogger.Instance);
        var commitGate = new TurnCommitGate();
        using var cts = new CancellationTokenSource();
        var executor = new CancelBeforeCommitExecutor(commitGate, cts);
        await using var core = new ConversationSessionCore("conv-1", contextManager, options, [], executor, NullLogger.Instance);

        var request = new ConversationRequest(Guid.NewGuid(), "hello");
        await Assert.ThrowsAnyAsync<OperationCanceledException>(async () =>
        {
            await foreach (ConversationEvent _ in core.StreamAsync(request, cts.Token))
            {
            }
        });

        bool committed = await commitGate.WaitAsync().WaitAsync(TimeSpan.FromSeconds(2));
        Assert.False(committed);
        Assert.Empty(contextManager.GetCommittedTranscriptCopy());
        Assert.Equal(0, contextManager.CommittedResponseTurnCount);
    }

    [Fact]
    public async Task StreamAsync_WhenDisposedBeforeEnumeration_DoesNotThrowCancellationTokenSourceDisposed()
    {
        var options = new LlmConversationOptions { SystemPrompt = "system", MaxHistoryTurns = 4 };
        var contextManager = new ConversationContextManager("conv-2", options, null, [], null, null, NullLogger.Instance);
        var executor = new SimpleExecutor("ok");
        var core = new ConversationSessionCore("conv-2", contextManager, options, [], executor, NullLogger.Instance);

        IAsyncEnumerable<ConversationEvent> stream = core.StreamAsync(new ConversationRequest(Guid.NewGuid(), "hello"));
        await core.DisposeAsync();

        ObjectDisposedException ex = await Assert.ThrowsAsync<ObjectDisposedException>(async () =>
        {
            await foreach (ConversationEvent _ in stream)
            {
            }
        });
        Assert.DoesNotContain("CancellationTokenSource", ex.ObjectName ?? string.Empty, StringComparison.Ordinal);
    }

    [Fact]
    public async Task StreamAsync_SecondEnumeration_ThrowsInvalidOperationException()
    {
        var options = new LlmConversationOptions { SystemPrompt = "system", MaxHistoryTurns = 4 };
        var contextManager = new ConversationContextManager("conv-3", options, null, [], null, null, NullLogger.Instance);
        var executor = new SimpleExecutor("hello back");
        await using var core = new ConversationSessionCore("conv-3", contextManager, options, [], executor, NullLogger.Instance);

        IAsyncEnumerable<ConversationEvent> stream = core.StreamAsync(new ConversationRequest(Guid.NewGuid(), "hi"));
        var events = new List<ConversationEvent>();
        await foreach (ConversationEvent ev in stream)
            events.Add(ev);

        Assert.Collection(
            events,
            first => Assert.Equal("hello back", Assert.IsType<ConversationTextDelta>(first).Text),
            second => Assert.Equal("hello back", Assert.IsType<ConversationCompleted>(second).Text));

        await Assert.ThrowsAsync<InvalidOperationException>(async () =>
        {
            await foreach (ConversationEvent _ in stream)
            {
            }
        });
    }

    private sealed class CancelBeforeCommitExecutor(TurnCommitGate gate, CancellationTokenSource cts) : ITurnExecutor
    {
        public async IAsyncEnumerable<TurnEvent> ExecuteAsync(TurnExecutionContext context, [EnumeratorCancellation] CancellationToken cancellationToken)
        {
            await Task.Yield();
            yield return new TurnTextDelta("working");
            await cts.CancelAsync();
            // Intentionally yield TurnFinished without an executor-side finally abort to verify ConversationSessionCore aborts it.
            yield return new TurnFinished(gate);
        }

        public ValueTask DisposeAsync() => ValueTask.CompletedTask;
    }

    private sealed class SimpleExecutor(string reply) : ITurnExecutor
    {
        public async IAsyncEnumerable<TurnEvent> ExecuteAsync(TurnExecutionContext context, [EnumeratorCancellation] CancellationToken cancellationToken)
        {
            await Task.Yield();
            yield return new TurnTextDelta(reply);
            yield return new TurnFinished();
        }

        public ValueTask DisposeAsync() => ValueTask.CompletedTask;
    }
}
