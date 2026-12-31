using System.Collections.Concurrent;
using System.Runtime.CompilerServices;
using System.Text;
using VoiceBox.Assistant.Capabilities.Response.Models;
using VoiceBox.Assistant.Conversation.Abstractions;

namespace VoiceBox.Assistant.Capabilities.Response.Adapters;

/// <summary>
/// 关联每次助手发起的对话请求 ID、严格校验对话流式协议并维护前台输出边界，防止后台播报抢跑超车。
/// </summary>
internal sealed class ConversationResponseAdapter
{
    private readonly IConversationSession _conversation;
    private readonly int _sampleRate;
    private readonly int _channels;
    private readonly ConcurrentDictionary<Guid, ForegroundBoundaryState> _pendingForeground = new();

    public ConversationResponseAdapter(IConversationSession conversation, int sampleRate, int channels)
    {
        _conversation = conversation ?? throw new ArgumentNullException(nameof(conversation));
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sampleRate);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(channels);
        _sampleRate = sampleRate;
        _channels = channels;
    }

    public string ConversationId => _conversation.ConversationId;

    public async IAsyncEnumerable<ConversationTurnEvent> StreamAsync(
        string text,
        ReadOnlyMemory<float> audio,
        [EnumeratorCancellation] CancellationToken cancellationToken,
        ConversationUser? user = null,
        ConversationTurnMetadata? metadata = null)
    {
        Guid requestId = Guid.NewGuid();
        var state = new ForegroundBoundaryState();
        _pendingForeground[requestId] = state;
        bool completed = false;
        string completedText = string.Empty;
        var visible = new StringBuilder();
        try
        {
            ConversationAudio? snapshot = audio.IsEmpty ? null : ConversationAudio.FromOwned(audio, _sampleRate, _channels);
            await foreach (ConversationEvent update in _conversation
                .StreamAsync(new ConversationRequest(requestId, text, snapshot, user, metadata), cancellationToken)
                .WithCancellation(cancellationToken)
                .ConfigureAwait(false))
            {
                cancellationToken.ThrowIfCancellationRequested();
                switch (update)
                {
                    case ConversationThinkingDelta thinking:
                        if (completed)
                            throw new ConversationProtocolException("The conversation emitted thinking after its completed update.");
                        if (!string.IsNullOrEmpty(thinking.Text))
                            yield return new ConversationTurnThinking(thinking.Text);
                        break;
                    case ConversationTextDelta delta:
                        if (completed)
                            throw new ConversationProtocolException("The conversation emitted text after its completed update.");
                        if (!string.IsNullOrEmpty(delta.Text))
                        {
                            visible.Append(delta.Text);
                            yield return new ConversationTurnText(delta.Text, delta.EndsTextSegment);
                        }
                        break;
                    case ConversationCompleted completion:
                        if (completed)
                            throw new ConversationProtocolException("The conversation emitted more than one completed update.");
                        completed = true;
                        if (!EqualsStringBuilder(visible, completion.Text))
                            throw new ConversationProtocolException("The conversation completed update does not match its visible text.");
                        completedText = completion.Text;
                        break;
                    default:
                        throw new ConversationProtocolException($"Unsupported conversation update '{update?.GetType().Name ?? "null"}'.");
                }
            }

            cancellationToken.ThrowIfCancellationRequested();
            if (!completed)
                throw new ConversationProtocolException("The conversation ended without a completed update.");

            yield return new ConversationTurnCompleted(requestId, completedText);
        }
        finally
        {
            state.Boundary.TrySetResult();
            _pendingForeground.TryRemove(requestId, out _);
        }
    }

    public void ReleaseForegroundBoundary(Guid requestId)
    {
        if (_pendingForeground.TryGetValue(requestId, out ForegroundBoundaryState? state))
            state.Boundary.TrySetResult();
    }

    public async Task WaitForForegroundBoundaryAsync(Guid requestId, CancellationToken cancellationToken)
    {
        if (_pendingForeground.TryGetValue(requestId, out ForegroundBoundaryState? state))
        {
            state.WaiterEntered.TrySetResult();
            await state.Boundary.Task.WaitAsync(cancellationToken).ConfigureAwait(false);
        }
    }

    internal Task WaitForBoundaryWaiterAsync(Guid requestId, CancellationToken cancellationToken)
        => _pendingForeground.TryGetValue(requestId, out ForegroundBoundaryState? state)
            ? state.WaiterEntered.Task.WaitAsync(cancellationToken)
            : Task.CompletedTask;

    private static bool EqualsStringBuilder(StringBuilder builder, string? expected)
    {
        if (expected is null || builder.Length != expected.Length)
            return false;

        ReadOnlySpan<char> expectedSpan = expected.AsSpan();
        int offset = 0;
        foreach (ReadOnlyMemory<char> chunk in builder.GetChunks())
        {
            if (!chunk.Span.SequenceEqual(expectedSpan.Slice(offset, chunk.Length)))
                return false;
            offset += chunk.Length;
        }

        return offset == expectedSpan.Length;
    }

    private sealed class ForegroundBoundaryState
    {
        public TaskCompletionSource Boundary { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);
        public TaskCompletionSource WaiterEntered { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);
    }
}
