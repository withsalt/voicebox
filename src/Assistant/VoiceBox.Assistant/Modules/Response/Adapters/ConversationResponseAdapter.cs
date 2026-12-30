using System.Collections.Concurrent;
using System.Runtime.CompilerServices;
using System.Text;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.Modules.Response.Models;

namespace VoiceBox.Assistant.Modules.Response.Adapters;

/// <summary>
/// Associates each Assistant-driven request with its own id, validates the conversation protocol
/// and exposes the foreground output boundary background playback must not overtake.
/// </summary>
internal sealed class ConversationResponseAdapter
{
    private readonly IConversationSession _conversation;
    private readonly int _sampleRate;
    private readonly int _channels;
    private readonly ConcurrentDictionary<Guid, TaskCompletionSource> _pendingForeground = new();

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
        var boundary = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        _pendingForeground[requestId] = boundary;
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
                        {
                            throw new ConversationProtocolException("The conversation completed update does not match its visible text.");
                        }
                        completedText = completion.Text;
                        break;
                    default:
                        throw new ConversationProtocolException($"Unsupported conversation update '{update?.GetType().Name ?? "null"}'.");
                }
            }

            if (!completed)
            {
                throw new ConversationProtocolException("The conversation ended without a completed update.");
            }

            yield return new ConversationTurnCompleted(requestId, completedText);
        }
        finally
        {
            // A canceled or failed foreground must not strand background playback.
            boundary.TrySetResult();
            _pendingForeground.TryRemove(requestId, out _);
        }
    }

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

    /// <summary>
    /// Completes the foreground output boundary for one request. Called after the generation
    /// completion signal has been published, so background results cannot overtake it.
    /// </summary>
    public void ReleaseForegroundBoundary(Guid requestId)
    {
        if (_pendingForeground.TryGetValue(requestId, out TaskCompletionSource? boundary))
            boundary.TrySetResult();
    }

    public async Task WaitForForegroundBoundaryAsync(Guid requestId, CancellationToken cancellationToken)
    {
        if (_pendingForeground.TryGetValue(requestId, out TaskCompletionSource? boundary))
            await boundary.Task.WaitAsync(cancellationToken).ConfigureAwait(false);
    }
}
