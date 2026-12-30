using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Conversation.Abstractions;

namespace VoiceBox.Assistant.Modules.Response.Adapters;

/// <summary>
/// Consumes results one user conversation produces after a request's foreground stream ended,
/// awaits its foreground boundary, and hands the message to the user slot delivery callback
/// (which enforces multi-user background privacy gating before playback).
/// </summary>
internal sealed class ConversationBackgroundBridge(
    IConversationBackgroundOutput output,
    ConversationResponseAdapter conversation,
    Func<ConversationBackgroundMessage, CancellationToken, Task> deliverAsync,
    ILogger logger)
{
    private readonly IConversationBackgroundOutput _output = output ?? throw new ArgumentNullException(nameof(output));
    private readonly ConversationResponseAdapter _conversation = conversation ?? throw new ArgumentNullException(nameof(conversation));
    private readonly Func<ConversationBackgroundMessage, CancellationToken, Task> _deliverAsync =
        deliverAsync ?? throw new ArgumentNullException(nameof(deliverAsync));
    private readonly ILogger _logger = logger ?? throw new ArgumentNullException(nameof(logger));

    public async Task RunAsync(CancellationToken cancellationToken)
    {
        try
        {
            await foreach (ConversationBackgroundMessage message in _output
                .ReadBackgroundMessagesAsync(cancellationToken)
                .WithCancellation(cancellationToken)
                .ConfigureAwait(false))
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (string.IsNullOrWhiteSpace(message.Text))
                    continue;
                if (!string.Equals(message.ConversationId, _conversation.ConversationId, StringComparison.Ordinal))
                {
                    _logger.LogWarning(
                        "Dropping a background conversation message from another session: {ConversationId}.",
                        message.ConversationId);
                    continue;
                }

                try
                {
                    await _conversation.WaitForForegroundBoundaryAsync(
                        message.OriginatingRequestId,
                        cancellationToken).ConfigureAwait(false);
                    await _deliverAsync(message, cancellationToken).ConfigureAwait(false);
                }
                catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
                {
                    return;
                }
                catch (Exception exception)
                {
                    _logger.LogError(
                        exception,
                        "Background conversation delivery failed for request {RequestId} (user={UserId}).",
                        message.OriginatingRequestId,
                        message.UserId);
                }
            }
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
        }
    }
}
