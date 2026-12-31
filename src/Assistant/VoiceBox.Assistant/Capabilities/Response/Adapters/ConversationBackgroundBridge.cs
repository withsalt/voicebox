using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Capabilities.Response.Contracts;
using VoiceBox.Assistant.Conversation.Abstractions;

namespace VoiceBox.Assistant.Capabilities.Response.Adapters;

/// <summary>
/// 消费单用户会话在前台流结束后产生的后台结果，等待其前台边界释放后再交由 <see cref="IBackgroundMessageDelivery"/> 投递。
/// </summary>
internal sealed class ConversationBackgroundBridge(
    IConversationBackgroundOutput output,
    ConversationResponseAdapter conversation,
    IBackgroundMessageDelivery delivery,
    ILogger logger)
{
    private readonly IConversationBackgroundOutput _output = output ?? throw new ArgumentNullException(nameof(output));
    private readonly ConversationResponseAdapter _conversation = conversation ?? throw new ArgumentNullException(nameof(conversation));
    private readonly IBackgroundMessageDelivery _delivery = delivery ?? throw new ArgumentNullException(nameof(delivery));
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
                    _logger.LogWarning("Dropping a background conversation message from another session: {ConversationId}.", message.ConversationId);
                    continue;
                }

                try
                {
                    await _conversation.WaitForForegroundBoundaryAsync(message.OriginatingRequestId, cancellationToken).ConfigureAwait(false);
                    await _delivery.DeliverAsync(message, cancellationToken).ConfigureAwait(false);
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
