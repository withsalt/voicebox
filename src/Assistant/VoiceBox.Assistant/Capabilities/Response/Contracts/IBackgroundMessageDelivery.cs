using VoiceBox.Assistant.Conversation.Abstractions;

namespace VoiceBox.Assistant.Capabilities.Response.Contracts;

/// <summary>后台会话结果投递契约，替代裸委托参数。</summary>
internal interface IBackgroundMessageDelivery
{
    Task DeliverAsync(ConversationBackgroundMessage message, CancellationToken cancellationToken);
}
