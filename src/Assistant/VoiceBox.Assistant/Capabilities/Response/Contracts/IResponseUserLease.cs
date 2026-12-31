using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Capabilities.Response.Adapters;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Core.Services.TtsService.Models;

namespace VoiceBox.Assistant.Capabilities.Response.Contracts;

/// <summary>单次响应期间持有的用户会话租约。</summary>
internal interface IResponseUserLease : IDisposable
{
    ConversationResponseAdapter Adapter { get; }

    AssistantUserIdentity SpeakerInfo { get; }

    ConversationUser ConversationUser { get; }

    TtsSynthesisOptions? TtsOptions { get; }
}
