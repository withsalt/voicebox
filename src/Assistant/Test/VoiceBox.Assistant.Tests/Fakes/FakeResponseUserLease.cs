using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Capabilities.Response.Adapters;
using VoiceBox.Assistant.Capabilities.Response.Contracts;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Core.Services.TtsService.Models;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class FakeResponseUserLease(
    ConversationResponseAdapter adapter,
    AssistantUserIdentity speakerInfo,
    ConversationUser conversationUser,
    TtsSynthesisOptions? ttsOptions = null) : IResponseUserLease
{
    public ConversationResponseAdapter Adapter { get; } = adapter;

    public AssistantUserIdentity SpeakerInfo { get; } = speakerInfo;

    public ConversationUser ConversationUser { get; } = conversationUser;

    public TtsSynthesisOptions? TtsOptions { get; } = ttsOptions;

    public bool IsDisposed { get; private set; }

    public void Dispose() => IsDisposed = true;
}
