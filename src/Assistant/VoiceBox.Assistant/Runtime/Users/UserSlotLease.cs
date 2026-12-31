using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Capabilities.Response.Adapters;
using VoiceBox.Assistant.Capabilities.Response.Contracts;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Core.Services.TtsService.Models;

namespace VoiceBox.Assistant.Runtime.Users;

/// <summary>
/// 幂等引用类型用户会话租约（修复 BUG-05(①)）：通过 <see cref="Interlocked.Exchange"/> 保证重复或并发释放只归还一次计数。
/// </summary>
internal sealed class UserSlotLease : IResponseUserLease
{
    private readonly IUserSlotLeaseOwner _owner;
    private int _released;

    internal UserSlotLease(
        IUserSlotLeaseOwner owner,
        ConversationResponseAdapter adapter,
        AssistantUserIdentity speakerInfo,
        ConversationUser conversationUser,
        TtsSynthesisOptions? ttsOptions)
    {
        _owner = owner ?? throw new ArgumentNullException(nameof(owner));
        Adapter = adapter ?? throw new ArgumentNullException(nameof(adapter));
        SpeakerInfo = speakerInfo ?? throw new ArgumentNullException(nameof(speakerInfo));
        ConversationUser = conversationUser ?? throw new ArgumentNullException(nameof(conversationUser));
        TtsOptions = ttsOptions;
    }

    public ConversationResponseAdapter Adapter { get; }

    public AssistantUserIdentity SpeakerInfo { get; }

    public ConversationUser ConversationUser { get; }

    public TtsSynthesisOptions? TtsOptions { get; }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _released, 1) != 0)
            return;

        _owner.ReleaseLease();
    }
}
