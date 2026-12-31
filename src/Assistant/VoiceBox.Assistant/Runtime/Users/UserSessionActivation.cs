using VoiceBox.Assistant.Capabilities.Response.Adapters;
using VoiceBox.Assistant.Conversation.Abstractions;

namespace VoiceBox.Assistant.Runtime.Users;

/// <summary>锁内原子捕获的会话激活快照，确保后台桥接永远看到一致的 (Output, Adapter, SlotToken) 组合（修复 BUG-05(②)）。</summary>
internal readonly record struct UserSessionActivation(
    string UserId,
    IConversationBackgroundOutput BackgroundOutput,
    ConversationResponseAdapter Adapter,
    CancellationToken SlotToken);
