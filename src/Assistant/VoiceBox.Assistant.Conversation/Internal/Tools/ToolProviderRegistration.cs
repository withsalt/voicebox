using VoiceBox.Assistant.Conversation.Abstractions.Tools;

namespace VoiceBox.Assistant.Conversation;

internal readonly record struct ToolProviderRegistration(IConversationToolProvider Provider, bool Owned);
