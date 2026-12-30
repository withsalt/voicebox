using VoiceBox.Assistant.Conversation.Abstractions.Tools;

namespace VoiceBox.Assistant.Conversation;

internal readonly record struct ToolRegistration(IConversationTool Tool, bool Owned);
