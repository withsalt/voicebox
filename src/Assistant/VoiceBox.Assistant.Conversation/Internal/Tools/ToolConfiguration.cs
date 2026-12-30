using VoiceBox.Assistant.Conversation.Abstractions.Tools;

namespace VoiceBox.Assistant.Conversation;

internal sealed record ToolConfiguration(
    IReadOnlyList<ToolRegistration> Tools,
    IReadOnlyList<ToolProviderRegistration> Providers,
    IConversationToolApprovalPolicy? ApprovalPolicy,
    ConversationToolOptions Options);
