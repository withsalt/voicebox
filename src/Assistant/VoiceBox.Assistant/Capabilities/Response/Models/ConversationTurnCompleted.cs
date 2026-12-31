namespace VoiceBox.Assistant.Capabilities.Response.Models;

internal sealed record ConversationTurnCompleted(Guid RequestId, string Text) : ConversationTurnEvent;
