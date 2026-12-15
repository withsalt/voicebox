namespace VoiceBox.Assistant.Modules.Response.Models;

internal sealed record ConversationTurnCompleted(Guid RequestId, string Text) : ConversationTurnEvent;
