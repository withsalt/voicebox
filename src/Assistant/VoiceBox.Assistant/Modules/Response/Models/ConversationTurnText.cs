namespace VoiceBox.Assistant.Modules.Response.Models;

internal sealed record ConversationTurnText(string Text, bool EndsTextSegment) : ConversationTurnEvent;
