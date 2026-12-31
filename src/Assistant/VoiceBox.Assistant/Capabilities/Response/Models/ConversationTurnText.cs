namespace VoiceBox.Assistant.Capabilities.Response.Models;

internal sealed record ConversationTurnText(string Text, bool EndsTextSegment) : ConversationTurnEvent;
