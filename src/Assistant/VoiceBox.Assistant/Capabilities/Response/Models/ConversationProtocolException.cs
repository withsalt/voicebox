namespace VoiceBox.Assistant.Capabilities.Response.Models;

internal sealed class ConversationProtocolException(string message) : InvalidOperationException(message);
