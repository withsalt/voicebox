namespace VoiceBox.Core.Services.LlmService.Models;

public sealed record LlmToolCallEvent(string CallId, string ToolName, string ArgumentsJson) : LlmTurnEvent;
