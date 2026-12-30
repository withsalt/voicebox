namespace VoiceBox.Core.Services.LlmService.Models;

public sealed record LlmTurnCompletedEvent(int PromptTokens = 0, int CompletionTokens = 0, int TotalTokens = 0) : LlmTurnEvent;
