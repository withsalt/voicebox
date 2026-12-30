namespace VoiceBox.Core.Services.LlmService.Models;

public sealed record LlmTurnTextDelta(string Text, LlmChunkKind Kind = LlmChunkKind.Text) : LlmTurnEvent;
