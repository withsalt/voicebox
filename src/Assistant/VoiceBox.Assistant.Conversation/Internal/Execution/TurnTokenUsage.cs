namespace VoiceBox.Assistant.Conversation.Internal.Execution;

/// <summary>单次模型调用的实测与估算 prompt token 对照，用于校准内置启发式估算器。</summary>
internal readonly record struct TurnTokenUsage(int PromptTokens, int CompletionTokens, int TotalTokens, int RawEstimatedPromptTokens);
