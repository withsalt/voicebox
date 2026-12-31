namespace VoiceBox.Assistant.CoreDomain.State;

/// <summary>结构化致命故障记录。</summary>
internal readonly record struct AssistantFailure(string Code, string Category, string Component, string MessageKey, Exception? Cause = null);
