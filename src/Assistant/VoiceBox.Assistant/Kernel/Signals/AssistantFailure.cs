namespace VoiceBox.Assistant.Kernel.Signals;

internal readonly record struct AssistantFailure(string Code, string Category, string Component, string MessageKey, Exception? Cause = null);
