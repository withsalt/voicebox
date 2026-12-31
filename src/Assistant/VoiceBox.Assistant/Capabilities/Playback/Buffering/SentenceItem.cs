namespace VoiceBox.Assistant.Capabilities.Playback.Buffering;

/// <summary>待合成短句及其可选语音边界完成信号。</summary>
internal readonly record struct SentenceItem(string? Text, TaskCompletionSource? Completion);
