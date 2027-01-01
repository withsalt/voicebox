namespace VoiceBox.Assistant;

/// <summary>表示语音助手装配期违反组合契约或一次性构建约束的异常。</summary>
public sealed class AssistantException : InvalidOperationException
{
    public AssistantException(string message) : base(message)
    {
    }
}
