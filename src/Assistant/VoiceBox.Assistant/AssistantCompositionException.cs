namespace VoiceBox.Assistant;

/// <summary>表示语音助手装配期违反组合契约或一次性构建约束的异常。</summary>
public sealed class AssistantCompositionException : InvalidOperationException
{
    public AssistantCompositionException(string code, string message) : base(message)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(code);
        Code = code;
    }

    public string Code { get; }
}
