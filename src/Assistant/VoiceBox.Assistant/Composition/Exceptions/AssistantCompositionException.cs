namespace VoiceBox.Assistant.Composition.Exceptions;

public class AssistantCompositionException : InvalidOperationException
{
    public string Code { get; }

    public AssistantCompositionException(string code, string message) : base(message)
    {
        Code = code;
    }
}
