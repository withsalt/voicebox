namespace VoiceBox.Assistant.Api.Events;

public sealed class AssistantFaultedEventArgs : EventArgs
{
    public required string Component { get; init; }
    public required Exception Exception { get; init; }
}
