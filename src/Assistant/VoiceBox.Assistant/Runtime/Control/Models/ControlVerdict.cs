namespace VoiceBox.Assistant.Runtime.Control.Models;

internal readonly record struct ControlVerdict(bool Accepted, bool StateChanged, long PublicationSequence)
{
    public static ControlVerdict Rejected => default;
}
