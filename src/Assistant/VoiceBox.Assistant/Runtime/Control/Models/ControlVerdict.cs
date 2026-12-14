namespace VoiceBox.Assistant.Runtime.Control.Models;

internal readonly record struct ControlVerdict(bool Accepted, bool StateChanged)
{
    public static ControlVerdict Rejected => default;
}
