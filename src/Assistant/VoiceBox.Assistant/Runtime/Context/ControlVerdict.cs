namespace VoiceBox.Assistant.Runtime.Context;

internal readonly record struct ControlVerdict(bool Accepted, bool StateChanged)
{
    public static ControlVerdict Rejected => default;
}
