namespace VoiceBox.Assistant.CoreDomain.Models;

internal readonly record struct SpeakerPurposeSet(bool Wakeup, bool BargeInCommand, bool SingleTalk)
{
    public static SpeakerPurposeSet None => default;

    public bool Any => Wakeup || BargeInCommand || SingleTalk;
}
