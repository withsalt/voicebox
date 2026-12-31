namespace VoiceBox.Assistant.CoreDomain.Models;

internal readonly record struct SpeakerCandidateId(long Value)
{
    public static SpeakerCandidateId None => default;

    public bool IsNone => Value == 0;

    public override string ToString() => Value.ToString();
}
