namespace VoiceBox.Assistant.Api.Users;

/// <summary>声纹认证拒绝的具体原因。</summary>
public enum SpeakerRejectionReason
{
    UnknownSpeaker = 0,
    AmbiguousSpeakerConflict = 1,
    EchoDominated = 2,
    InsufficientSpeech = 3,
    Unavailable = 4,
}
