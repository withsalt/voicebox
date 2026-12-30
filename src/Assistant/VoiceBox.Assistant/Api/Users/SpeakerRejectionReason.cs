namespace VoiceBox.Assistant.Api.Users;

/// <summary>脱敏的声纹拒识原因分类（供宿主驱动提示灯、提示音或限流反馈）。</summary>
public enum SpeakerRejectionReason
{
    UnknownSpeaker = 0,
    AmbiguousSpeakerConflict = 1,
    EchoDominated = 2,
    InsufficientSpeech = 3,
    Unavailable = 4,
}
