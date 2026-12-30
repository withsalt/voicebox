namespace VoiceBox.Assistant.Api.Users;

/// <summary>触发声纹验证的交互阶段。</summary>
public enum SpeakerRejectionStage
{
    Wakeup = 0,
    SingleTalk = 1,
    BargeIn = 2,
}
