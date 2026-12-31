namespace VoiceBox.Assistant.Api.Users;

/// <summary>触发声纹拒绝时的对话阶段。</summary>
public enum SpeakerRejectionStage
{
    Wakeup = 0,
    SingleTalk = 1,
    BargeIn = 2,
}
