namespace VoiceBox.Assistant.Api.Users;

/// <summary>当前活跃或焦点用户发生变更的原因。</summary>
public enum ActiveUserChangeReason
{
    Initialized = 0,
    Wakeup = 1,
    SingleTalk = 2,
    BargeIn = 3,
    IdleReset = 5,
}
