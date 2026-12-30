namespace VoiceBox.Assistant.Api.Users;

/// <summary>当前活跃用户槽切换的触发原因。</summary>
public enum ActiveUserChangeReason
{
    Initialized = 0,
    Wakeup = 1,
    SingleTalk = 2,
    BargeIn = 3,
    BackgroundMessage = 4,
    IdleReset = 5,
}
