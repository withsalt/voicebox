namespace VoiceBox.Assistant.Conversation.Abstractions;

/// <summary>后台异步消息的隐私敏感级别，供多用户助手控制跨用户播报隔离。</summary>
public enum BackgroundMessageSensitivity
{
    /// <summary>仅归属用户本人活跃时可直接外放，否则暂存该用户待播盒。</summary>
    Private = 0,

    /// <summary>不涉及个人隐私，可在任意空闲窗口播报。</summary>
    Public = 1,
}
