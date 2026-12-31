namespace VoiceBox.Assistant.Api.State;

/// <summary>语音助手当前的唤醒与连续对话模式。</summary>
public enum AssistantWakeMode
{
    Disabled = 0,
    WaitingForWakeWord = 1,
    ContinuousConversation = 2,
}
