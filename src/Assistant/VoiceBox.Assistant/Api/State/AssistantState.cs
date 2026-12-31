namespace VoiceBox.Assistant.Api.State;

/// <summary>语音助手的公开生命周期与对话状态。</summary>
public enum AssistantState
{
    Idle = 0,
    Listening = 1,
    Recognizing = 2,
    Thinking = 3,
    Speaking = 4,
    Stopped = 5,
}
