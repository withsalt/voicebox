namespace VoiceBox.Assistant.Api.Events;

/// <summary>播放期打断被确认接受时的强类型原因。</summary>
public enum BargeInAcceptReason
{
    SpeakerMatch = 0,
    AudioConfirmed = 1,
}
