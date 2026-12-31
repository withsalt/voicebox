namespace VoiceBox.Assistant.Runtime.Users;

/// <summary>后台消息投递四态结果，彻底区分播完、重试暂存、播中打断与停机取消（修复 BUG-09）。</summary>
internal enum BackgroundDeliveryOutcome : byte
{
    Played,
    HeldForRetry,
    Interrupted,
    Cancelled,
}
