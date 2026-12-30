using VoiceBox.Assistant.Api.Users;

namespace VoiceBox.Assistant.Api.Events;

/// <summary>声纹认证拒绝（未知说话人、声线冲突、回声主导等）时发布的脱敏诊断事件。</summary>
public sealed class SpeakerRejectedEventArgs : EventArgs
{
    public required SpeakerRejectionStage Stage { get; init; }
    public required SpeakerRejectionReason Reason { get; init; }
}
