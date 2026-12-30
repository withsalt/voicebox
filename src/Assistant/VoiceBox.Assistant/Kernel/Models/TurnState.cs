using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;

namespace VoiceBox.Assistant.Kernel.Models;

/// <summary>
/// Immutable reference-class turn state snapshot. Must remain a reference type to support lock-free
/// <see cref="Volatile.Read{T}"/> publication and <see cref="object.ReferenceEquals"/> wait-free change checks.
/// </summary>
internal sealed record TurnState
{
    public AssistantState ConversationState { get; init; } = AssistantState.Idle;
    public AssistantWakeMode WakeMode { get; init; } = AssistantWakeMode.Disabled;
    public long TurnId { get; init; }
    public long NextTurnOrdinal { get; init; } = 1;

    /// <summary>本轮已确定的用户槽 ID；单讲待声纹裁决（PendingSpeaker）期间为 null。</summary>
    public string? ActiveUserId { get; init; }

    /// <summary>本轮用户身份绑定的来源。</summary>
    public TurnUserAuthSource AuthSource { get; init; }

    /// <summary>当前会话焦点用户 ID（最近一次已认证/激活的用户；开启声纹回到待唤醒时清空以保护私密后台消息）。</summary>
    public string? SessionFocusUserId { get; init; }

    /// <summary>Single-talk parallel speaker authorization status (NotRequired when disabled or already authorized).</summary>
    public TurnAuthorizationStatus Authorization { get; init; } = TurnAuthorizationStatus.NotRequired;

    /// <summary>True when the current Listening/Recognizing turn originated from an accepted playback barge-in.</summary>
    public bool IsPlaybackBargeIn { get; init; }

    /// <summary>Per-turn bitmask enforcing EO-18 (at most once per stage per turn).</summary>
    public TurnOnceFlags CompletedFlags { get; init; } = TurnOnceFlags.None;

    public bool IsAuthorizationDenied
        => Authorization is TurnAuthorizationStatus.DeniedMismatch or TurnAuthorizationStatus.DeniedInsufficientEvidence or TurnAuthorizationStatus.DeniedUnavailable;

    public bool AllowsSpeakingPreview(long turnId)
        => turnId > 0 &&
           TurnId == turnId &&
           ConversationState is AssistantState.Listening or AssistantState.Recognizing &&
           Authorization is TurnAuthorizationStatus.NotRequired or TurnAuthorizationStatus.Authorized;

    public static TurnState Initial { get; } = new();
}
