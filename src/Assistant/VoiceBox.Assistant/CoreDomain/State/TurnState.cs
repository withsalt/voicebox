using VoiceBox.Assistant.Api.State;

namespace VoiceBox.Assistant.CoreDomain.State;

/// <summary>对话控制面纯状态机输入/输出不可变值记录。</summary>
internal sealed record TurnState
{
    public static TurnState Initial { get; } = new();

    public AssistantState ConversationState { get; init; } = AssistantState.Idle;

    public AssistantWakeMode WakeMode { get; init; } = AssistantWakeMode.Disabled;

    public long TurnId { get; init; }

    public long NextTurnOrdinal { get; init; } = 1;

    public string? ActiveUserId { get; init; }

    public TurnUserAuthSource AuthSource { get; init; }

    public string? SessionFocusUserId { get; init; }

    public TurnAuthorizationStatus Authorization { get; init; } = TurnAuthorizationStatus.NotRequired;

    public bool IsPlaybackBargeIn { get; init; }

    public TurnOnceFlags CompletedFlags { get; init; } = TurnOnceFlags.None;

    public bool IsAuthorizationDenied
        => Authorization is TurnAuthorizationStatus.DeniedMismatch
            or TurnAuthorizationStatus.DeniedInsufficientEvidence
            or TurnAuthorizationStatus.DeniedUnavailable;

    public bool AllowsSpeakingPreview(long turnId)
        => turnId > 0
            && TurnId == turnId
            && ConversationState is AssistantState.Listening or AssistantState.Recognizing
            && Authorization is TurnAuthorizationStatus.NotRequired or TurnAuthorizationStatus.Authorized;
}
