using VoiceBox.Assistant.Api.State;

namespace VoiceBox.Assistant.CoreDomain.State;

/// <summary>
/// 语音助手全生命周期单一权威不可变快照。
/// 合并生命周期阶段、正交粘性故障、对话状态、唤醒模式、回合投影、乐观版本号与焦点用户。
/// </summary>
internal sealed record AssistantSnapshot
{
    public static AssistantSnapshot Initial { get; } = new();

    public LifecyclePhase Phase { get; init; } = LifecyclePhase.Created;

    public AssistantFailure? Fault { get; init; }

    public long TurnVersion { get; init; }

    public AssistantState ConversationState { get; init; } = AssistantState.Idle;

    public AssistantWakeMode WakeMode { get; init; } = AssistantWakeMode.Disabled;

    public long NextTurnOrdinal { get; init; } = 1;

    public ActiveTurnSnapshot ActiveTurn { get; init; } = ActiveTurnSnapshot.Empty;

    public string? SessionFocusUserId { get; init; }

    public bool HasFault => Fault.HasValue;

    public AssistantState PublicState => Phase is LifecyclePhase.Stopped or LifecyclePhase.Disposed ? AssistantState.Stopped : ConversationState;

    /// <summary>Starting（启动期事件排空）与 Running 暴露当前唤醒模式；未启动与停机/释放期恒为 <see cref="AssistantWakeMode.Disabled"/>。</summary>
    public AssistantWakeMode PublicWakeMode => Phase is LifecyclePhase.Starting or LifecyclePhase.Running ? WakeMode : AssistantWakeMode.Disabled;

    public string? EffectiveUserId => ActiveTurn.ActiveUserId ?? SessionFocusUserId;

    public TurnState ToTurnState() => new()
    {
        ConversationState = ConversationState,
        WakeMode = WakeMode,
        TurnId = ActiveTurn.TurnId,
        NextTurnOrdinal = NextTurnOrdinal,
        ActiveUserId = ActiveTurn.ActiveUserId,
        AuthSource = ActiveTurn.AuthSource,
        SessionFocusUserId = SessionFocusUserId,
        Authorization = ActiveTurn.Authorization,
        IsPlaybackBargeIn = ActiveTurn.IsPlaybackBargeIn,
        CompletedFlags = ActiveTurn.CompletedFlags,
    };

    public AssistantSnapshot WithTurnState(TurnState turn)
    {
        ArgumentNullException.ThrowIfNull(turn);
        return this with
        {
            TurnVersion = checked(TurnVersion + 1),
            ConversationState = turn.ConversationState,
            WakeMode = turn.WakeMode,
            NextTurnOrdinal = turn.NextTurnOrdinal,
            SessionFocusUserId = turn.SessionFocusUserId,
            ActiveTurn = new ActiveTurnSnapshot(
                turn.TurnId,
                turn.ActiveUserId,
                turn.AuthSource,
                turn.Authorization,
                turn.IsPlaybackBargeIn,
                turn.CompletedFlags),
        };
    }
}
