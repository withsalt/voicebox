namespace VoiceBox.Assistant.CoreDomain.State;

/// <summary>当前活跃对话回合的不可变投影片段。</summary>
internal readonly record struct ActiveTurnSnapshot(
    long TurnId,
    string? ActiveUserId,
    TurnUserAuthSource AuthSource,
    TurnAuthorizationStatus Authorization,
    bool IsPlaybackBargeIn,
    TurnOnceFlags CompletedFlags)
{
    public static ActiveTurnSnapshot Empty { get; } = new(0, null, TurnUserAuthSource.None, TurnAuthorizationStatus.NotRequired, false, TurnOnceFlags.None);

    public bool IsAuthorizationDenied
        => Authorization is TurnAuthorizationStatus.DeniedMismatch
            or TurnAuthorizationStatus.DeniedInsufficientEvidence
            or TurnAuthorizationStatus.DeniedUnavailable;
}
