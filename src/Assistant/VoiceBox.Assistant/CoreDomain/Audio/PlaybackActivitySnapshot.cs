namespace VoiceBox.Assistant.CoreDomain.Audio;

/// <summary>播放活动态轻量只读值快照，区分活跃回合播报、宿主播报与尾音排空状态。</summary>
internal readonly record struct PlaybackActivitySnapshot(bool IsActive, bool IsOwnedByTurn, bool IsUnownedActive, long OwnerTurnId, float Gain)
{
    public static PlaybackActivitySnapshot Inactive { get; } = new(false, false, false, 0, 1.0f);
}
