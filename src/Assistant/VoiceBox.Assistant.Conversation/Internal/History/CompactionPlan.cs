namespace VoiceBox.Assistant.Conversation.Internal.History;

/// <summary>锁内捕获的一次不可变滚动摘要压缩计划，供后台压缩器无锁执行并在完成后原子校验应用。</summary>
internal sealed record CompactionPlan(
    long BaseSummaryVersion,
    long BackgroundUpdateSeq,
    long CompactedThroughTurnId,
    string? PreviousSummary,
    IReadOnlyList<CommittedTurnSnapshot> TurnsToCompact,
    bool ForceForBudget);
