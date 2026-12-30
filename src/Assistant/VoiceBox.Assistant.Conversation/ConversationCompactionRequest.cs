namespace VoiceBox.Assistant.Conversation;

/// <summary>
/// 一次滚动摘要压缩任务的输入。
/// </summary>
/// <param name="ConversationId">业务会话身份。</param>
/// <param name="PreviousSummary">此前已生成的滚动摘要；首次压缩时为 null。</param>
/// <param name="TurnsToCompact">按时间先后排列、即将移出活动窗口的已提交对话轮次。</param>
/// <param name="MaxSummaryTokens">本次合并后摘要的目标最大 token 数。</param>
public sealed record ConversationCompactionRequest(
    string ConversationId,
    string? PreviousSummary,
    IReadOnlyList<CommittedTurnSnapshot> TurnsToCompact,
    int MaxSummaryTokens);
