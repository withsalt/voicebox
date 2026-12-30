namespace VoiceBox.Assistant.Conversation;

/// <summary>
/// 会话当前活动上下文与滚动摘要的不可变快照，可用于跨进程重启持久化与恢复。
/// </summary>
/// <param name="ConversationId">业务会话身份。</param>
/// <param name="RollingSummary">当前前情摘要；尚未压缩时为 null。</param>
/// <param name="LastTurnId">快照生成时已使用的最大轮次编号。</param>
/// <param name="Turns">活动窗口内按时间顺序保留的已提交对话轮次。</param>
public sealed record ConversationSessionSnapshot(string ConversationId, string? RollingSummary, long LastTurnId, IReadOnlyList<CommittedTurnSnapshot> Turns);
