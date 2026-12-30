namespace VoiceBox.Assistant.Conversation;

/// <summary>
/// 观察已提交与被移出活动窗口的对话轮次，用于异步记忆提炼、归档和审计。
/// 回调在后台单消费者队列中按顺序异步执行，不阻塞对话热路径；单个观察者抛出的异常会被记录并隔离。
/// </summary>
public interface IConversationTurnObserver
{
    ValueTask OnTurnCommittedAsync(CommittedTurnSnapshot turn, CancellationToken cancellationToken = default) => ValueTask.CompletedTask;

    ValueTask OnTurnsEvictedAsync(IReadOnlyList<CommittedTurnSnapshot> evictedTurns, CancellationToken cancellationToken = default) => ValueTask.CompletedTask;
}
