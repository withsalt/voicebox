using System.Diagnostics;
using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Conversation.Internal.History;

namespace VoiceBox.Assistant.Conversation.Internal.Context;

/// <summary>
/// 协调单飞（single-flight）后台滚动摘要压缩。
/// 正常路径在回合提交后异步压缩，零额外首字延迟；仅当新请求预估已超出 <see cref="ConversationContextOptions.MaxContextTokens"/> 时，
/// 才在发给模型前等待有限时长以尽量避免本轮视图裁剪。
/// </summary>
internal sealed class ConversationCompactionCoordinator : IAsyncDisposable
{
    private const int MaxConsecutiveInvalidationRetries = 2;
    private static readonly TimeSpan DefaultCancelGracePeriod = TimeSpan.FromSeconds(2);

    private readonly string _conversationId;
    private readonly ConversationHistoryStore _history;
    private readonly IConversationCompactor? _compactor;
    private readonly ConversationContextOptions _options;
    private readonly TimeSpan _cancelGracePeriod;
    private readonly ILogger _logger;
    private readonly object _stateLock = new();

    private CancellationTokenSource? _runCts;
    private Task? _activeTask;
    private bool _rescheduleRequested;
    private long _lastFailedThroughTurnId;
    private bool _paused;
    private bool _disposed;

    public ConversationCompactionCoordinator(
        string conversationId,
        ConversationHistoryStore history,
        IConversationCompactor? compactor,
        ConversationContextOptions options,
        ILogger logger,
        TimeSpan? cancelGracePeriod = null)
    {
        _conversationId = conversationId;
        _history = history ?? throw new ArgumentNullException(nameof(history));
        _compactor = compactor;
        _options = options ?? throw new ArgumentNullException(nameof(options));
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
        _cancelGracePeriod = cancelGracePeriod ?? DefaultCancelGracePeriod;
    }

    /// <summary>在回合提交或后台结果写入后非阻塞触发：满足水位线且当前空闲时启动后台压缩。</summary>
    public void ScheduleIfNeeded()
    {
        if (_compactor is null)
            return;

        // 先检查暂停与在途状态，避免已有压缩运行时在热路径白做快照深拷贝，也消除锁外建旧计划的 TOCTOU。
        lock (_stateLock)
        {
            if (_disposed || _paused)
                return;

            if (_activeTask is not null)
            {
                _rescheduleRequested = true;
                return;
            }
        }

        CompactionPlan? plan = _history.TryCreateCompactionPlan(_options, forceForBudget: false);
        if (plan is null)
            return;

        lock (_stateLock)
        {
            if (_disposed || _paused)
                return;

            if (_activeTask is not null)
            {
                _rescheduleRequested = true;
                return;
            }

            if (plan.CompactedThroughTurnId == _lastFailedThroughTurnId)
                return;

            StartTaskLocked(plan);
        }
    }

    /// <summary>
    /// 发给模型前检查预估上下文是否超出硬预算；若超出且存在可压缩轮次，最多等待 <see cref="ConversationContextOptions.OverBudgetCompactionWaitTimeout"/>。
    /// 若既有在途压缩完成后仍超预算且剩余时间充足，则以强制预算模式追加压缩一次；超时不取消后台压缩，仅让前台及时进入视图投影以保护延迟。
    /// </summary>
    public async Task EnsureWithinBudgetAsync(string userText, string? systemStableContext, string? turnEphemeralContext, CancellationToken cancellationToken)
    {
        if (_compactor is null || _options.MaxContextTokens is not int maxTokens)
            return;

        if (_history.EstimateProjectedPromptTokens(userText, systemStableContext, turnEphemeralContext) <= maxTokens)
            return;

        long waitStart = Stopwatch.GetTimestamp();
        TimeSpan totalBudget = _options.OverBudgetCompactionWaitTimeout;

        // 至多两轮：先等既有在途任务（若有），完成后复检预算；若仍超预算再触发一次 forceForBudget 压缩。
        for (int pass = 0; pass < 2; pass++)
        {
            Task? taskToWait;
            lock (_stateLock)
            {
                if (_disposed || _paused)
                    return;

                taskToWait = _activeTask;
            }

            if (taskToWait is null)
            {
                CompactionPlan? plan = _history.TryCreateCompactionPlan(_options, forceForBudget: true);
                if (plan is null)
                    return;

                lock (_stateLock)
                {
                    if (_disposed || _paused)
                        return;

                    if (_activeTask is null)
                    {
                        if (plan.CompactedThroughTurnId == _lastFailedThroughTurnId)
                            return;
                        taskToWait = StartTaskLocked(plan);
                    }
                    else
                    {
                        taskToWait = _activeTask;
                    }
                }
            }

            TimeSpan remaining = totalBudget - Stopwatch.GetElapsedTime(waitStart);
            if (remaining <= TimeSpan.Zero)
                return;

            try
            {
                await taskToWait.WaitAsync(remaining, cancellationToken).ConfigureAwait(false);
            }
            catch (TimeoutException)
            {
                _logger.LogDebug(
                    "Conversation {ConversationId} over-budget wait for compaction timed out after {TimeoutMs} ms; continuing with budgeted prompt view.",
                    _conversationId,
                    (long)totalBudget.TotalMilliseconds);
                return;
            }

            if (_history.EstimateProjectedPromptTokens(userText, systemStableContext, turnEphemeralContext) <= maxTokens)
                return;
        }
    }

    /// <summary>挂起并在有界宽限期内等待在途压缩结束（用于 <c>StopAsync</c>）；后续可通过 <see cref="Resume"/> 重新启用。</summary>
    public async Task PauseAsync()
    {
        if (_compactor is null)
            return;

        CancellationTokenSource? runCts;
        Task? active;
        lock (_stateLock)
        {
            _paused = true;
            _rescheduleRequested = false;
            runCts = _runCts;
            _runCts = null;
            active = _activeTask;
        }

        await CancelAndAwaitAsync(runCts, active).ConfigureAwait(false);
    }

    public void Resume()
    {
        if (_compactor is null)
            return;

        lock (_stateLock)
        {
            if (!_disposed)
                _paused = false;
        }
    }

    public async ValueTask DisposeAsync()
    {
        if (_compactor is null)
            return;

        CancellationTokenSource? runCts;
        Task? active;
        lock (_stateLock)
        {
            if (_disposed)
                return;
            _disposed = true;
            _paused = true;
            _rescheduleRequested = false;
            runCts = _runCts;
            _runCts = null;
            active = _activeTask;
        }

        await CancelAndAwaitAsync(runCts, active).ConfigureAwait(false);
    }

    private Task StartTaskLocked(CompactionPlan plan)
    {
        _runCts ??= new CancellationTokenSource();
        CancellationToken runToken = _runCts.Token;
        _rescheduleRequested = false;

        var selfSource = new TaskCompletionSource<Task>(TaskCreationOptions.RunContinuationsAsynchronously);
        Task task = Task.Run(() => RunLoopAsync(plan, selfSource.Task, runToken), CancellationToken.None);
        _activeTask = task;
        selfSource.TrySetResult(task);
        return task;
    }

    private async Task RunLoopAsync(CompactionPlan initialPlan, Task<Task> selfTask, CancellationToken runToken)
    {
        Task self = await selfTask.ConfigureAwait(false);
        CompactionPlan currentPlan = initialPlan;
        int invalidationRetries = 0;

        try
        {
            while (!runToken.IsCancellationRequested)
            {
                bool invalidated = await ExecutePlanOnceAsync(currentPlan, runToken).ConfigureAwait(false);
                if (runToken.IsCancellationRequested)
                    break;

                if (invalidated && invalidationRetries < MaxConsecutiveInvalidationRetries)
                {
                    invalidationRetries++;
                    // 失效重试保留原计划的 ForceForBudget 语义，避免强制压缩退化为普通压缩而提前放弃。
                    CompactionPlan? retryPlan = _history.TryCreateCompactionPlan(_options, forceForBudget: currentPlan.ForceForBudget);
                    if (retryPlan is not null)
                    {
                        currentPlan = retryPlan;
                        continue;
                    }
                }

                invalidationRetries = 0;
                if (!TryDequeueNextPlanOrClearActive(self, out CompactionPlan? nextPlan))
                    return;

                currentPlan = nextPlan!;
            }
        }
        finally
        {
            lock (_stateLock)
            {
                if (ReferenceEquals(_activeTask, self))
                    _activeTask = null;
            }
        }
    }

    /// <summary>
    /// 原子检查重调度标志并在确认无后续工作时于同一临界区内清空 <see cref="_activeTask"/>，彻底消除丢唤醒竞态。
    /// </summary>
    private bool TryDequeueNextPlanOrClearActive(Task self, out CompactionPlan? nextPlan)
    {
        while (true)
        {
            lock (_stateLock)
            {
                if (_disposed || _paused || !_rescheduleRequested)
                {
                    if (ReferenceEquals(_activeTask, self))
                        _activeTask = null;
                    nextPlan = null;
                    return false;
                }

                _rescheduleRequested = false;
            }

            CompactionPlan? candidate = _history.TryCreateCompactionPlan(_options, forceForBudget: false);

            lock (_stateLock)
            {
                if (_disposed || _paused)
                {
                    if (ReferenceEquals(_activeTask, self))
                        _activeTask = null;
                    nextPlan = null;
                    return false;
                }

                if (candidate is not null && candidate.CompactedThroughTurnId != _lastFailedThroughTurnId)
                {
                    nextPlan = candidate;
                    return true;
                }

                // 若在锁外生成计划期间又有新提交触发重调度，立即复查而不是清空槽位退出。
                if (_rescheduleRequested)
                    continue;

                if (ReferenceEquals(_activeTask, self))
                    _activeTask = null;
                nextPlan = null;
                return false;
            }
        }
    }

    private async Task<bool> ExecutePlanOnceAsync(CompactionPlan plan, CancellationToken runToken)
    {
        using var attemptCts = CancellationTokenSource.CreateLinkedTokenSource(runToken);
        attemptCts.CancelAfter(_options.CompactionTimeout);
        var request = new ConversationCompactionRequest(_conversationId, plan.PreviousSummary, plan.TurnsToCompact, _options.MaxSummaryTokens);

        string summary;
        try
        {
            summary = await _compactor!.CompactAsync(request, attemptCts.Token).ConfigureAwait(false);
        }
        catch (Exception) when (runToken.IsCancellationRequested)
        {
            // 停机或暂停期间取消引发的任何异常都直接放弃，不污染去抖状态。
            return false;
        }
        catch (OperationCanceledException) when (attemptCts.IsCancellationRequested)
        {
            MarkPlanFailed(plan.CompactedThroughTurnId);
            _logger.LogWarning(
                "Conversation {ConversationId} compaction timed out after {TimeoutMs} ms (through turn {TurnId}).",
                _conversationId,
                (long)_options.CompactionTimeout.TotalMilliseconds,
                plan.CompactedThroughTurnId);
            return false;
        }
        catch (Exception exception)
        {
            MarkPlanFailed(plan.CompactedThroughTurnId);
            _logger.LogWarning(
                exception,
                "Conversation {ConversationId} compaction failed (through turn {TurnId}); retaining uncompacted turns.",
                _conversationId,
                plan.CompactedThroughTurnId);
            return false;
        }

        // 防止忽视取消令牌的僵尸压缩器在 PauseAsync/DisposeAsync 宽限期超时后继续回写历史或派发淘汰事件。
        if (runToken.IsCancellationRequested)
            return false;

        if (_history.TryApplyCompaction(plan, summary, _options.MaxSummaryTokens, out CommittedTurnSnapshot[] evicted, out bool invalidated))
        {
            lock (_stateLock)
                _lastFailedThroughTurnId = 0;

            _logger.LogDebug(
                "Conversation {ConversationId} compacted {Count} turn(s) through turn {TurnId}.",
                _conversationId,
                evicted.Length,
                plan.CompactedThroughTurnId);
            return false;
        }

        if (invalidated)
        {
            _logger.LogDebug(
                "Conversation {ConversationId} discarded stale compaction plan through turn {TurnId} after concurrent update; rescheduling.",
                _conversationId,
                plan.CompactedThroughTurnId);
            return true;
        }

        MarkPlanFailed(plan.CompactedThroughTurnId);
        _logger.LogWarning(
            "Conversation {ConversationId} compactor returned an empty or inapplicable summary (through turn {TurnId}); retaining original turns.",
            _conversationId,
            plan.CompactedThroughTurnId);
        return false;
    }

    private void MarkPlanFailed(long throughTurnId)
    {
        lock (_stateLock)
            _lastFailedThroughTurnId = throughTurnId;
    }

    private async Task CancelAndAwaitAsync(CancellationTokenSource? runCts, Task? active)
    {
        if (runCts is not null)
        {
            try { await runCts.CancelAsync().ConfigureAwait(false); } catch { }
        }

        if (active is null)
        {
            runCts?.Dispose();
            return;
        }

        bool completed = false;
        try
        {
            await active.WaitAsync(_cancelGracePeriod).ConfigureAwait(false);
            completed = true;
        }
        catch (TimeoutException)
        {
            // 防止忽视取消令牌的压缩器永久卡死 StopAsync/DisposeAsync，进而阻塞外部工具或 MCP 子进程清理。
            _logger.LogWarning(
                "Conversation {ConversationId} compactor ignored cancellation for {GraceMs} ms; continuing shutdown.",
                _conversationId,
                (long)_cancelGracePeriod.TotalMilliseconds);
            lock (_stateLock)
            {
                if (ReferenceEquals(_activeTask, active))
                    _activeTask = null;
            }
        }
        catch
        {
            completed = true;
        }

        if (completed)
        {
            runCts?.Dispose();
        }
        else if (runCts is not null)
        {
            _ = active.ContinueWith(
                static (_, state) => ((CancellationTokenSource)state!).Dispose(),
                runCts,
                CancellationToken.None,
                TaskContinuationOptions.ExecuteSynchronously,
                TaskScheduler.Default);
        }
    }
}
