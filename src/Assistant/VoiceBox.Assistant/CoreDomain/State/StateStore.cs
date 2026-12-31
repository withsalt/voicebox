using VoiceBox.Assistant.Api.State;

namespace VoiceBox.Assistant.CoreDomain.State;

/// <summary>
/// 单一权威状态存储。读取路径无锁（单次 <see cref="Volatile.Read"/>），
/// 写入路径在叶级锁内串行原子更新并强制执行生命周期单调性与回合版本乐观 CAS（锁内零回调、零事件、零 await）。
/// </summary>
internal sealed class StateStore
{
    // Lock order: leaf lock (_sync); never invoke external callbacks or raise events while held.
    private readonly Lock _sync = new();
    private AssistantSnapshot _current = AssistantSnapshot.Initial;
    private TaskCompletionSource _changeSignal = new(TaskCreationOptions.RunContinuationsAsynchronously);

    public AssistantSnapshot Current => Volatile.Read(ref _current);

    public Task WaitForChangeAsync(AssistantSnapshot observed, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(observed);
        Task waitTask;
        lock (_sync)
        {
            if (!ReferenceEquals(_current, observed))
                return Task.CompletedTask;

            waitTask = _changeSignal.Task;
        }

        return cancellationToken.CanBeCanceled ? waitTask.WaitAsync(cancellationToken) : waitTask;
    }

    public bool IsCurrentTurn(long turnId)
    {
        if (turnId <= 0)
            return false;

        AssistantSnapshot snap = Current;
        return snap.Phase is LifecyclePhase.Starting or LifecyclePhase.Running && snap.ActiveTurn.TurnId == turnId;
    }

    /// <summary>
    /// 推进非终态生命周期阶段（Starting / Running / Stopping）。
    /// 终态 <see cref="LifecyclePhase.Stopped"/> 与 <see cref="LifecyclePhase.Disposed"/> 必须走 <see cref="TryConvergeTerminal"/> 以保证原子清态。
    /// </summary>
    public bool TryAdvancePhase(LifecyclePhase target, out AssistantSnapshot previous, out AssistantSnapshot updated)
    {
        if (target is not (LifecyclePhase.Created or LifecyclePhase.Starting or LifecyclePhase.Running or LifecyclePhase.Stopping))
            throw new ArgumentOutOfRangeException(nameof(target), "Non-terminal phase required; use TryConvergeTerminal for Stopped/Disposed.");

        TaskCompletionSource? signalToComplete = null;
        lock (_sync)
        {
            previous = _current;
            if (target <= previous.Phase)
            {
                updated = previous;
                return false;
            }

            updated = previous with { Phase = target };
            Volatile.Write(ref _current, updated);
            signalToComplete = SwapChangeSignalLocked();
        }

        signalToComplete.TrySetResult();
        return true;
    }

    /// <summary>
    /// 粘性记录首个致命故障。绝不修改 <see cref="AssistantSnapshot.Phase"/>，确保已进入 <see cref="LifecyclePhase.Stopped"/> 或
    /// <see cref="LifecyclePhase.Disposed"/> 的实例永不倒退。
    /// </summary>
    public bool TryRecordFault(AssistantFailure failure, out AssistantSnapshot updated)
    {
        TaskCompletionSource? signalToComplete = null;
        lock (_sync)
        {
            AssistantSnapshot current = _current;
            if (current.Fault.HasValue)
            {
                updated = current;
                return false;
            }

            updated = current with { Fault = failure };
            Volatile.Write(ref _current, updated);
            signalToComplete = SwapChangeSignalLocked();
        }

        signalToComplete.TrySetResult();
        return true;
    }

    /// <summary>
    /// 乐观 CAS 提交新的对话回合状态：仅当当前处于可运行阶段（Starting/Running）且 <see cref="AssistantSnapshot.TurnVersion"/>
    /// 与 <paramref name="expectedTurnVersion"/> 匹配时提交并递增版本号，防止多写者静默覆盖。
    /// </summary>
    public bool TryCommitTurnState(long expectedTurnVersion, TurnState nextTurn, out AssistantSnapshot previous, out AssistantSnapshot updated)
    {
        ArgumentNullException.ThrowIfNull(nextTurn);
        TaskCompletionSource? signalToComplete = null;
        lock (_sync)
        {
            previous = _current;
            if (previous.Phase is not (LifecyclePhase.Starting or LifecyclePhase.Running) || previous.TurnVersion != expectedTurnVersion)
            {
                updated = previous;
                return false;
            }

            updated = previous.WithTurnState(nextTurn);
            Volatile.Write(ref _current, updated);
            signalToComplete = SwapChangeSignalLocked();
        }

        signalToComplete.TrySetResult();
        return true;
    }

    /// <summary>
    /// 停机或释放终态收敛：严格单调推进至 <paramref name="terminalPhase"/>（仅允许 Stopped 或 Disposed），
    /// 并原子清空活跃回合、焦点用户与唤醒模式，同时递增 <see cref="AssistantSnapshot.TurnVersion"/> 并保留首个粘性故障记录。
    /// </summary>
    public bool TryConvergeTerminal(LifecyclePhase terminalPhase, out AssistantSnapshot previous, out AssistantSnapshot updated)
    {
        if (terminalPhase is not (LifecyclePhase.Stopped or LifecyclePhase.Disposed))
            throw new ArgumentOutOfRangeException(nameof(terminalPhase), "Terminal phase must be Stopped or Disposed.");

        TaskCompletionSource? signalToComplete = null;
        lock (_sync)
        {
            previous = _current;
            if (terminalPhase <= previous.Phase)
            {
                updated = previous;
                return false;
            }

            updated = previous with
            {
                Phase = terminalPhase,
                TurnVersion = checked(previous.TurnVersion + 1),
                ConversationState = AssistantState.Idle,
                WakeMode = AssistantWakeMode.Disabled,
                ActiveTurn = ActiveTurnSnapshot.Empty,
                SessionFocusUserId = null,
            };
            Volatile.Write(ref _current, updated);
            signalToComplete = SwapChangeSignalLocked();
        }

        signalToComplete.TrySetResult();
        return true;
    }

    private TaskCompletionSource SwapChangeSignalLocked()
    {
        TaskCompletionSource previous = _changeSignal;
        _changeSignal = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        return previous;
    }
}
