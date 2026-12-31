using VoiceBox.Assistant.CoreDomain.State;

namespace VoiceBox.Assistant.Runtime.Control;

/// <summary>
/// 活跃 <see cref="TurnContext"/> 原子槽位持有者，解耦 <see cref="TurnCoordinator"/> 与识别/响应观察者之间的装配顺序（零 Bind* 回绑）。
/// 自身不持有任何 <see cref="CancellationTokenSource"/>，仅原子切换与查找当前单回合 <see cref="TurnContext"/> 引用。
/// </summary>
internal sealed class ActiveTurnHolder : IDisposable
{
    private readonly Lock _sync = new();
    private TurnContext? _active;
    private int _disposed;

    public TurnContext? Current
    {
        get { lock (_sync) return _active; }
    }

    public long ActiveTurnId
    {
        get { lock (_sync) return _active?.TurnId ?? 0; }
    }

    public TurnContext? Replace(TurnContext next)
    {
        ArgumentNullException.ThrowIfNull(next);
        lock (_sync)
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            TurnContext? previous = _active;
            _active = next;
            return previous;
        }
    }

    public bool TryDetach(long turnId, out TurnContext? detached)
    {
        lock (_sync)
        {
            if (_active is { } active && active.TurnId == turnId)
            {
                _active = null;
                detached = active;
                return true;
            }

            detached = null;
            return false;
        }
    }

    public TurnContext? DetachCurrent()
    {
        lock (_sync)
        {
            TurnContext? current = _active;
            _active = null;
            return current;
        }
    }

    public TurnContext? TryGet(long turnId)
    {
        if (turnId <= 0)
            return null;

        lock (_sync)
            return _active is { } active && active.TurnId == turnId && !active.IsRetired ? active : null;
    }

    public TurnTokenLease AcquireTurnToken(long turnId)
    {
        TurnContext? turn = TryGet(turnId);
        return turn is null ? TurnTokenLease.Canceled : turn.AcquireTokenLease();
    }

    public bool IsCurrentResponseOperation(long turnId, long operationId, StateStore stateStore)
    {
        ArgumentNullException.ThrowIfNull(stateStore);
        if (turnId <= 0 || operationId <= 0 || !stateStore.IsCurrentTurn(turnId))
            return false;

        TurnContext? turn = TryGet(turnId);
        return turn is not null
            && turn.MatchesResponseOperation(operationId)
            && !turn.IsCancellationRequested
            && stateStore.IsCurrentTurn(turnId);
    }

    public bool TryAcquireResponseOperationToken(
        long turnId,
        long operationId,
        StateStore stateStore,
        out TurnTokenLease lease)
    {
        ArgumentNullException.ThrowIfNull(stateStore);
        lease = TurnTokenLease.Canceled;
        if (turnId <= 0 || operationId <= 0 || !stateStore.IsCurrentTurn(turnId))
            return false;

        TurnContext? turn = TryGet(turnId);
        if (turn is null || !turn.MatchesResponseOperation(operationId))
            return false;

        TurnTokenLease acquired = turn.AcquireTokenLease();
        if (acquired.Token.IsCancellationRequested || !stateStore.IsCurrentTurn(turnId) || !turn.MatchesResponseOperation(operationId))
        {
            acquired.Dispose();
            return false;
        }

        lease = acquired;
        return true;
    }

    public bool MatchesResponseOperation(long turnId, long operationId, bool allowUnattached = false)
    {
        TurnContext? turn = TryGet(turnId);
        return turn is not null && turn.MatchesResponseOperation(operationId, allowUnattached);
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;

        TurnContext? active = DetachCurrent();
        active?.Dispose();
    }
}
