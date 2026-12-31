using VoiceBox.Assistant.CoreDomain.State;

namespace VoiceBox.Assistant.Runtime.Context;

/// <summary>
/// 双车道控制通道（纯传输层，无消费线程所有权）：
/// - Critical 车道：64 槽零分配有界环形队列，专供音频回调与打断信号，溢出触发 VBX-CTRL-001；
/// - Normal 车道：24 槽异步回执队列，支持停机屏障原子双关口（同时封堵 Critical 与 Normal 入口）。
/// </summary>
internal sealed class ControlChannel : IBackgroundTurnAdmitter, IDisposable
{
    public const int CriticalCapacity = 64;
    public const int CompletionCapacity = 24;

    private const int CriticalBatchLimit = 16;

    // Monitor.Wait / Monitor.Pulse requires an object monitor rather than System.Threading.Lock.
    private readonly object _gate = new();
    private readonly Queue<CriticalItem> _critical = new(CriticalCapacity);
    private readonly Queue<NormalItem> _normal = new(CompletionCapacity + 2);
    private readonly SemaphoreSlim _completionSlots = new(CompletionCapacity, CompletionCapacity);
    private readonly CancellationTokenSource _stopCts = new();
    private readonly IControlLoopObserver? _observer;
    private int _slotUsers = 1; // 1 for channel lifetime; decremented by Dispose() and each active slot waiter.

    private Task _consumerTask = Task.CompletedTask;
    private TaskCompletionSource? _barrierCompletion;
    private AssistantFailure? _terminalFault;
    private long _nextOperationId;
    private int _consumerThreadId;
    private int _acceptingSignals = 1;
    private int _barrierPassed;
    private bool _consumerRunning;
    private bool _consumerWaiting;
    private bool _barrierLatched;
    private bool _signalsFailed;
    private bool _terminalConsumed;
    private bool _terminated;
    private bool _stopRequested;
    private bool _disposed;

    public ControlChannel(IControlLoopObserver? observer = null)
    {
        _observer = observer;
    }

    public bool HasTerminalFault
    {
        get { lock (_gate) return _terminalFault is not null; }
    }

    public bool CanAcceptSignals => Volatile.Read(ref _acceptingSignals) != 0;

    public int AvailableCompletionSlots => _completionSlots.CurrentCount;

    internal bool IsBarrierPassed => Volatile.Read(ref _barrierPassed) != 0;

    public long NextOperationId() => Interlocked.Increment(ref _nextOperationId);

    public ValueTask<ControlVerdict> TryAdmitBackgroundResponseAsync(
        long turnId,
        long operationId,
        string? userId,
        bool requireOwnerFocus,
        CancellationToken cancellationToken = default)
        => EnqueueAsync(ControlMessage.BackgroundResponseStarted(turnId, operationId, userId, requireOwnerFocus), cancellationToken);

    public ValueTask<ControlVerdict> CompleteBackgroundTurnAsync(long turnId, CancellationToken cancellationToken = default)
        => EnqueueAsync(ControlMessage.TurnCompleted(turnId, endConversationRequested: false), cancellationToken);

    /// <summary>
    /// 音频回调安全、零分配 Critical 车道入队。停机/屏障封口/释放/故障后静默返回 false；满槽触发 VBX-CTRL-001。
    /// </summary>
    public bool TryEnqueueCritical(in ControlMessage message, bool trackInterruptionAdmission = false)
    {
        bool observeAdmission = trackInterruptionAdmission && _observer is not null;
        if (observeAdmission)
            _observer!.OnInterruptionAdmissionEnqueued();

        bool enqueued = false;
        bool overflowed = false;
        lock (_gate)
        {
            if (CanAcceptCriticalLocked())
            {
                if (_critical.Count >= CriticalCapacity)
                {
                    TryTerminateLocked(new AssistantFailure("VBX-CTRL-001", "capacity", "ControlChannel", "critical-lane-overflow"));
                    overflowed = true;
                }
                else
                {
                    _critical.Enqueue(new CriticalItem(message, observeAdmission));
                    PulseConsumerIfWaitingLocked();
                    enqueued = true;
                }
            }
        }

        if (overflowed)
            CancelStopCtsSafely();

        if (observeAdmission && !enqueued)
            _observer!.OnInterruptionAdmissionSettled();

        return enqueued;
    }

    /// <summary>Normal 车道异步入队并等待控制线程裁决回执；屏障封口或停机后释放槽位并返回 Rejected。</summary>
    public async ValueTask<ControlVerdict> EnqueueAsync(ControlMessage message, CancellationToken cancellationToken = default)
    {
        if (!CanAcceptSignals)
            return ControlVerdict.Rejected;

        if (!TryAcquireSlotUser())
            return ControlVerdict.Rejected;

        TaskCompletionSource<ControlVerdict> completion;
        bool enqueued = false;
        bool slotAcquired = false;
        try
        {
            CancellationToken waitToken = _stopCts.Token;
            CancellationTokenSource? linked = null;
            try
            {
                if (cancellationToken.CanBeCanceled)
                {
                    linked = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, waitToken);
                    waitToken = linked.Token;
                }

                await _completionSlots.WaitAsync(waitToken).ConfigureAwait(false);
                slotAcquired = true;
            }
            catch (OperationCanceledException) when (_stopCts.IsCancellationRequested)
            {
                return ControlVerdict.Rejected;
            }
            catch (ObjectDisposedException)
            {
                return ControlVerdict.Rejected;
            }
            finally
            {
                linked?.Dispose();
            }

            lock (_gate)
            {
                if (!CanAcceptSignalsLocked())
                    return ControlVerdict.Rejected;

                completion = new TaskCompletionSource<ControlVerdict>(TaskCreationOptions.RunContinuationsAsynchronously);
                _normal.Enqueue(NormalItem.ForMessage(message, completion));
                enqueued = true;
                PulseConsumerIfWaitingLocked();
            }
        }
        finally
        {
            if (slotAcquired && !enqueued)
                ReleaseCompletionSlot();
            ReleaseSlotUser();
        }

        return await completion.Task.WaitAsync(cancellationToken).ConfigureAwait(false);
    }

    /// <summary>
    /// 原子封闭 Critical 与 Normal 双车道入口，并等待屏障前所有在途控制消息在消费线程上执行完毕。
    /// 多次重复调用幂等。
    /// </summary>
    public async Task DrainAndCloseIngressAsync(CancellationToken cancellationToken = default)
    {
        Task? waitTask = null;
        bool absorbWaitFault = false;
        bool cancelWaiters = false;

        lock (_gate)
        {
            _barrierLatched = true;
            Volatile.Write(ref _acceptingSignals, 0);

            if (!_consumerRunning || _consumerTask.IsCompleted || Volatile.Read(ref _barrierPassed) != 0)
            {
                Volatile.Write(ref _barrierPassed, 1);
                cancelWaiters = !_consumerRunning || _consumerTask.IsCompleted;
            }
            else if (_disposed || _stopRequested || _terminated || _terminalFault is not null)
            {
                if (Environment.CurrentManagedThreadId != Volatile.Read(ref _consumerThreadId))
                {
                    waitTask = _consumerTask;
                    absorbWaitFault = true;
                }
            }
            else
            {
                if (_barrierCompletion is null)
                {
                    _barrierCompletion = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
                    _normal.Enqueue(NormalItem.ForBarrier(_barrierCompletion));
                    PulseConsumerIfWaitingLocked();
                }

                waitTask = _barrierCompletion.Task;
            }
        }

        if (cancelWaiters)
        {
            DrainAndAbandonRemaining();
            CancelStopCtsSafely();
        }

        if (waitTask is null)
            return;

        if (!absorbWaitFault)
        {
            await waitTask.WaitAsync(cancellationToken).ConfigureAwait(false);
            return;
        }

        try
        {
            await waitTask.WaitAsync(cancellationToken).ConfigureAwait(false);
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            throw;
        }
        catch
        {
        }
    }

    public bool TryTerminate(AssistantFailure failure)
    {
        bool recorded;
        lock (_gate)
            recorded = TryTerminateLocked(failure);

        if (recorded)
            CancelStopCtsSafely();

        return recorded;
    }

    /// <summary>原子封闭双车道并立即拒绝所有排队中的 Normal 消息（保留已入队的停机屏障）。</summary>
    public void FailPendingSignals()
    {
        List<TaskCompletionSource<ControlVerdict>>? rejected = null;
        int releasedSlots = 0;

        lock (_gate)
        {
            _signalsFailed = true;
            _barrierLatched = true;
            Volatile.Write(ref _acceptingSignals, 0);
            int count = _normal.Count;
            for (int i = 0; i < count; i++)
            {
                NormalItem item = _normal.Dequeue();
                if (item.Kind == NormalItemKind.Message)
                {
                    releasedSlots++;
                    if (item.MessageCompletion is not null)
                        (rejected ??= []).Add(item.MessageCompletion);
                }
                else
                {
                    _normal.Enqueue(item);
                }
            }
        }

        CancelStopCtsSafely();
        CompleteRejected(rejected, releasedSlots);
    }

    public void FailAllPending()
    {
        CancelStopCtsSafely();
        DrainAndAbandonRemaining();
    }

    public void RequestStop()
    {
        lock (_gate)
        {
            _stopRequested = true;
            _barrierLatched = true;
            Volatile.Write(ref _acceptingSignals, 0);
            _consumerWaiting = false;
            Monitor.PulseAll(_gate);
        }

        CancelStopCtsSafely();
    }

    /// <summary>供确定性零分配单元测试直接消费单条 Critical 消息。</summary>
    internal bool TryReadCriticalForTest(out ControlMessage message)
    {
        bool tracked = false;
        bool dequeued;
        lock (_gate)
        {
            if (_critical.TryDequeue(out CriticalItem item))
            {
                tracked = item.TrackInterruptionAdmission;
                message = item.Message;
                dequeued = true;
            }
            else
            {
                message = default;
                dequeued = false;
            }
        }

        if (tracked)
            _observer?.OnInterruptionAdmissionSettled();

        return dequeued;
    }

    internal bool TryAttachConsumer(Task consumerTask)
    {
        ArgumentNullException.ThrowIfNull(consumerTask);
        lock (_gate)
        {
            bool hasPendingTerminalFault = _terminalFault is not null && !_terminalConsumed;
            if (_consumerRunning
                || _disposed
                || _stopRequested
                || Volatile.Read(ref _barrierPassed) != 0
                || ((_barrierLatched || _signalsFailed) && !hasPendingTerminalFault))
            {
                return false;
            }

            _consumerRunning = true;
            _consumerTask = consumerTask;
            return true;
        }
    }

    internal void RegisterConsumerThread(int threadId) => Volatile.Write(ref _consumerThreadId, threadId);

    internal bool IsOnConsumerThread => Environment.CurrentManagedThreadId == Volatile.Read(ref _consumerThreadId);

    internal ControlDequeueItem DequeueNext(ref int consecutiveCritical)
    {
        ControlDequeueItem result;
        bool releaseSlot = false;

        lock (_gate)
        {
            while (true)
            {
                if (_stopRequested)
                    return ControlDequeueItem.Stop;

                if (_terminalFault is { } fault && !_terminalConsumed)
                {
                    _terminalConsumed = true;
                    return ControlDequeueItem.ForTerminalFault(fault);
                }

                bool headIsBarrier = _normal.TryPeek(out NormalItem nextNormal) && nextNormal.Kind == NormalItemKind.Barrier;
                if (_critical.Count > 0 && (headIsBarrier || consecutiveCritical < CriticalBatchLimit || _normal.Count == 0))
                {
                    CriticalItem critical = _critical.Dequeue();
                    consecutiveCritical++;
                    return ControlDequeueItem.ForCritical(critical.Message, critical.TrackInterruptionAdmission);
                }

                if (_normal.Count > 0)
                {
                    NormalItem normal = _normal.Dequeue();
                    consecutiveCritical = 0;
                    if (normal.Kind == NormalItemKind.Barrier)
                        return ControlDequeueItem.ForBarrier(normal.BarrierCompletion!);

                    releaseSlot = true;
                    result = ControlDequeueItem.ForNormalMessage(normal.Message, normal.MessageCompletion!);
                    break;
                }

                consecutiveCritical = 0;
                _consumerWaiting = true;
                try
                {
                    Monitor.Wait(_gate);
                }
                finally
                {
                    _consumerWaiting = false;
                }
            }
        }

        if (releaseSlot)
            ReleaseCompletionSlot();

        return result;
    }

    internal void CompleteCriticalItem(bool trackInterruptionAdmission)
    {
        if (trackInterruptionAdmission)
            _observer?.OnInterruptionAdmissionSettled();
    }

    internal void MarkBarrierPassed(TaskCompletionSource? barrierCompletion)
    {
        Volatile.Write(ref _barrierPassed, 1);
        barrierCompletion?.TrySetResult();
    }

    internal bool TryRecordHandlerFault(Exception exception, out AssistantFailure faultToConverge)
    {
        lock (_gate)
        {
            if (_disposed)
            {
                faultToConverge = default;
                return false;
            }

            var failure = new AssistantFailure("VBX-CTRL-010", "handler", "ControlChannel", exception.GetType().Name, exception);
            _terminalFault ??= failure;
            _barrierLatched = true;
            Volatile.Write(ref _acceptingSignals, 0);
            _terminalConsumed = true;
            faultToConverge = _terminalFault.Value;
        }

        CancelStopCtsSafely();
        return true;
    }

    internal void MarkTerminatedAndDrain()
    {
        lock (_gate)
        {
            _terminated = true;
            _barrierLatched = true;
            Volatile.Write(ref _acceptingSignals, 0);
        }

        CancelStopCtsSafely();
        DrainAndAbandonRemaining();
    }

    internal void CompleteConsumer() => DrainAndAbandonRemaining();

    public void Dispose()
    {
        Task consumerTask;
        lock (_gate)
        {
            if (_disposed)
                return;

            _disposed = true;
            _barrierLatched = true;
            _stopRequested = true;
            Volatile.Write(ref _acceptingSignals, 0);
            consumerTask = _consumerTask;
            _consumerWaiting = false;
            Monitor.PulseAll(_gate);
        }

        DrainAndAbandonRemaining();
        CancelStopCtsSafely();
        if (!IsOnConsumerThread)
            try { consumerTask.GetAwaiter().GetResult(); } catch { }
        DrainAndAbandonRemaining();
        ReleaseSlotUser();
    }

    private bool TryAcquireSlotUser()
    {
        while (true)
        {
            int current = Volatile.Read(ref _slotUsers);
            if (current <= 0)
                return false;
            if (Interlocked.CompareExchange(ref _slotUsers, current + 1, current) == current)
                return true;
        }
    }

    private void ReleaseSlotUser()
    {
        if (Interlocked.Decrement(ref _slotUsers) == 0)
        {
            _completionSlots.Dispose();
            _stopCts.Dispose();
        }
    }

    private void DrainAndAbandonRemaining()
    {
        List<TaskCompletionSource<ControlVerdict>>? rejected = null;
        List<TaskCompletionSource>? barriers = null;
        int releasedSlots = 0;
        int settledAdmissions = 0;

        lock (_gate)
        {
            _signalsFailed = true;
            _barrierLatched = true;
            Volatile.Write(ref _acceptingSignals, 0);

            while (_critical.Count > 0)
            {
                CriticalItem critical = _critical.Dequeue();
                if (critical.TrackInterruptionAdmission)
                    settledAdmissions++;
            }

            while (_normal.Count > 0)
            {
                NormalItem normal = _normal.Dequeue();
                if (normal.Kind == NormalItemKind.Message)
                {
                    releasedSlots++;
                    if (normal.MessageCompletion is not null)
                        (rejected ??= []).Add(normal.MessageCompletion);
                }
                else if (normal.BarrierCompletion is not null)
                {
                    (barriers ??= []).Add(normal.BarrierCompletion);
                }
            }
        }

        for (int i = 0; i < settledAdmissions; i++)
            _observer?.OnInterruptionAdmissionSettled();

        CompleteRejected(rejected, releasedSlots);
        if (barriers is not null)
        {
            for (int i = 0; i < barriers.Count; i++)
                barriers[i].TrySetResult();
        }
    }

    private bool TryTerminateLocked(AssistantFailure failure)
    {
        if (_disposed || _stopRequested || Volatile.Read(ref _barrierPassed) != 0 || _terminalFault is not null)
            return false;

        _terminalFault = failure;
        _barrierLatched = true;
        Volatile.Write(ref _acceptingSignals, 0);
        _consumerWaiting = false;
        Monitor.PulseAll(_gate);
        return true;
    }

    private void PulseConsumerIfWaitingLocked()
    {
        if (_consumerWaiting)
        {
            _consumerWaiting = false;
            Monitor.Pulse(_gate);
        }
    }

    private bool CanAcceptCriticalLocked() => !_disposed && _terminalFault is null && !_barrierLatched && !_terminated;

    private bool CanAcceptSignalsLocked() => !_disposed && _terminalFault is null && !_barrierLatched && !_terminated && !_signalsFailed;

    private void CompleteRejected(List<TaskCompletionSource<ControlVerdict>>? rejected, int releasedSlots)
    {
        for (int i = 0; i < releasedSlots; i++)
            ReleaseCompletionSlot();
        if (rejected is not null)
        {
            for (int i = 0; i < rejected.Count; i++)
                rejected[i].TrySetResult(ControlVerdict.Rejected);
        }
    }

    private void ReleaseCompletionSlot()
    {
        try { _completionSlots.Release(); }
        catch (ObjectDisposedException) { }
    }

    private void CancelStopCtsSafely()
    {
        try { _stopCts.Cancel(throwOnFirstException: false); }
        catch (ObjectDisposedException) { }
    }

    private enum NormalItemKind : byte
    {
        Message,
        Barrier,
    }

    private readonly record struct CriticalItem(ControlMessage Message, bool TrackInterruptionAdmission);

    private readonly record struct NormalItem(
        NormalItemKind Kind,
        ControlMessage Message,
        TaskCompletionSource<ControlVerdict>? MessageCompletion,
        TaskCompletionSource? BarrierCompletion)
    {
        public static NormalItem ForMessage(ControlMessage message, TaskCompletionSource<ControlVerdict> completion)
            => new(NormalItemKind.Message, message, completion, BarrierCompletion: null);

        public static NormalItem ForBarrier(TaskCompletionSource completion)
            => new(NormalItemKind.Barrier, default, MessageCompletion: null, completion);
    }
}
