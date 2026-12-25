using VoiceBox.Assistant.Diagnostics.Benchmarking.Contracts;
using VoiceBox.Assistant.Kernel.Signals;
using VoiceBox.Assistant.Modules.Recognition.Models;
using VoiceBox.Assistant.Runtime.Control.Contracts;
using VoiceBox.Assistant.Runtime.Control.Models;

namespace VoiceBox.Assistant.Runtime.Control;

/// <summary>
/// Dual-lane control mailbox with a single synchronization gate and a dedicated OS consumer thread:
/// - Critical lane (audio callbacks): bounded ring queue (capacity 8, 0-allocation steady state); overflow triggers VBX-CTRL-001.
/// - Normal lane (async completions and shutdown ingress barrier): bounded completion slots (capacity 24) with per-message verdict receipts.
/// Keeping one dedicated OS thread shields real-time barge-in dispatch from ThreadPool starvation while keeping synchronization minimal.
/// </summary>
internal sealed class ControlMailbox : IInterruptionAdmissionProgressView, IRecognitionSignalPublisher, IDisposable
{
    public const int CriticalCapacity = 8;
    public const int CompletionCapacity = 24;

    private const int CriticalBatchLimit = 8;
    private const string ConsumerThreadName = "voicebox-assistant-control-loop";

    private readonly object _gate = new();
    private readonly Queue<CriticalItem> _critical = new(CriticalCapacity);
    private readonly Queue<NormalItem> _normal = new(CompletionCapacity + 2);
    private readonly SemaphoreSlim _completionSlots = new(CompletionCapacity, CompletionCapacity);
    private readonly CancellationTokenSource _disposeCts = new();
    private int _slotUsers = 1; // 1 for the mailbox lifetime; decremented by Dispose() and each active slot waiter.

    private IControlMailboxHandler? _handler;
    private Task _loopTask = Task.CompletedTask;
    private TaskCompletionSource? _barrierCompletion;
    private AssistantFailure? _terminalFault;
    private long _nextOperationId;
    private int _consumerThreadId;
    private int _pendingInterruptionAdmissions;
    private int _acceptingSignals = 1;
    private bool _consumerWaiting;
    private bool _barrierLatched;
    private bool _barrierPassed;
    private bool _signalsFailed;
    private bool _terminalConsumed;
    private bool _started;
    private bool _terminated;
    private bool _stopRequested;
    private bool _disposed;

    public bool IsStarted
    {
        get { lock (_gate) return _started; }
    }

    public bool HasTerminalFault
    {
        get { lock (_gate) return _terminalFault is not null; }
    }

    public bool CanAcceptSignals => Volatile.Read(ref _acceptingSignals) != 0;

    public bool HasSettledAllInterruptionAdmissions => Volatile.Read(ref _pendingInterruptionAdmissions) == 0;

    public int AvailableCompletionSlots => _completionSlots.CurrentCount;

    public long NextOperationId() => Interlocked.Increment(ref _nextOperationId);

    async ValueTask<bool> IRecognitionSignalPublisher.PublishRecognitionStartedAsync(
        long turnId,
        long operationId,
        string sessionId,
        CancellationToken cancellationToken)
        => (await EnqueueAsync(ControlMessage.RecognitionStarted(turnId, operationId, sessionId), cancellationToken).ConfigureAwait(false)).Accepted;

    async ValueTask IRecognitionSignalPublisher.PublishRecognitionFailedAsync(RecognitionOutcome outcome, CancellationToken cancellationToken)
        => _ = await EnqueueAsync(
            ControlMessage.RecognitionFailed(outcome.TurnId, outcome.OperationId, outcome.Failure),
            cancellationToken).ConfigureAwait(false);

    public void NotifyPlaybackTransportStarted(long turnId) => _ = TryEnqueueCritical(ControlMessage.PlaybackTransportStarted(turnId));

    public void Bind(IControlMailboxHandler handler)
    {
        ArgumentNullException.ThrowIfNull(handler);
        lock (_gate)
        {
            if (_handler is not null)
                throw new InvalidOperationException("Control mailbox handler was already bound.");
            _handler = handler;
        }
    }

    public void EnsureStarted()
    {
        lock (_gate)
        {
            if (_started || _disposed)
                return;
            if (_handler is null)
                throw new InvalidOperationException("Control mailbox handler was never bound.");

            var completion = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            _loopTask = completion.Task;
            _started = true;
            var consumer = new Thread(() => RunConsumer(completion))
            {
                IsBackground = true,
                Name = ConsumerThreadName,
            };
            consumer.Start();
        }
    }

    /// <summary>
    /// Audio-callback-safe, 0-allocation critical lane enqueue.
    /// Returns false quietly if stopping/barrier-latched/disposed/faulted.
    /// Triggers terminal fault VBX-CTRL-001 on capacity overflow.
    /// </summary>
    public bool TryEnqueueCritical(in ControlMessage message, bool trackInterruptionAdmission = false)
    {
        lock (_gate)
        {
            if (!CanAcceptCriticalLocked())
                return false;

            if (_critical.Count >= CriticalCapacity)
            {
                TryTerminateLocked(new AssistantFailure("VBX-CTRL-001", "capacity", "ControlMailbox", "critical-lane-overflow"));
                return false;
            }

            if (trackInterruptionAdmission)
                Interlocked.Increment(ref _pendingInterruptionAdmissions);

            _critical.Enqueue(new CriticalItem(message, trackInterruptionAdmission));
            PulseConsumerIfWaitingLocked();
            return true;
        }
    }

    /// <summary>
    /// Enqueues a normal async completion message and awaits its <see cref="ControlVerdict"/> receipt.
    /// Post-barrier or shutdown admissions release their slot cleanly and return <see cref="ControlVerdict.Rejected"/>.
    /// </summary>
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
            CancellationToken waitToken = _disposeCts.Token;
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
            catch (OperationCanceledException) when (_disposeCts.IsCancellationRequested)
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
    /// Atomically closes ingress for new critical and normal messages and waits until all pre-barrier
    /// critical items and any in-flight handler execution have completed on the consumer thread.
    /// Idempotent across repeated stop and dispose calls.
    /// </summary>
    public async Task DrainAndCloseIngressAsync(CancellationToken cancellationToken = default)
    {
        Task waitTask;
        bool absorbWaitFault = false;
        lock (_gate)
        {
            _barrierLatched = true;
            Volatile.Write(ref _acceptingSignals, 0);
            if (!_started || _loopTask.IsCompleted || _barrierPassed)
                return;

            if (_disposed || _stopRequested || _terminated || _terminalFault is not null)
            {
                if (Environment.CurrentManagedThreadId == Volatile.Read(ref _consumerThreadId))
                    return;

                waitTask = _loopTask;
                absorbWaitFault = true;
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
        lock (_gate)
            return TryTerminateLocked(failure);
    }

    public void FailPendingSignals()
    {
        List<TaskCompletionSource<ControlVerdict>>? rejected = null;
        int releasedSlots = 0;

        lock (_gate)
        {
            _signalsFailed = true;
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

        CompleteRejected(rejected, releasedSlots);
    }

    public void FailAllPending() => DrainAndAbandonRemaining();

    /// <summary>Direct critical dequeue for deterministic zero-allocation unit tests.</summary>
    internal bool TryReadCriticalForTest(out ControlMessage message)
    {
        lock (_gate)
        {
            if (_critical.TryDequeue(out CriticalItem item))
            {
                if (item.TrackInterruptionAdmission)
                    Interlocked.Decrement(ref _pendingInterruptionAdmissions);
                message = item.Message;
                return true;
            }
        }

        message = default;
        return false;
    }

    public void RequestStop()
    {
        lock (_gate)
        {
            _stopRequested = true;
            _consumerWaiting = false;
            Monitor.PulseAll(_gate);
        }
    }

    public void WaitForCompletion()
    {
        Task loopTask;
        lock (_gate)
        {
            if (!_started)
                return;
            loopTask = _loopTask;
        }

        try { loopTask.GetAwaiter().GetResult(); }
        catch (OperationCanceledException) { }
    }

    public async Task WaitForCompletionAsync()
    {
        Task loopTask;
        lock (_gate)
        {
            if (!_started)
                return;
            loopTask = _loopTask;
        }

        try { await loopTask.ConfigureAwait(false); }
        catch (OperationCanceledException) { }
    }

    public void Dispose()
    {
        Task loopTask;
        lock (_gate)
        {
            if (_disposed)
                return;

            _disposed = true;
            _barrierLatched = true;
            _stopRequested = true;
            Volatile.Write(ref _acceptingSignals, 0);
            loopTask = _loopTask;
            _consumerWaiting = false;
            Monitor.PulseAll(_gate);
        }

        DrainAndAbandonRemaining();
        try { _disposeCts.Cancel(); } catch (ObjectDisposedException) { }
        try { loopTask.GetAwaiter().GetResult(); } catch { }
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
            _disposeCts.Dispose();
        }
    }

    private void RunConsumer(TaskCompletionSource completion)
    {
        Volatile.Write(ref _consumerThreadId, Environment.CurrentManagedThreadId);
        Exception? unhandled = null;
        try
        {
            RunLoop();
        }
        catch (Exception exception)
        {
            unhandled = exception;
        }

        DrainAndAbandonRemaining();
        if (unhandled is not null)
            completion.TrySetException(unhandled);
        else
            completion.TrySetResult();
    }

    private void RunLoop()
    {
        int consecutiveCritical = 0;

        while (true)
        {
            AssistantFailure? faultToConverge = null;
            CriticalItem critical = default;
            NormalItem normal = default;
            bool hasCritical = false;
            bool hasNormal = false;

            lock (_gate)
            {
                while (true)
                {
                    if (_stopRequested)
                        return;

                    if (_terminalFault is { } fault && !_terminalConsumed)
                    {
                        _terminalConsumed = true;
                        faultToConverge = fault;
                        break;
                    }

                    bool headIsBarrier = _normal.TryPeek(out NormalItem nextNormal) && nextNormal.Kind == NormalItemKind.Barrier;
                    if (_critical.Count > 0 && (headIsBarrier || consecutiveCritical < CriticalBatchLimit || _normal.Count == 0))
                    {
                        critical = _critical.Dequeue();
                        hasCritical = true;
                        consecutiveCritical++;
                        break;
                    }

                    if (_normal.Count > 0)
                    {
                        normal = _normal.Dequeue();
                        hasNormal = true;
                        consecutiveCritical = 0;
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

            if (faultToConverge is { } terminal)
            {
                ConvergeTerminalFault(terminal);
                return;
            }

            if (hasCritical)
            {
                if (!DispatchCritical(critical))
                    return;
                continue;
            }

            if (hasNormal)
            {
                if (normal.Kind == NormalItemKind.Message)
                    ReleaseCompletionSlot();
                if (!DispatchNormal(normal))
                    return;
            }
        }
    }

    private bool DispatchCritical(CriticalItem item)
    {
        try
        {
            if (_barrierPassed)
                return true;

            _ = _handler!.HandleMessage(item.Message);
            return true;
        }
        catch (Exception exception)
        {
            return HandleDispatchException(exception);
        }
        finally
        {
            if (item.TrackInterruptionAdmission)
                Interlocked.Decrement(ref _pendingInterruptionAdmissions);
        }
    }

    private bool DispatchNormal(NormalItem item)
    {
        if (item.Kind == NormalItemKind.Barrier)
        {
            lock (_gate)
                _barrierPassed = true;
            item.BarrierCompletion?.TrySetResult();
            return true;
        }

        if (_barrierPassed)
        {
            item.MessageCompletion?.TrySetResult(ControlVerdict.Rejected);
            return true;
        }

        try
        {
            ControlVerdict verdict = _handler!.HandleMessage(item.Message);
            item.MessageCompletion?.TrySetResult(verdict);
            return true;
        }
        catch (Exception exception)
        {
            item.MessageCompletion?.TrySetResult(ControlVerdict.Rejected);
            return HandleDispatchException(exception);
        }
    }

    private bool HandleDispatchException(Exception exception)
    {
        AssistantFailure faultToConverge;
        lock (_gate)
        {
            if (_disposed)
                return false;

            var failure = new AssistantFailure("VBX-CTRL-010", "handler", "ControlMailbox", exception.GetType().Name);
            _terminalFault ??= failure;
            Volatile.Write(ref _acceptingSignals, 0);
            _terminalConsumed = true;
            faultToConverge = _terminalFault.Value;
        }

        ConvergeTerminalFault(faultToConverge);
        return false;
    }

    private void ConvergeTerminalFault(AssistantFailure fault)
    {
        lock (_gate)
        {
            _terminated = true;
            Volatile.Write(ref _acceptingSignals, 0);
        }

        DrainAndAbandonRemaining();
        _handler!.HandleTerminalFault(fault);
    }

    private void DrainAndAbandonRemaining()
    {
        List<TaskCompletionSource<ControlVerdict>>? rejected = null;
        List<TaskCompletionSource>? barriers = null;
        int releasedSlots = 0;

        lock (_gate)
        {
            _signalsFailed = true;
            Volatile.Write(ref _acceptingSignals, 0);

            while (_critical.Count > 0)
            {
                CriticalItem critical = _critical.Dequeue();
                if (critical.TrackInterruptionAdmission)
                    Interlocked.Decrement(ref _pendingInterruptionAdmissions);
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

        CompleteRejected(rejected, releasedSlots);
        if (barriers is not null)
        {
            for (int i = 0; i < barriers.Count; i++)
                barriers[i].TrySetResult();
        }
    }

    private bool TryTerminateLocked(AssistantFailure failure)
    {
        if (_disposed || _terminalFault is not null)
            return false;

        _terminalFault = failure;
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
