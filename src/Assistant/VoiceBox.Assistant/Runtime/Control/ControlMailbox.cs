using VoiceBox.Assistant.Diagnostics.Benchmarking.Contracts;
using VoiceBox.Assistant.Kernel.Signals;
using VoiceBox.Assistant.Modules.Recognition.Models;
using VoiceBox.Assistant.Runtime.Control.Contracts;
using VoiceBox.Assistant.Runtime.Control.Models;
using VoiceBox.Assistant.Runtime.Control.Queues;

namespace VoiceBox.Assistant.Runtime.Control;

/// <summary>
/// Dual-lane bounded control mailbox with a dedicated single-consumer OS thread:
/// - Critical lane (audio callbacks): lock-free, 0-allocation MPSC queue (capacity 8); overflow triggers terminal fault VBX-CTRL-001.
/// - Normal + Lifecycle lane (async completions and lifecycle barriers): bounded MPSC queue (capacity 32 = 24 completion + 8 lifecycle slots)
///   carrying per-message <see cref="TaskCompletionSource{TResult}"/> receipts for <see cref="ControlVerdict"/>.
/// Post-barrier normal completions return <see cref="ControlVerdict.Rejected"/> cleanly without slot leaks or VBX-CTRL-004 faults.
/// </summary>
internal sealed class ControlMailbox : IInterruptionAdmissionProgressView, IRecognitionSignalPublisher, IDisposable
{
    public const int CriticalCapacity = 8;
    public const int CompletionCapacity = 24;
    public const int LifecycleCapacity = 8;
    public const int NormalAndLifecycleCapacity = CompletionCapacity + LifecycleCapacity;

    private const int CriticalBatchLimit = 8;
    private const string ConsumerThreadName = "voicebox-assistant-control-loop";

    private readonly BoundedMpscQueue<CriticalItem> _critical = new(CriticalCapacity);
    private readonly BoundedMpscQueue<NormalItem> _normalAndLifecycle = new(NormalAndLifecycleCapacity);
    private readonly SemaphoreSlim _completionSlots = new(CompletionCapacity, CompletionCapacity);
    private readonly SemaphoreSlim _lifecycleSlots = new(LifecycleCapacity, LifecycleCapacity);
    private readonly ManualResetEventSlim _wakeupEvent = new(initialState: false);
    private readonly CancellationTokenSource _stop = new();
    private readonly object _pendingLock = new();
    private readonly HashSet<TaskCompletionSource<ControlVerdict>> _pendingSignals = [];
    private readonly HashSet<TaskCompletionSource<ControlVerdict>> _pendingCommands = [];

    private IControlMailboxHandler? _handler;
    private Task _loopTask = Task.CompletedTask;
    private AssistantFailure _terminalFault;
    private long _nextOperationId;
    private int _pendingInterruptionAdmissions;
    private int _barrierLatched;
    private bool _barrierPassed;
    private bool _signalsFailed;
    private bool _allFailed;
    private int _hasTerminalFault;
    private int _terminalConsumed;
    private int _started;
    private int _consumerThreadId;
    private int _mutationDepth;
    private int _terminated;
    private int _disposed;
    private int _inFlightCriticalWriters;

    public int ConsumerThreadId => Volatile.Read(ref _consumerThreadId);

    public bool IsStarted => Volatile.Read(ref _started) != 0;

    public bool IsCompleted => Volatile.Read(ref _loopTask).IsCompleted;

    public bool IsTerminated => Volatile.Read(ref _terminated) != 0;

    public bool IsInMutation => Volatile.Read(ref _mutationDepth) != 0;

    public bool HasTerminalFault => Volatile.Read(ref _hasTerminalFault) != 0;

    public bool IsBarrierLatched => Volatile.Read(ref _barrierLatched) != 0;

    public bool CanAcceptSignals => Volatile.Read(ref _disposed) == 0 && !HasTerminalFault && !IsBarrierLatched && !IsTerminated;

    public bool CanEnqueueLifecycleCommand => Volatile.Read(ref _disposed) == 0 && !HasTerminalFault && !IsTerminated && !IsCompleted;

    public bool HasSettledAllInterruptionAdmissions => Volatile.Read(ref _pendingInterruptionAdmissions) == 0;

    public int AvailableCompletionSlots => _completionSlots.CurrentCount;

    public int PendingSignalCount
    {
        get
        {
            lock (_pendingLock)
                return _pendingSignals.Count;
        }
    }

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
        if (_handler is not null)
            throw new InvalidOperationException("Control mailbox handler was already bound.");
        _handler = handler;
    }

    public void EnsureStarted()
    {
        if (Volatile.Read(ref _started) != 0)
            return;

        lock (_pendingLock)
        {
            if (Volatile.Read(ref _started) != 0)
                return;
            if (_handler is null)
                throw new InvalidOperationException("Control mailbox handler was never bound.");

            var completion = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            Volatile.Write(ref _loopTask, completion.Task);
            Volatile.Write(ref _started, 1);
            StartConsumerThread(completion, _stop.Token);
        }
    }

    public void BeginMutation(string context)
    {
        if (Interlocked.Exchange(ref _mutationDepth, 1) != 0)
            throw new InvalidOperationException($"ControlMailbox received concurrent {context}.");
    }

    public void EndMutation() => Volatile.Write(ref _mutationDepth, 0);

    public void MarkTerminated() => Volatile.Write(ref _terminated, 1);

    /// <summary>
    /// Audio-callback-safe, lock-free, 0-allocation critical lane enqueue.
    /// Returns false quietly if stopping/barrier-latched/disposed/faulted.
    /// Triggers terminal fault VBX-CTRL-001 on capacity overflow.
    /// </summary>
    public bool TryEnqueueCritical(in ControlMessage message, bool trackInterruptionAdmission = false)
    {
        if (!CanAcceptCritical())
            return false;

        bool overflow = false;
        Interlocked.Increment(ref _inFlightCriticalWriters);
        try
        {
            if (!CanAcceptCritical())
                return false;

            if (trackInterruptionAdmission)
            {
                Interlocked.Increment(ref _pendingInterruptionAdmissions);
                if (!CanAcceptCritical())
                {
                    Interlocked.Decrement(ref _pendingInterruptionAdmissions);
                    return false;
                }
            }

            bool written;
            try
            {
                written = _critical.TryWrite(new CriticalItem(message, trackInterruptionAdmission));
            }
            catch (ObjectDisposedException)
            {
                if (trackInterruptionAdmission)
                    Interlocked.Decrement(ref _pendingInterruptionAdmissions);
                return false;
            }

            if (!written)
            {
                if (trackInterruptionAdmission)
                    Interlocked.Decrement(ref _pendingInterruptionAdmissions);
                overflow = true;
            }
            else
            {
                SignalWakeup();
                return true;
            }
        }
        finally
        {
            Interlocked.Decrement(ref _inFlightCriticalWriters);
        }

        if (overflow)
            TryTerminate(new AssistantFailure("VBX-CTRL-001", "capacity", "ControlMailbox", "critical-lane-overflow"));
        return false;
    }

    private bool CanAcceptCritical()
        => Volatile.Read(ref _disposed) == 0 &&
           Volatile.Read(ref _hasTerminalFault) == 0 &&
           Volatile.Read(ref _barrierLatched) == 0 &&
           Volatile.Read(ref _terminated) == 0;

    /// <summary>
    /// Enqueues a normal async completion message and awaits its <see cref="ControlVerdict"/> receipt.
    /// Post-barrier or shutdown admissions release their slot cleanly and return <see cref="ControlVerdict.Rejected"/>.
    /// </summary>
    public async ValueTask<ControlVerdict> EnqueueAsync(ControlMessage message, CancellationToken cancellationToken = default)
    {
        if (!CanAcceptSignals)
            return ControlVerdict.Rejected;

        try
        {
            await _completionSlots.WaitAsync(cancellationToken).ConfigureAwait(false);
        }
        catch (ObjectDisposedException)
        {
            return ControlVerdict.Rejected;
        }

        TaskCompletionSource<ControlVerdict>? completion = null;
        bool enqueued = false;
        try
        {
            if (!CanAcceptSignals)
                return ControlVerdict.Rejected;

            completion = new TaskCompletionSource<ControlVerdict>(TaskCreationOptions.RunContinuationsAsynchronously);
            lock (_pendingLock)
            {
                if (_signalsFailed || _allFailed || !CanAcceptSignals)
                    return ControlVerdict.Rejected;
                _pendingSignals.Add(completion);
            }

            bool written;
            try
            {
                written = _normalAndLifecycle.TryWrite(new NormalItem(NormalItemKind.Message, message, default, completion));
            }
            catch (ObjectDisposedException)
            {
                UntrackSignal(completion);
                return ControlVerdict.Rejected;
            }

            if (!written)
            {
                UntrackSignal(completion);
                TryTerminate(new AssistantFailure("VBX-CTRL-004", "completion", "ControlMailbox", "completion-admission-failed"));
                return ControlVerdict.Rejected;
            }

            enqueued = true;
            SignalWakeup();
        }
        finally
        {
            if (!enqueued)
            {
                try { _completionSlots.Release(); }
                catch (ObjectDisposedException) { }
            }
        }

        try
        {
            return await completion.Task.WaitAsync(cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            UntrackSignal(completion);
        }
    }

    /// <summary>
    /// Enqueues a reserved lifecycle command (Start, Stop, Dispose). Barrier commands atomically latch
    /// the post-barrier gate and drain all pre-barrier critical items before completing.
    /// </summary>
    public async Task EnqueueCommandAsync(RuntimeCommandKind kind, CancellationToken cancellationToken = default)
    {
        if (!CanEnqueueLifecycleCommand)
            return;

        try
        {
            await _lifecycleSlots.WaitAsync(cancellationToken).ConfigureAwait(false);
        }
        catch (ObjectDisposedException)
        {
            return;
        }

        TaskCompletionSource<ControlVerdict>? completion = null;
        bool enqueued = false;
        try
        {
            if (!CanEnqueueLifecycleCommand)
                return;

            completion = new TaskCompletionSource<ControlVerdict>(TaskCreationOptions.RunContinuationsAsynchronously);
            lock (_pendingLock)
            {
                if (_allFailed || !CanEnqueueLifecycleCommand)
                    return;
                _pendingCommands.Add(completion);
            }

            bool isBarrier = kind is RuntimeCommandKind.Stop or RuntimeCommandKind.Dispose;
            if (isBarrier)
                Interlocked.Exchange(ref _barrierLatched, 1);

            NormalItemKind itemKind = isBarrier ? NormalItemKind.Barrier : NormalItemKind.LifecycleCommand;
            bool written;
            try
            {
                written = _normalAndLifecycle.TryWrite(new NormalItem(itemKind, default, kind, completion));
            }
            catch (ObjectDisposedException)
            {
                UntrackCommand(completion);
                return;
            }

            if (!written)
            {
                UntrackCommand(completion);
                TryTerminate(new AssistantFailure("VBX-CTRL-003", "lifecycle", "ControlMailbox", "lifecycle-admission-failed"));
                return;
            }

            enqueued = true;
            SignalWakeup();
        }
        finally
        {
            if (!enqueued)
            {
                try { _lifecycleSlots.Release(); }
                catch (ObjectDisposedException) { }
            }
        }

        try
        {
            _ = await completion.Task.WaitAsync(cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            UntrackCommand(completion);
        }
    }

    public bool TryTerminate(AssistantFailure failure)
    {
        if (Volatile.Read(ref _disposed) != 0)
            return false;
        if (Interlocked.CompareExchange(ref _hasTerminalFault, 1, 0) != 0)
            return false;

        _terminalFault = failure;
        Volatile.Write(ref _hasTerminalFault, 2);
        SignalWakeup();
        return true;
    }

    public void FailPendingSignals()
    {
        TaskCompletionSource<ControlVerdict>[] signals;
        lock (_pendingLock)
        {
            _signalsFailed = true;
            signals = [.. _pendingSignals];
            _pendingSignals.Clear();
        }

        for (int i = 0; i < signals.Length; i++)
            signals[i].TrySetResult(ControlVerdict.Rejected);
    }

    public void FailAllPending(string reason)
    {
        TaskCompletionSource<ControlVerdict>[] signals;
        TaskCompletionSource<ControlVerdict>[] commands;
        lock (_pendingLock)
        {
            _signalsFailed = true;
            _allFailed = true;
            signals = [.. _pendingSignals];
            commands = [.. _pendingCommands];
            _pendingSignals.Clear();
            _pendingCommands.Clear();
        }

        for (int i = 0; i < signals.Length; i++)
            signals[i].TrySetResult(ControlVerdict.Rejected);
        for (int i = 0; i < commands.Length; i++)
            commands[i].TrySetResult(ControlVerdict.Rejected);
    }

    /// <summary>Direct critical dequeue for deterministic zero-allocation unit tests.</summary>
    internal bool TryReadCriticalForTest(out ControlMessage message)
    {
        if (_critical.TryRead(out CriticalItem item))
        {
            if (item.TrackInterruptionAdmission)
                Interlocked.Decrement(ref _pendingInterruptionAdmissions);
            message = item.Message;
            return true;
        }

        message = default;
        return false;
    }

    public void RequestStop()
    {
        try { _stop.Cancel(); }
        catch (ObjectDisposedException) { }
        SignalWakeup();
    }

    public void WaitForCompletion()
    {
        if (!IsStarted)
            return;

        try { Volatile.Read(ref _loopTask).GetAwaiter().GetResult(); }
        catch (OperationCanceledException) { }
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;

        try
        {
            Interlocked.Exchange(ref _barrierLatched, 1);
            FailAllPending("disposed");
            RequestStop();
            try { WaitForCompletion(); } catch { }
            DrainAndAbandonRemaining();
        }
        finally
        {
            try { _wakeupEvent.Dispose(); } catch { }
            try { _stop.Dispose(); } catch { }
            try { _completionSlots.Dispose(); } catch { }
            try { _lifecycleSlots.Dispose(); } catch { }
            try { _critical.Dispose(); } catch { }
            try { _normalAndLifecycle.Dispose(); } catch { }
        }
    }

    private void StartConsumerThread(TaskCompletionSource completion, CancellationToken cancellationToken)
    {
        var consumer = new Thread(() => RunConsumer(completion, cancellationToken))
        {
            IsBackground = true,
            Name = ConsumerThreadName,
        };
        consumer.Start();
    }

    private void RunConsumer(TaskCompletionSource completion, CancellationToken cancellationToken)
    {
        try
        {
            Volatile.Write(ref _consumerThreadId, Environment.CurrentManagedThreadId);
            RunLoop(cancellationToken);
            completion.TrySetResult();
        }
        catch (OperationCanceledException exception)
        {
            completion.TrySetCanceled(exception.CancellationToken);
        }
        catch (Exception exception)
        {
            completion.TrySetException(exception);
        }
        finally
        {
            DrainAndAbandonRemaining();
            FailAllPending("consumer-stopped");
        }
    }

    private void RunLoop(CancellationToken cancellationToken)
    {
        while (true)
        {
            cancellationToken.ThrowIfCancellationRequested();

            if (TryConsumeTerminalFault(out AssistantFailure fault))
            {
                ConvergeTerminalFault(fault);
                return;
            }

            bool processedAny = false;

            // Drain a bounded batch from Critical lane so audio interrupts experience minimal latency
            // without starving Normal completions or Lifecycle commands.
            for (int i = 0; i < CriticalBatchLimit; i++)
            {
                if (!_critical.TryRead(out CriticalItem critical))
                    break;

                processedAny = true;
                if (!DispatchCritical(critical, cancellationToken))
                    return;

                if (TryConsumeTerminalFault(out fault))
                {
                    ConvergeTerminalFault(fault);
                    return;
                }
            }

            if (_normalAndLifecycle.TryRead(out NormalItem normal))
            {
                processedAny = true;
                ReleaseNormalSlot(normal.Kind);
                if (!DispatchNormal(normal, cancellationToken))
                    return;

                if (TryConsumeTerminalFault(out fault))
                {
                    ConvergeTerminalFault(fault);
                    return;
                }
            }

            if (processedAny)
                continue;

            // Single-waiter StoreLoad protocol: Reset -> MemoryBarrier -> re-check -> Wait.
            _wakeupEvent.Reset();
            Interlocked.MemoryBarrier();
            if (HasPendingWork())
                continue;

            _wakeupEvent.Wait(cancellationToken);
        }
    }

    private bool DispatchCritical(CriticalItem item, CancellationToken cancellationToken)
    {
        try
        {
            if (_barrierPassed)
                return true;

            _ = Complete(_handler!.HandleMessageAsync(item.Message, cancellationToken));
            return true;
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            throw;
        }
        catch (Exception exception)
        {
            if (Volatile.Read(ref _disposed) != 0)
                return false;

            var failure = new AssistantFailure("VBX-CTRL-010", "handler", "ControlMailbox", exception.GetType().Name);
            TryTerminate(failure);
            if (TryConsumeTerminalFault(out AssistantFailure latched))
                ConvergeTerminalFault(latched);
            else
                ConvergeTerminalFault(failure);
            return false;
        }
        finally
        {
            if (item.TrackInterruptionAdmission)
                Interlocked.Decrement(ref _pendingInterruptionAdmissions);
        }
    }

    private bool DispatchNormal(NormalItem item, CancellationToken cancellationToken)
    {
        if (item.Kind == NormalItemKind.Barrier)
        {
            if (!DrainPreBarrierCritical(cancellationToken))
            {
                item.Completion?.TrySetResult(ControlVerdict.Rejected);
                return false;
            }

            _barrierPassed = true;
            item.Completion?.TrySetResult(new ControlVerdict(Accepted: true, StateChanged: false, PublicationSequence: 0));
            return true;
        }

        if (item.Kind == NormalItemKind.LifecycleCommand)
        {
            item.Completion?.TrySetResult(new ControlVerdict(Accepted: true, StateChanged: false, PublicationSequence: 0));
            return true;
        }

        if (_barrierPassed)
        {
            item.Completion?.TrySetResult(ControlVerdict.Rejected);
            return true;
        }

        try
        {
            ControlVerdict verdict = Complete(_handler!.HandleMessageAsync(item.Message, cancellationToken));
            item.Completion?.TrySetResult(verdict);
            return true;
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            item.Completion?.TrySetResult(ControlVerdict.Rejected);
            throw;
        }
        catch (Exception exception)
        {
            item.Completion?.TrySetResult(ControlVerdict.Rejected);
            if (Volatile.Read(ref _disposed) != 0)
                return false;

            var failure = new AssistantFailure("VBX-CTRL-010", "handler", "ControlMailbox", exception.GetType().Name);
            TryTerminate(failure);
            if (TryConsumeTerminalFault(out AssistantFailure latched))
                ConvergeTerminalFault(latched);
            else
                ConvergeTerminalFault(failure);
            return false;
        }
    }

    private bool DrainPreBarrierCritical(CancellationToken cancellationToken)
    {
        var spin = new SpinWait();
        while (true)
        {
            cancellationToken.ThrowIfCancellationRequested();
            while (_critical.TryRead(out CriticalItem critical))
            {
                if (!DispatchCritical(critical, cancellationToken))
                    return false;
                if (TryConsumeTerminalFault(out AssistantFailure fault))
                {
                    ConvergeTerminalFault(fault);
                    return false;
                }
            }

            if (!_critical.HasInFlightWrites)
                return true;
            spin.SpinOnce();
        }
    }

    private void ConvergeTerminalFault(AssistantFailure fault)
    {
        MarkTerminated();
        DrainAndAbandonRemaining();
        FailAllPending("terminal-fault");
        _handler!.HandleTerminalFault(fault);
    }

    private void DrainAndAbandonRemaining()
    {
        var spin = new SpinWait();
        while (Volatile.Read(ref _inFlightCriticalWriters) > 0)
            spin.SpinOnce();

        while (true)
        {
            while (_critical.TryRead(out CriticalItem critical))
            {
                if (critical.TrackInterruptionAdmission)
                    Interlocked.Decrement(ref _pendingInterruptionAdmissions);
            }

            if (!_critical.HasInFlightWrites)
                break;
            spin.SpinOnce();
        }

        while (_normalAndLifecycle.TryRead(out NormalItem normal))
        {
            ReleaseNormalSlot(normal.Kind);
            normal.Completion?.TrySetResult(ControlVerdict.Rejected);
        }
    }

    private void ReleaseNormalSlot(NormalItemKind kind)
    {
        try
        {
            if (kind == NormalItemKind.Message)
                _completionSlots.Release();
            else
                _lifecycleSlots.Release();
        }
        catch (ObjectDisposedException)
        {
        }
    }

    private bool TryConsumeTerminalFault(out AssistantFailure fault)
    {
        if (Volatile.Read(ref _hasTerminalFault) == 2 && Interlocked.Exchange(ref _terminalConsumed, 1) == 0)
        {
            fault = _terminalFault;
            return true;
        }

        fault = default;
        return false;
    }

    private bool HasPendingWork()
        => _critical.TryPeek(out _) ||
           _normalAndLifecycle.TryPeek(out _) ||
           (Volatile.Read(ref _hasTerminalFault) == 2 && Volatile.Read(ref _terminalConsumed) == 0);

    private void SignalWakeup()
    {
        Interlocked.MemoryBarrier();
        if (Volatile.Read(ref _disposed) != 0)
            return;

        try
        {
            if (!_wakeupEvent.IsSet)
                _wakeupEvent.Set();
        }
        catch (ObjectDisposedException)
        {
        }
    }

    private void UntrackSignal(TaskCompletionSource<ControlVerdict> completion)
    {
        lock (_pendingLock)
            _pendingSignals.Remove(completion);
    }

    private void UntrackCommand(TaskCompletionSource<ControlVerdict> completion)
    {
        lock (_pendingLock)
            _pendingCommands.Remove(completion);
    }

    private static ControlVerdict Complete(ValueTask<ControlVerdict> task)
        => task.IsCompletedSuccessfully ? task.GetAwaiter().GetResult() : task.AsTask().GetAwaiter().GetResult();

    private enum NormalItemKind : byte
    {
        Message,
        LifecycleCommand,
        Barrier,
    }

    private readonly record struct CriticalItem(ControlMessage Message, bool TrackInterruptionAdmission);

    private readonly record struct NormalItem(
        NormalItemKind Kind,
        ControlMessage Message,
        RuntimeCommandKind CommandKind,
        TaskCompletionSource<ControlVerdict>? Completion);
}
