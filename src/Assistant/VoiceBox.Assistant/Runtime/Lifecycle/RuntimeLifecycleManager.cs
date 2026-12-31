using System.Runtime.ExceptionServices;
using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.CoreDomain.Context;
using VoiceBox.Assistant.CoreDomain.Contracts;
using VoiceBox.Assistant.CoreDomain.State;
using VoiceBox.Assistant.Runtime.Context;
using VoiceBox.Assistant.Runtime.Events;

namespace VoiceBox.Assistant.Runtime.Lifecycle;

/// <summary>
/// 统一运行时生命周期管理器。通过构造函数接收确定拓扑顺序的 <see cref="ILifecycleParticipant"/> 列表（零 Bind* 回绑）：
/// - 按序启动（失败逆序回滚），直到事件队列排空并推进 <see cref="LifecyclePhase.Running"/> 后才打开 <see cref="InputGate"/>（修复 BUG-01）；
/// - 预取消启动必收敛至 <see cref="LifecyclePhase.Stopped"/> 并送达终态事件（修复 BUG-17）；
/// - 停机原子收敛 <see cref="StateStore"/> 清空活跃回合、用户焦点与唤醒模式，关闭任务栅栏并完整退出参与者（修复 BUG-02 / BUG-08 / BUG-13 / BUG-16 / BUG-20）；
/// - 未启动实例直接释放零线程启动，事件分发线程重入释放异步延后避免死锁。
/// </summary>
internal sealed class RuntimeLifecycleManager : IDisposable, IAsyncDisposable
{
    private readonly object _disposalOwner;
    private readonly RuntimeContext _runtime;
    private readonly AssistantStopSignal _stopSignal;
    private readonly AssistantTaskSupervisor _tasks;
    private readonly AssistantEventDispatcher _events;
    private readonly IReadOnlyList<ILifecycleParticipant> _participants;
    private readonly ILogger _logger;
    private readonly Lock _sync = new();
    private readonly List<ILifecycleParticipant> _startedParticipants = [];

    private Task _startupTask = Task.CompletedTask;
    private Task? _stopTask;
    private Task? _disposeTask;
    private int _disposed;
    private int _faultStopScheduled;
    private int _participantsDisposed;

    public RuntimeLifecycleManager(
        object disposalOwner,
        RuntimeContext runtime,
        AssistantStopSignal stopSignal,
        AssistantTaskSupervisor tasks,
        AssistantEventDispatcher events,
        IReadOnlyList<ILifecycleParticipant> participants,
        ILogger logger)
    {
        _disposalOwner = disposalOwner ?? throw new ArgumentNullException(nameof(disposalOwner));
        _runtime = runtime ?? throw new ArgumentNullException(nameof(runtime));
        _stopSignal = stopSignal ?? throw new ArgumentNullException(nameof(stopSignal));
        _tasks = tasks ?? throw new ArgumentNullException(nameof(tasks));
        _events = events ?? throw new ArgumentNullException(nameof(events));
        _participants = participants ?? throw new ArgumentNullException(nameof(participants));
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));

        _ = _runtime.Faults.FirstFaultTask.ContinueWith(
            static (_, state) => ((RuntimeLifecycleManager)state!).OnFatalFaultRecorded(),
            this,
            CancellationToken.None,
            TaskContinuationOptions.ExecuteSynchronously,
            TaskScheduler.Default);
    }

    public LifecyclePhase Phase => _runtime.State.Current.Phase;

    public bool IsDisposed => Volatile.Read(ref _disposed) != 0;

    public bool IsStopping => _stopSignal.IsStopping || IsDisposed || Phase is LifecyclePhase.Stopping or LifecyclePhase.Stopped or LifecyclePhase.Disposed;

    public bool CanOpenInput => !IsStopping && Phase == LifecyclePhase.Running;

    public void ThrowIfDisposed() => ObjectDisposedException.ThrowIf(IsDisposed, _disposalOwner);

    public async Task StartAsync(CancellationToken cancellationToken = default)
    {
        ThrowIfDisposed();
        var startupCompletion = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

        lock (_sync)
        {
            ThrowIfDisposed();
            if (!_runtime.State.TryAdvancePhase(LifecyclePhase.Starting, out _, out _))
                throw new InvalidOperationException("VoiceAssistant 已启动, 不可重复 Start。");

            _startupTask = startupCompletion.Task;
            _stopTask = null;
        }

        try
        {
            cancellationToken.ThrowIfCancellationRequested();
            _events.Start();

            using var startupCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, _stopSignal.Token);
            for (int i = 0; i < _participants.Count; i++)
            {
                startupCts.Token.ThrowIfCancellationRequested();
                ILifecycleParticipant participant = _participants[i];
                // 先登记再启动，确保参与者中途抛异常时也会被逆序回滚 StopAsync 清理（避免半启动资源泄露）。
                lock (_sync)
                    _startedParticipants.Add(participant);
                await participant.StartAsync(startupCts.Token).ConfigureAwait(false);
            }

            startupCts.Token.ThrowIfCancellationRequested();
            await _events.DrainAsync(startupCts.Token).ConfigureAwait(false);
            startupCts.Token.ThrowIfCancellationRequested();

            lock (_sync)
            {
                if (!_runtime.State.TryAdvancePhase(LifecyclePhase.Running, out _, out _))
                    throw new OperationCanceledException(startupCts.Token);

                if (CanOpenInput)
                    _runtime.InputGate.Open();
            }
            if (_runtime.IsStopping)
                _runtime.InputGate.Close();
            _logger.LogInformation(new EventId(1000, "Started"), "VoiceAssistant started.");
            startupCompletion.TrySetResult();
        }
        catch
        {
            await RollbackFailedStartAsync().ConfigureAwait(false);
            startupCompletion.TrySetResult();
            throw;
        }
    }

    public Task StopAsync(CancellationToken cancellationToken = default)
    {
        Task startupTask;
        TaskCompletionSource? stopCompletion;
        Task stopTask;

        lock (_sync)
        {
            if (_stopTask is not null)
            {
                stopTask = _stopTask;
                return cancellationToken.CanBeCanceled ? stopTask.WaitAsync(cancellationToken) : stopTask;
            }

            if (IsDisposed)
                return Task.CompletedTask;

            stopTask = PrepareStopLocked(out startupTask, out stopCompletion);
        }

        stopTask = StartPreparedStop(stopTask, startupTask, stopCompletion);
        return cancellationToken.CanBeCanceled ? stopTask.WaitAsync(cancellationToken) : stopTask;
    }

    public void ConvergeFault(AssistantFailure failure)
    {
        _ = _runtime.Faults.TryRecord(failure);
        OnFatalFaultRecorded();
    }

    private void OnFatalFaultRecorded()
    {
        _runtime.Control.FailPendingSignals();

        if (Phase is LifecyclePhase.Created or LifecyclePhase.Stopped or LifecyclePhase.Disposed)
            return;

        if (Interlocked.Exchange(ref _faultStopScheduled, 1) != 0)
            return;

        _ = _tasks.Track(Task.Run(StopAfterFaultAsync), "runtime.fatal-stop", ownerTurnId: null, awaitOnStop: false);
    }

    public void Dispose()
    {
        bool onDispatchThread = _events.IsOnDispatchThread;
        Task disposeTask = BeginDispose(deferAsync: onDispatchThread);
        if (!onDispatchThread)
        {
            try { disposeTask.GetAwaiter().GetResult(); } catch { }
        }
    }

    public ValueTask DisposeAsync()
    {
        Task disposeTask = BeginDispose(deferAsync: true);
        return disposeTask.IsCompleted ? ValueTask.CompletedTask : new ValueTask(disposeTask);
    }

    private async Task RollbackFailedStartAsync()
    {
        _runtime.InputGate.Close();
        _stopSignal.SignalStop();
        _runtime.Control.FailPendingSignals();
        try { await _runtime.Control.DrainAndCloseIngressAsync().ConfigureAwait(false); } catch { }

        ILifecycleParticipant[] started;
        lock (_sync)
        {
            started = _startedParticipants.ToArray();
            _startedParticipants.Clear();
        }

        for (int i = started.Length - 1; i >= 0; i--)
        {
            try { await started[i].StopAsync().ConfigureAwait(false); }
            catch (Exception ex) { _logger.LogWarning(ex, "Rollback stop failed for participant {Participant}.", started[i].Name); }
        }

        _runtime.Control.RequestStop();
        await _tasks.CloseAndWaitForCompletionAsync().ConfigureAwait(false);
        _runtime.AudioBuffer.Reset();

        if (_runtime.State.TryConvergeTerminal(LifecyclePhase.Stopped, out AssistantSnapshot previous, out _))
            _events.PublishTerminalStopped(previous.PublicState);

        try { await _events.DrainAsync().ConfigureAwait(false); } catch { }
        try { await _events.DisposeAsync().ConfigureAwait(false); } catch { }
    }

    private Task PrepareStopLocked(out Task startupTask, out TaskCompletionSource? stopCompletion)
    {
        startupTask = _startupTask;
        stopCompletion = null;
        if (_stopTask is not null)
            return _stopTask;

        LifecyclePhase current = Phase;
        if (current is LifecyclePhase.Created or LifecyclePhase.Stopped or LifecyclePhase.Disposed)
            return Task.CompletedTask;

        _ = _runtime.State.TryAdvancePhase(LifecyclePhase.Stopping, out _, out _);
        _runtime.InputGate.Close();
        stopCompletion = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        _stopTask = stopCompletion.Task;
        return _stopTask;
    }

    private Task StartPreparedStop(Task stopTask, Task startupTask, TaskCompletionSource? stopCompletion)
    {
        if (stopCompletion is null)
            return stopTask;

        _runtime.InputGate.Close();
        _stopSignal.SignalStop();
        _runtime.Control.FailPendingSignals();

        Task runner = _events.IsOnDispatchThread
            ? Task.Run(() => CompleteStopAfterStartupAsync(startupTask, stopCompletion))
            : CompleteStopAfterStartupAsync(startupTask, stopCompletion);
        _ = _tasks.Track(runner, "runtime.stop-after-startup", ownerTurnId: null, awaitOnStop: false);
        return stopTask;
    }

    private async Task CompleteStopAfterStartupAsync(Task startupTask, TaskCompletionSource stopCompletion)
    {
        try
        {
            await startupTask.ConfigureAwait(false);

            // If startup itself rolled back to Stopped/Disposed, no further stop teardown is needed.
            if (Phase is not (LifecyclePhase.Stopped or LifecyclePhase.Disposed))
                await StopRuntimeAsync().ConfigureAwait(false);

            stopCompletion.TrySetResult();
        }
        catch (Exception ex)
        {
            lock (_sync)
            {
                if (ReferenceEquals(_stopTask, stopCompletion.Task) && Phase is not (LifecyclePhase.Stopped or LifecyclePhase.Disposed))
                    _stopTask = null;
            }
            stopCompletion.TrySetException(ex);
        }
    }

    private async Task StopRuntimeAsync()
    {
        _logger.LogDebug("VoiceAssistant stopping...");
        _runtime.InputGate.Close();
        _stopSignal.SignalStop();
        try { await _runtime.Control.DrainAndCloseIngressAsync().ConfigureAwait(false); } catch { }

        ILifecycleParticipant[] started;
        lock (_sync)
        {
            started = _startedParticipants.ToArray();
            _startedParticipants.Clear();
        }

        Exception? firstFailure = null;
        for (int i = started.Length - 1; i >= 0; i--)
        {
            try
            {
                await started[i].StopAsync().ConfigureAwait(false);
            }
            catch (Exception ex)
            {
                firstFailure ??= ex;
                _logger.LogWarning(ex, "Stop lifecycle participant {Participant} failed.", started[i].Name);
            }
        }

        _runtime.Control.RequestStop();
        await _tasks.CloseAndWaitForCompletionAsync().ConfigureAwait(false);
        _runtime.AudioBuffer.Reset();

        if (_runtime.State.TryConvergeTerminal(LifecyclePhase.Stopped, out AssistantSnapshot previous, out _))
            _events.PublishTerminalStopped(previous.PublicState);

        try { await _events.DrainAsync().ConfigureAwait(false); } catch { }
        _logger.LogInformation(new EventId(1001, "Stopped"), "VoiceAssistant stopped.");

        if (firstFailure is not null)
            ExceptionDispatchInfo.Capture(firstFailure).Throw();
    }

    private async Task StopAfterFaultAsync()
    {
        try
        {
            await StopAsync().ConfigureAwait(false);
        }
        catch (Exception stopError)
        {
            _logger.LogCritical(stopError, "VoiceAssistant failed to stop after a fatal control-plane fault.");
        }
    }

    private Task BeginDispose(bool deferAsync)
    {
        bool neverStarted;
        Task startupTask;
        TaskCompletionSource? stopCompletion;
        Task stopTask;
        TaskCompletionSource disposeCompletion;

        lock (_sync)
        {
            if (Interlocked.Exchange(ref _disposed, 1) != 0)
                return _disposeTask ?? Task.CompletedTask;

            disposeCompletion = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            _disposeTask = disposeCompletion.Task;
            neverStarted = Phase == LifecyclePhase.Created;
            if (neverStarted)
            {
                _ = _runtime.State.TryConvergeTerminal(LifecyclePhase.Disposed, out _, out _);
                startupTask = Task.CompletedTask;
                stopCompletion = null;
                stopTask = Task.CompletedTask;
            }
            else
            {
                stopTask = PrepareStopLocked(out startupTask, out stopCompletion);
            }
        }

        _runtime.InputGate.Close();
        _stopSignal.SignalStop();

        if (neverStarted)
        {
            if (deferAsync)
            {
                _ = _tasks.Track(
                    Task.Run(() => DisposeUnstartedAsync(disposeCompletion)),
                    "runtime.dispose-unstarted",
                    ownerTurnId: null,
                    awaitOnStop: false);
                return disposeCompletion.Task;
            }

            try
            {
                DisposeUnstartedAsync(disposeCompletion).GetAwaiter().GetResult();
            }
            catch
            {
            }
            return disposeCompletion.Task;
        }

        stopTask = StartPreparedStop(stopTask, startupTask, stopCompletion);
        if (deferAsync)
        {
            _ = _tasks.Track(
                Task.Run(() => FinalizeDisposeAsync(stopTask, disposeCompletion)),
                "runtime.deferred-dispose",
                ownerTurnId: null,
                awaitOnStop: false);
            return disposeCompletion.Task;
        }

        try
        {
            FinalizeDisposeAsync(stopTask, disposeCompletion).GetAwaiter().GetResult();
        }
        catch
        {
        }
        return disposeCompletion.Task;
    }

    private async Task DisposeUnstartedAsync(TaskCompletionSource disposeCompletion)
    {
        try
        {
            // Unstarted disposal never starts control or event workers.
            _runtime.Control.FailAllPending();
            await DisposeParticipantsOnceAsync().ConfigureAwait(false);
            try { await _events.DisposeAsync().ConfigureAwait(false); } catch { }
            try { _runtime.Control.Dispose(); } catch { }
            try { _stopSignal.Dispose(); } catch { }
        }
        finally
        {
            disposeCompletion.TrySetResult();
        }
    }

    private async Task FinalizeDisposeAsync(Task stopTask, TaskCompletionSource disposeCompletion)
    {
        try
        {
            try { await stopTask.ConfigureAwait(false); } catch { }
            _runtime.Control.FailPendingSignals();
            try { await _runtime.Control.DrainAndCloseIngressAsync().ConfigureAwait(false); } catch { }
            _runtime.Control.FailAllPending();
            _runtime.Control.RequestStop();
            await DisposeParticipantsOnceAsync().ConfigureAwait(false);
            try { await _events.DrainAsync().ConfigureAwait(false); } catch { }
            try { await _events.DisposeAsync().ConfigureAwait(false); } catch { }
            try { _runtime.Control.Dispose(); } catch { }
            try { _stopSignal.Dispose(); } catch { }
            _ = _runtime.State.TryConvergeTerminal(LifecyclePhase.Disposed, out _, out _);
        }
        finally
        {
            disposeCompletion.TrySetResult();
        }
    }

    private async Task DisposeParticipantsOnceAsync()
    {
        if (Interlocked.Exchange(ref _participantsDisposed, 1) != 0)
            return;

        for (int i = _participants.Count - 1; i >= 0; i--)
        {
            try { await _participants[i].DisposeAsync().ConfigureAwait(false); }
            catch (Exception ex) { _logger.LogWarning(ex, "Dispose lifecycle participant {Participant} failed.", _participants[i].Name); }
        }
    }
}
