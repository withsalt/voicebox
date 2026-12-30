using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using System.Runtime.ExceptionServices;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.Kernel.Signals;
using VoiceBox.Assistant.Modules.AudioFrontend.Contracts;
using VoiceBox.Assistant.Modules.BargeIn.Controllers;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Contracts;
using VoiceBox.Assistant.Modules.Playback.Controllers;
using VoiceBox.Assistant.Modules.Recognition.Controllers;
using VoiceBox.Assistant.Modules.Response.Adapters;
using VoiceBox.Assistant.Modules.Response.Controllers;
using VoiceBox.Assistant.Modules.Speaker.Contracts;
using VoiceBox.Assistant.Modules.TurnBoundary.Controllers;
using VoiceBox.Assistant.Modules.Wakeup.Controllers;
using VoiceBox.Assistant.Realtime.Buffering;
using VoiceBox.Assistant.Runtime.Contracts;
using VoiceBox.Assistant.Runtime.Control;
using VoiceBox.Assistant.Runtime.Control.Engine;
using VoiceBox.Assistant.Runtime.Control.Models;
using VoiceBox.Assistant.Runtime.Gates;
using VoiceBox.Assistant.Runtime.Lifecycle.Controllers;
using VoiceBox.Assistant.Runtime.Lifecycle.Models;
using VoiceBox.Assistant.Runtime.Publications.Dispatching;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.VadService;
using VoiceBox.Core.Services.VadService.Models;

namespace VoiceBox.Assistant.Runtime.Lifecycle;

/// <summary>
/// Unified single-owner runtime lifecycle controller. Owns lifecycle state transitions,
/// run cancellation scope, fault convergence, event subscriptions, fixed module topology
/// startup/rollback/shutdown, and assistant-owned resource disposal.
/// </summary>
internal sealed class AssistantLifecycle : IRuntimeLivenessView, IDisposable, IAsyncDisposable
{
    private readonly object _lock = new();
    private readonly AssistantTaskSupervisor _tasks;
    private readonly ILogger _logger;
    private readonly List<Participant> _startedParticipants = [];

    private RuntimeBindings? _runtime;
    private object _disposalOwner;
    private CancellationTokenSource? _runCts;
    private CancellationToken _runToken;
    private Task _startupTask = Task.CompletedTask;
    private Task? _stopTask;
    private Task? _disposeTask;
    private int _lifecycleState = (int)AssistantRuntimeLifecycleState.Created;
    private int _publishedState = (int)AssistantState.Idle;
    private int _stopping;
    private int _disposed;
    private int _stopScheduled;
    private int _ownedDisposed;
    private bool _subscriptionsAttached;

    public AssistantLifecycle(AssistantTaskSupervisor? tasks = null, ILogger? logger = null)
    {
        _logger = logger ?? NullLogger.Instance;
        _tasks = tasks ?? new AssistantTaskSupervisor(_logger);
        _disposalOwner = this;
    }

    public AssistantRuntimeLifecycleState State => (AssistantRuntimeLifecycleState)Volatile.Read(ref _lifecycleState);

    public CancellationToken Token => IsStopping ? new CancellationToken(canceled: true) : _runToken;

    public bool IsDisposed => Volatile.Read(ref _disposed) != 0;

    /// <summary>Irreversible once stop, fault, or disposal starts; detaching the run CTS never resets this to false.</summary>
    public bool IsStopping => Volatile.Read(ref _stopping) != 0 || IsDisposed || Volatile.Read(ref _runCts)?.IsCancellationRequested == true;

    public bool IsCancelled => Volatile.Read(ref _stopping) != 0 || Volatile.Read(ref _runCts)?.IsCancellationRequested == true;

    public bool CanOpenInput => !IsStopping && State == AssistantRuntimeLifecycleState.Running;

    private AssistantState PublishedState => (AssistantState)Volatile.Read(ref _publishedState);

    public void BindRuntime(RuntimeBindings runtime, object disposalOwner)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        ArgumentNullException.ThrowIfNull(disposalOwner);
        lock (_lock)
        {
            if (_runtime is not null)
                throw new InvalidOperationException("AssistantLifecycle runtime bindings were already attached.");
            _runtime = runtime;
            _disposalOwner = disposalOwner;
        }
    }

    /// <summary>Lightweight run-scope start for isolated unit tests that do not assemble a full runtime.</summary>
    internal CancellationTokenSource BeginStandaloneRunForTest()
    {
        var cts = new CancellationTokenSource();
        lock (_lock)
        {
            Volatile.Write(ref _runCts, cts);
            _runToken = cts.Token;
            Volatile.Write(ref _stopping, 0);
            Volatile.Write(ref _lifecycleState, (int)AssistantRuntimeLifecycleState.Running);
        }
        return cts;
    }

    public void ThrowIfDisposed() => ObjectDisposedException.ThrowIf(IsDisposed, _disposalOwner);

    internal void RecordCommittedState(AssistantState state) => Interlocked.Exchange(ref _publishedState, (int)state);

    public async Task StartAsync(CancellationToken ct = default)
    {
        ThrowIfDisposed();
        RuntimeBindings runtime = RequireRuntime();
        var startupCompletion = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        CancellationTokenSource runCts;

        lock (_lock)
        {
            ThrowIfDisposed();
            if (State != AssistantRuntimeLifecycleState.Created)
                throw new InvalidOperationException("VoiceAssistant 已启动, 不可重复 Start。");

            runCts = new CancellationTokenSource();
            Volatile.Write(ref _runCts, runCts);
            _runToken = runCts.Token;
            Volatile.Write(ref _stopping, 0);
            Volatile.Write(ref _lifecycleState, (int)AssistantRuntimeLifecycleState.Starting);
            _startupTask = startupCompletion.Task;
            _stopTask = null;
        }

        try
        {
            ct.ThrowIfCancellationRequested();
            runtime.Events.Start();
            runtime.Mailbox.EnsureStarted();
            AttachSubscriptions(runtime);

            using var startupCts = CancellationTokenSource.CreateLinkedTokenSource(ct, runCts.Token);
            await StartModulesAsync(runtime, startupCts.Token).ConfigureAwait(false);
            _ = _tasks.Track(runtime.Playback.Start(runCts.Token), "playback.logical-queue", ownerTurnId: null);

            startupCts.Token.ThrowIfCancellationRequested();
            if (runtime.Wakeup is not null)
            {
                _ = await runtime.Mailbox.EnqueueAsync(
                    ControlMessage.WakeModeChanged(AssistantWakeMode.Disabled, AssistantWakeMode.WaitingForWakeWord),
                    startupCts.Token).ConfigureAwait(false);
            }

            await runtime.Events.DrainAsync(startupCts.Token).ConfigureAwait(false);
            startupCts.Token.ThrowIfCancellationRequested();

            lock (_lock)
            {
                if (State != AssistantRuntimeLifecycleState.Starting)
                    throw new OperationCanceledException(startupCts.Token);
                Volatile.Write(ref _lifecycleState, (int)AssistantRuntimeLifecycleState.Running);
            }

            if (runtime.BackgroundBridge is not null)
                _ = _tasks.Track(runtime.BackgroundBridge.RunAsync(runCts.Token), "conversation.background-output", ownerTurnId: null);
            runtime.Gate.Open();
            _logger.LogInformation(new EventId(1000, "Started"), "VoiceAssistant started.");
            startupCompletion.TrySetResult();
        }
        catch
        {
            runtime.Gate.Close();
            DetachSubscriptions(runtime);
            Volatile.Write(ref _stopping, 1);
            _runToken = new CancellationToken(canceled: true);
            CancelRun();
            runtime.Mailbox.FailPendingSignals();
            try { await runtime.Mailbox.DrainAndCloseIngressAsync().ConfigureAwait(false); } catch { }
            runtime.Mailbox.RequestStop();
            try { await runtime.Mailbox.WaitForCompletionAsync().ConfigureAwait(false); } catch { }
            try { await runtime.Playback.StopAsync().ConfigureAwait(false); } catch { }
            await RollbackStartedModulesAsync(runtime).ConfigureAwait(false);
            string? abandonedSession = runtime.Engine.TakeAbandonedAsrSession();
            if (abandonedSession is not null)
                try { await runtime.Engine.CleanupAbandonedAsrSessionAsync(abandonedSession).ConfigureAwait(false); } catch { }
            await _tasks.WaitForCompletionAsync().ConfigureAwait(false);
            runtime.AudioBuffer.Reset();

            bool stateChanged;
            AssistantState oldState;
            lock (_lock)
            {
                if (ReferenceEquals(Volatile.Read(ref _runCts), runCts))
                    Volatile.Write(ref _runCts, null);
                Volatile.Write(ref _stopping, 1);
                if (State is AssistantRuntimeLifecycleState.Starting or AssistantRuntimeLifecycleState.Running)
                    Volatile.Write(ref _lifecycleState, (int)AssistantRuntimeLifecycleState.Stopped);
                stateChanged = TryTransitionPublishedState(AssistantState.Stopped, out oldState);
            }

            try { runCts.Dispose(); } catch { }
            if (stateChanged)
            {
                try { runtime.Events.PublishStateChanged(oldState, AssistantState.Stopped); }
                catch (ObjectDisposedException) { }
                catch (InvalidOperationException) { }
            }
            try { await runtime.Events.DrainAsync().ConfigureAwait(false); } catch { }
            startupCompletion.TrySetResult();
            throw;
        }
    }

    public Task StopAsync()
    {
        if (_runtime is null)
        {
            Volatile.Write(ref _stopping, 1);
            CancelRun();
            return Task.CompletedTask;
        }

        Task startupTask;
        CancellationTokenSource? runCts;
        TaskCompletionSource? stopCompletion;
        Task stopTask;
        lock (_lock)
        {
            if (_stopTask is not null)
                return _stopTask;
            if (IsDisposed)
                return Task.CompletedTask;

            stopTask = PrepareStopLocked(out startupTask, out runCts, out stopCompletion);
        }

        return StartPreparedStop(stopTask, startupTask, runCts, stopCompletion);
    }

    public void ConvergeFault(AssistantFailure failure, Exception? cause = null)
    {
        RuntimeBindings? runtime = _runtime;
        lock (_lock)
        {
            Volatile.Write(ref _stopping, 1);
            if (State is not (AssistantRuntimeLifecycleState.Disposed or AssistantRuntimeLifecycleState.Faulted))
                Volatile.Write(ref _lifecycleState, (int)AssistantRuntimeLifecycleState.Faulted);
        }

        runtime?.Mailbox.FailPendingSignals();
        Exception exception = cause
            ?? failure.Cause
            ?? (failure.Code == "VBX-CTRL-006" ? runtime?.BargeInDataPlane.FatalFault : null)
            ?? new InvalidOperationException($"{failure.Code}:{failure.Component}:{failure.MessageKey}");
        runtime?.Gate.Close();
        CancelRun();
        _logger.LogCritical(
            new EventId(1002, "TerminalFault"),
            exception,
            "Assistant control ingress terminated ({Code}, {Component}, {MessageKey}); stopping.",
            failure.Code,
            failure.Component,
            failure.MessageKey);

        if (Interlocked.Exchange(ref _stopScheduled, 1) != 0)
            return;

        _ = _tasks.Track(Task.Run(StopAfterFaultAsync), "runtime.fatal-stop", ownerTurnId: null, awaitOnStop: false);
    }

    public void Dispose()
    {
        RuntimeBindings? runtime = _runtime;
        bool onDispatchThread = runtime?.Events.IsOnDispatchThread == true;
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

    private Task BeginDispose(bool deferAsync)
    {
        bool neverStarted;
        Task startupTask;
        CancellationTokenSource? runCts;
        TaskCompletionSource? stopCompletion;
        Task stopTask;
        TaskCompletionSource disposeCompletion;

        lock (_lock)
        {
            if (Interlocked.Exchange(ref _disposed, 1) != 0)
                return _disposeTask ?? Task.CompletedTask;

            Volatile.Write(ref _stopping, 1);
            disposeCompletion = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            _disposeTask = disposeCompletion.Task;
            neverStarted = State == AssistantRuntimeLifecycleState.Created;
            if (neverStarted)
            {
                Volatile.Write(ref _lifecycleState, (int)AssistantRuntimeLifecycleState.Disposed);
                startupTask = Task.CompletedTask;
                runCts = null;
                stopCompletion = null;
                stopTask = Task.CompletedTask;
            }
            else
            {
                stopTask = PrepareStopLocked(out startupTask, out runCts, out stopCompletion);
            }
        }

        RuntimeBindings? runtime = _runtime;
        if (runtime is null)
        {
            try
            {
                CancelRun();
                try { Interlocked.Exchange(ref _runCts, null)?.Dispose(); } catch { }
            }
            finally
            {
                disposeCompletion.TrySetResult();
            }
            return disposeCompletion.Task;
        }

        if (neverStarted)
        {
            try
            {
                // Bug #9b guarantee: disposing an unstarted instance never starts the control or event workers.
                runtime.Mailbox.FailAllPending();
                try { runtime.Mailbox.Dispose(); } catch { }
                try { runtime.Events.DisposeAsync().AsTask().GetAwaiter().GetResult(); } catch { }
                DisposeRuntimeResources(runtime);
            }
            finally
            {
                disposeCompletion.TrySetResult();
            }
            return disposeCompletion.Task;
        }

        // Prevent new work immediately before either synchronous or deferred finalization.
        runtime.Gate.Close();
        stopTask = StartPreparedStop(stopTask, startupTask, runCts, stopCompletion);

        if (deferAsync)
        {
            _ = _tasks.Track(
                Task.Run(() => FinalizeDisposeAsync(runtime, stopTask, disposeCompletion)),
                "runtime.deferred-dispose",
                ownerTurnId: null,
                awaitOnStop: false);
            return disposeCompletion.Task;
        }

        try
        {
            try { stopTask.GetAwaiter().GetResult(); } catch { }
            runtime.Mailbox.FailPendingSignals();
            try { runtime.Mailbox.DrainAndCloseIngressAsync().GetAwaiter().GetResult(); } catch { }
            runtime.Mailbox.FailAllPending();
            runtime.Mailbox.RequestStop();
            try { runtime.Mailbox.WaitForCompletion(); } catch { }
            runtime.Engine.ResetSessionTracking();
            try { runtime.Mailbox.Dispose(); } catch { }
            try { runtime.Events.DrainAsync().GetAwaiter().GetResult(); } catch { }
            try { runtime.Events.DisposeAsync().AsTask().GetAwaiter().GetResult(); } catch { }
            DisposeRuntimeResources(runtime);
            lock (_lock)
                Volatile.Write(ref _lifecycleState, (int)AssistantRuntimeLifecycleState.Disposed);
        }
        finally
        {
            disposeCompletion.TrySetResult();
        }
        return disposeCompletion.Task;
    }

    private async Task FinalizeDisposeAsync(RuntimeBindings runtime, Task stopTask, TaskCompletionSource disposeCompletion)
    {
        try
        {
            try { await stopTask.ConfigureAwait(false); } catch { }
            runtime.Mailbox.FailPendingSignals();
            try { await runtime.Mailbox.DrainAndCloseIngressAsync().ConfigureAwait(false); } catch { }
            runtime.Mailbox.FailAllPending();
            runtime.Mailbox.RequestStop();
            try { await runtime.Mailbox.WaitForCompletionAsync().ConfigureAwait(false); } catch { }
            runtime.Engine.ResetSessionTracking();
            try { runtime.Mailbox.Dispose(); } catch { }
            try { await runtime.Events.DrainAsync().ConfigureAwait(false); } catch { }
            try { await runtime.Events.DisposeAsync().ConfigureAwait(false); } catch { }
            DisposeRuntimeResources(runtime);
            lock (_lock)
                Volatile.Write(ref _lifecycleState, (int)AssistantRuntimeLifecycleState.Disposed);
        }
        finally
        {
            disposeCompletion.TrySetResult();
        }
    }

    private void DisposeRuntimeResources(RuntimeBindings runtime)
    {
        try { runtime.Responses.Dispose(); } catch { }
        try { runtime.Playback.Dispose(); } catch { }
        try { runtime.SpeechIngress.ClearDirectSession(); } catch { }
        try { Interlocked.Exchange(ref _runCts, null)?.Dispose(); } catch { }
        try { runtime.TurnSlots.Dispose(); } catch { }
        DisposeAssistantOwnedModules(runtime);
    }

    private Task PrepareStopLocked(out Task startupTask, out CancellationTokenSource? runCts, out TaskCompletionSource? stopCompletion)
    {
        startupTask = _startupTask;
        runCts = null;
        stopCompletion = null;
        if (_stopTask is not null)
            return _stopTask;

        AssistantRuntimeLifecycleState current = State;
        if (PublishedState == AssistantState.Stopped ||
            current is not (AssistantRuntimeLifecycleState.Starting
                or AssistantRuntimeLifecycleState.Running
                or AssistantRuntimeLifecycleState.Stopping
                or AssistantRuntimeLifecycleState.Faulted))
        {
            return Task.CompletedTask;
        }

        Volatile.Write(ref _stopping, 1);
        _runToken = new CancellationToken(canceled: true);
        Volatile.Write(ref _lifecycleState, (int)AssistantRuntimeLifecycleState.Stopping);
        runCts = Volatile.Read(ref _runCts);
        stopCompletion = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        _stopTask = stopCompletion.Task;
        return _stopTask;
    }

    private Task StartPreparedStop(Task stopTask, Task startupTask, CancellationTokenSource? runCts, TaskCompletionSource? stopCompletion)
    {
        if (stopCompletion is null)
            return stopTask;

        try { runCts?.Cancel(); } catch { }
        _runtime?.Mailbox.FailPendingSignals();
        bool onDispatchThread = _runtime?.Events.IsOnDispatchThread == true;
        Task runner = onDispatchThread
            ? Task.Run(() => CompleteStopAfterStartupAsync(startupTask, runCts, stopCompletion))
            : CompleteStopAfterStartupAsync(startupTask, runCts, stopCompletion);
        _ = _tasks.Track(runner, "runtime.stop-after-startup", ownerTurnId: null, awaitOnStop: false);
        return stopTask;
    }

    private async Task CompleteStopAfterStartupAsync(Task startupTask, CancellationTokenSource? runCts, TaskCompletionSource stopCompletion)
    {
        try
        {
            await startupTask.ConfigureAwait(false);
            bool shouldStop;
            lock (_lock)
                shouldStop = ReferenceEquals(Volatile.Read(ref _runCts), runCts) && runCts is not null;

            if (shouldStop)
            {
                await StopRuntimeAsync(RequireRuntime()).ConfigureAwait(false);
            }
            else
            {
                lock (_lock)
                {
                    if (State is AssistantRuntimeLifecycleState.Starting or AssistantRuntimeLifecycleState.Running or AssistantRuntimeLifecycleState.Stopping)
                        Volatile.Write(ref _lifecycleState, (int)AssistantRuntimeLifecycleState.Stopped);
                }
            }

            stopCompletion.TrySetResult();
        }
        catch (Exception ex)
        {
            lock (_lock)
            {
                if (ReferenceEquals(_stopTask, stopCompletion.Task) && PublishedState != AssistantState.Stopped)
                    _stopTask = null;
            }
            stopCompletion.TrySetException(ex);
        }
    }

    private async Task StopRuntimeAsync(RuntimeBindings runtime)
    {
        await runtime.Mailbox.DrainAndCloseIngressAsync().ConfigureAwait(false);

        _logger.LogDebug("VoiceAssistant stopping...");
        runtime.Gate.Close();
        runtime.SpeechIngress.ClearDirectSession();
        runtime.SpeakerGate.Reset();
        runtime.BargeInDataPlane.ResetDecisionState();
        runtime.NearEnd?.Reset();
        CancelRun();
        runtime.Engine.ResetSessionTracking();
        runtime.Responses.CancelActiveResponse();

        Exception? playbackFailure = null;
        try { await runtime.Playback.StopAsync().ConfigureAwait(false); }
        catch (Exception exception) { playbackFailure = exception; }

        DetachSubscriptions(runtime);
        await StopModulesAsync(runtime).ConfigureAwait(false);

        string? abandonedSession = runtime.Engine.TakeAbandonedAsrSession();
        if (abandonedSession is not null)
            try { await runtime.Engine.CleanupAbandonedAsrSessionAsync(abandonedSession).ConfigureAwait(false); } catch { }

        await _tasks.WaitForCompletionAsync().ConfigureAwait(false);
        runtime.AudioBuffer.Reset();

        // _stopping stays latched at 1 after detaching _runCts so concurrent IsStopping readers never regress to false.
        _runToken = new CancellationToken(canceled: true);
        try { Interlocked.Exchange(ref _runCts, null)?.Dispose(); } catch { }

        lock (_lock)
        {
            if (State is AssistantRuntimeLifecycleState.Starting or AssistantRuntimeLifecycleState.Running or AssistantRuntimeLifecycleState.Stopping)
                Volatile.Write(ref _lifecycleState, (int)AssistantRuntimeLifecycleState.Stopped);
        }

        if (TryTransitionPublishedState(AssistantState.Stopped, out AssistantState oldState))
            runtime.Events.PublishStateChanged(oldState, AssistantState.Stopped);

        try { await runtime.Events.DrainAsync().ConfigureAwait(false); } catch { }
        _logger.LogInformation(new EventId(1001, "Stopped"), "VoiceAssistant stopped.");
        if (playbackFailure is not null)
            ExceptionDispatchInfo.Capture(playbackFailure).Throw();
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

    private void AttachSubscriptions(RuntimeBindings runtime)
    {
        lock (_lock)
        {
            if (_subscriptionsAttached)
                return;
            _subscriptionsAttached = true;
        }

        try
        {
            runtime.AudioFrontend.OnProcessedCaptureFrame += runtime.OnProcessedCapture;
            if (runtime.SubscribeDuplexFrames)
                runtime.AudioFrontend.OnDuplexAudioFrame += runtime.OnDuplexFrame;
            runtime.TurnBoundary.OnSpeechStarted += runtime.OnSpeechStarted;
            runtime.TurnBoundary.OnSpeaking += runtime.OnSpeaking;
            runtime.TurnBoundary.OnSpeechEnded += runtime.OnSpeechEnded;
        }
        catch
        {
            DetachSubscriptions(runtime);
            throw;
        }
    }

    private void DetachSubscriptions(RuntimeBindings runtime)
    {
        lock (_lock)
        {
            if (!_subscriptionsAttached)
                return;
            _subscriptionsAttached = false;
        }

        runtime.AudioFrontend.OnProcessedCaptureFrame -= runtime.OnProcessedCapture;
        if (runtime.SubscribeDuplexFrames)
            runtime.AudioFrontend.OnDuplexAudioFrame -= runtime.OnDuplexFrame;
        runtime.TurnBoundary.OnSpeechStarted -= runtime.OnSpeechStarted;
        runtime.TurnBoundary.OnSpeaking -= runtime.OnSpeaking;
        runtime.TurnBoundary.OnSpeechEnded -= runtime.OnSpeechEnded;
    }

    private async Task StartModulesAsync(RuntimeBindings runtime, CancellationToken ct)
    {
        _startedParticipants.Clear();
        foreach (Participant participant in GetStartOrder(runtime))
        {
            ct.ThrowIfCancellationRequested();
            await StartParticipantAsync(runtime, participant, ct).ConfigureAwait(false);
            _startedParticipants.Add(participant);
        }
    }

    private async Task RollbackStartedModulesAsync(RuntimeBindings runtime)
    {
        for (int i = _startedParticipants.Count - 1; i >= 0; i--)
            await StopParticipantAsync(runtime, _startedParticipants[i]).ConfigureAwait(false);
        _startedParticipants.Clear();
    }

    private async Task StopModulesAsync(RuntimeBindings runtime)
    {
        Participant[] order = GetStartOrder(runtime).ToArray();
        for (int i = order.Length - 1; i >= 0; i--)
            await StopParticipantAsync(runtime, order[i]).ConfigureAwait(false);
        _startedParticipants.Clear();
    }

    private void DisposeAssistantOwnedModules(RuntimeBindings runtime)
    {
        if (Interlocked.Exchange(ref _ownedDisposed, 1) != 0)
            return;

        Participant[] order = GetStartOrder(runtime).ToArray();
        for (int i = order.Length - 1; i >= 0; i--)
        {
            switch (order[i])
            {
                case Participant.AudioFrontend when runtime.OwnsAudioFrontend:
                    TryDispose(runtime.AudioFrontend as IDisposable);
                    break;
                case Participant.WakeupGate:
                    TryDispose(runtime.Wakeup);
                    break;
                case Participant.SpeakerEvidence:
                    TryDispose(runtime.Speaker);
                    break;
                case Participant.BargeIn:
                    TryDispose(runtime.BargeInDetector);
                    break;
            }
        }
    }

    private static IEnumerable<Participant> GetStartOrder(RuntimeBindings runtime)
    {
        if (runtime.ConversationSession is IConversationLifecycle)
            yield return Participant.ResponseGeneration;
        if (runtime.Speaker is not null)
            yield return Participant.SpeakerEvidence;
        if (runtime.Wakeup is not null)
            yield return Participant.WakeupGate;
        if (runtime.BargeInDetector is not null)
            yield return Participant.BargeIn;
        yield return Participant.AudioFrontend;
    }

    private static async Task StartParticipantAsync(RuntimeBindings runtime, Participant participant, CancellationToken ct)
    {
        switch (participant)
        {
            case Participant.AudioFrontend:
                await runtime.AudioFrontend.StartAsync(ct).ConfigureAwait(false);
                break;
            case Participant.WakeupGate:
                runtime.Wakeup!.Start();
                break;
            case Participant.SpeakerEvidence:
                runtime.Speaker!.Start();
                break;
            case Participant.BargeIn:
                runtime.BargeInDetector!.ResetStream();
                break;
            case Participant.ResponseGeneration:
                await ((IConversationLifecycle)runtime.ConversationSession!).StartAsync(ct).ConfigureAwait(false);
                break;
        }
    }

    private async Task StopParticipantAsync(RuntimeBindings runtime, Participant participant)
    {
        try
        {
            switch (participant)
            {
                case Participant.AudioFrontend:
                    await runtime.AudioFrontend.StopAsync().ConfigureAwait(false);
                    break;
                case Participant.WakeupGate:
                    runtime.Wakeup!.Stop();
                    break;
                case Participant.SpeakerEvidence:
                    await runtime.Speaker!.StopAsync().ConfigureAwait(false);
                    break;
                case Participant.BargeIn:
                    runtime.BargeInDetector!.ResetStream();
                    break;
                case Participant.ResponseGeneration:
                    if (runtime.ConversationSession is IConversationLifecycle lifecycle)
                        await lifecycle.StopAsync().ConfigureAwait(false);
                    break;
            }
        }
        catch (ObjectDisposedException) when (participant == Participant.BargeIn)
        {
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "Stop lifecycle participant {Participant} failed.", participant);
        }
    }

    private void CancelRun()
    {
        try { Volatile.Read(ref _runCts)?.Cancel(); }
        catch (ObjectDisposedException) { }
    }

    private bool TryTransitionPublishedState(AssistantState to, out AssistantState old)
    {
        old = (AssistantState)Interlocked.Exchange(ref _publishedState, (int)to);
        return old != to;
    }

    private RuntimeBindings RequireRuntime() => _runtime ?? throw new InvalidOperationException("AssistantLifecycle runtime bindings were never attached.");

    private static void TryDispose(IDisposable? disposable)
    {
        try { disposable?.Dispose(); } catch { }
    }

    private enum Participant
    {
        ResponseGeneration,
        SpeakerEvidence,
        WakeupGate,
        BargeIn,
        AudioFrontend,
    }

    internal sealed class RuntimeBindings
    {
        public required ControlMailbox Mailbox { get; init; }
        public required AudioBuffer AudioBuffer { get; init; }
        public required TurnEngine Engine { get; init; }
        public required TurnSlots TurnSlots { get; init; }
        public required AssistantEventPublisher Events { get; init; }
        public required IAssistantAudioFrontend AudioFrontend { get; init; }
        public required bool OwnsAudioFrontend { get; init; }
        public required bool SubscribeDuplexFrames { get; init; }
        public required IVoiceActivityDetectService TurnBoundary { get; init; }
        public required ProcessedCaptureFrameHandler OnProcessedCapture { get; init; }
        public required DuplexAudioFrameHandler OnDuplexFrame { get; init; }
        public required EventHandler<VadSpeechEventArgs> OnSpeechStarted { get; init; }
        public required EventHandler<VadSpeechEventArgs> OnSpeaking { get; init; }
        public required EventHandler<VadSpeechEventArgs> OnSpeechEnded { get; init; }
        public required SpeechBoundaryIngress SpeechIngress { get; init; }
        public required RecognitionPipeline Recognition { get; init; }
        public required VadSpeakerGate SpeakerGate { get; init; }
        public required BargeInDataPlaneController BargeInDataPlane { get; init; }
        public NearEndCoordinator? NearEnd { get; init; }
        public required ResponseCoordinator Responses { get; init; }
        public required SpeechPlaybackCoordinator Playback { get; init; }
        public required InputGate Gate { get; init; }
        public WakeupSessionGate? Wakeup { get; init; }
        public ISpeakerVerifier? Speaker { get; init; }
        public IPlaybackBargeInDetector? BargeInDetector { get; init; }
        public IConversationSession? ConversationSession { get; init; }
        public ConversationBackgroundBridge? BackgroundBridge { get; init; }
    }
}
