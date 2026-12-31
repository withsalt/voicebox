using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.CoreDomain.Context;
using VoiceBox.Assistant.CoreDomain.Contracts;
using VoiceBox.Assistant.CoreDomain.State;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Assistant.Runtime.Context;
using VoiceBox.Assistant.Runtime.Events;
using VoiceBox.Assistant.Runtime.Lifecycle;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class RuntimeLifecycleTests
{
    [Fact]
    public async Task AssistantTaskSupervisor_CloseAndWaitForCompletion_RejectsLateTasksAndObservesFaults()
    {
        // Arrange (BUG-20)
        var supervisor = new AssistantTaskSupervisor(NullLogger.Instance);
        var inFlight = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        Assert.True(supervisor.TryTrack(inFlight.Task, "in-flight-work", ownerTurnId: 1));
        Assert.Equal(1, supervisor.PendingCount);

        // Act: Close barrier while task is in flight; late registration must be rejected immediately.
        Task closeTask = supervisor.CloseAndWaitForCompletionAsync();
        Assert.True(supervisor.IsClosed);
        Assert.False(closeTask.IsCompleted);

        var lateFaulted = Task.FromException(new InvalidOperationException("late-fault"));
        Assert.False(supervisor.TryTrack(lateFaulted, "late-work", ownerTurnId: 2));

        inFlight.TrySetResult();
        await closeTask.WaitAsync(TimeSpan.FromSeconds(5));

        // Assert
        Assert.Equal(0, supervisor.PendingCount);
        Assert.True(lateFaulted.IsFaulted);
    }

    [Fact]
    public async Task StartAsync_PreCanceledToken_ConvergesToStoppedAndDeliversStateChanged()
    {
        // Arrange (BUG-17)
        using Fixture f = CreateFixture();
        var states = new List<(AssistantState From, AssistantState To)>();
        f.Events.StateChanged += (_, e) => states.Add((e.From, e.To));
        using var cts = new CancellationTokenSource();
        cts.Cancel();

        // Act
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => f.Lifecycle.StartAsync(cts.Token));

        // Assert
        Assert.Equal(LifecyclePhase.Stopped, f.Lifecycle.Phase);
        Assert.Equal(AssistantState.Stopped, f.State.Current.PublicState);
        Assert.False(f.InputGate.IsOpen);
        Assert.Single(states);
        Assert.Equal((AssistantState.Idle, AssistantState.Stopped), states[0]);
    }

    [Fact]
    public async Task StartAsync_InputGateRemainsClosedDuringDrain_OpensOnlyAfterRunning()
    {
        // Arrange (BUG-01)
        var wakeEntered = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        var releaseWake = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        var trace = new List<string>();
        bool gateOpenDuringDrain = true;

        using Fixture f = CreateFixture(extraParticipant: events => new DelegateParticipant(
            "WakeStartup",
            trace,
            onStart: _ =>
            {
                events.PublishWakeModeChanged(AssistantWakeMode.Disabled, AssistantWakeMode.WaitingForWakeWord);
                return Task.CompletedTask;
            }));

        f.Events.WakeModeChanged += (_, _) =>
        {
            gateOpenDuringDrain = f.InputGate.IsOpen;
            wakeEntered.TrySetResult(true);
            releaseWake.Task.GetAwaiter().GetResult();
        };

        // Act
        Task startTask = f.Lifecycle.StartAsync();
        await wakeEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.False(f.InputGate.IsOpen);
        Assert.Equal(LifecyclePhase.Starting, f.Lifecycle.Phase);

        releaseWake.TrySetResult(true);
        await startTask.WaitAsync(TimeSpan.FromSeconds(5));

        // Assert
        Assert.False(gateOpenDuringDrain);
        Assert.True(f.InputGate.IsOpen);
        Assert.Equal(LifecyclePhase.Running, f.Lifecycle.Phase);
        await f.Lifecycle.StopAsync();
    }

    [Fact]
    public async Task StartAsync_ParticipantFailure_RollsBackStartedParticipantsInReverseOrder()
    {
        // Arrange
        var trace = new List<string>();
        var p1 = new DelegateParticipant("P1", trace);
        var p2 = new DelegateParticipant("P2", trace);
        var p3 = new DelegateParticipant("P3", trace, onStart: _ => throw new InvalidOperationException("p3-boom"));
        using Fixture f = CreateFixture([p1, p2, p3]);

        // Act
        InvalidOperationException ex = await Assert.ThrowsAsync<InvalidOperationException>(() => f.Lifecycle.StartAsync());

        // Assert: Failing participant P3 is also rolled back in reverse order so partially-started resources cannot leak.
        Assert.Equal("p3-boom", ex.Message);
        Assert.Equal(LifecyclePhase.Stopped, f.Lifecycle.Phase);
        Assert.Equal(["start:P1", "start:P2", "start:P3", "stop:P3", "stop:P2", "stop:P1"], trace);
        Assert.True(f.Tasks.IsClosed);
    }

    [Fact]
    public async Task StartAsync_FailureDuringConcurrentDispose_PreservesOriginalStartupException()
    {
        // Arrange
        var startEntered = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        var startGate = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var trace = new List<string>();
        var p1 = new DelegateParticipant("Audio", trace, onStart: async _ =>
        {
            startEntered.TrySetResult(true);
            await startGate.Task.ConfigureAwait(false);
        });
        Fixture f = CreateFixture([p1]);

        // Act
        Task startTask = f.Lifecycle.StartAsync();
        await startEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));

        Task disposeTask = Task.Run(() => f.Lifecycle.Dispose());
        startGate.TrySetException(new InvalidOperationException("Simulated hardware failure."));

        Exception ex = await Assert.ThrowsAnyAsync<Exception>(() => startTask.WaitAsync(TimeSpan.FromSeconds(5)));
        await disposeTask.WaitAsync(TimeSpan.FromSeconds(5));

        // Assert
        Assert.IsType<InvalidOperationException>(ex);
        Assert.Equal("Simulated hardware failure.", ex.Message);
        Assert.True(f.Lifecycle.IsDisposed);
    }

    [Fact]
    public async Task StopAsync_ConvergesStateStoreClearsTurnWakeModeFocusAndStopsInReverseOrder()
    {
        // Arrange (BUG-02 / BUG-13 / BUG-16)
        var trace = new List<string>();
        var p1 = new DelegateParticipant("First", trace);
        var p2 = new DelegateParticipant("Second", trace);
        using Fixture f = CreateFixture([p1, p2]);

        await f.Lifecycle.StartAsync();
        AssistantSnapshot running = f.State.Current;
        Assert.True(f.State.TryCommitTurnState(running.TurnVersion, TurnState.Initial with
        {
            ConversationState = AssistantState.Listening,
            WakeMode = AssistantWakeMode.ContinuousConversation,
            TurnId = 3,
            ActiveUserId = "alice",
            SessionFocusUserId = "alice",
        }, out _, out _));

        // Act
        await f.Lifecycle.StopAsync();

        // Assert
        AssistantSnapshot stopped = f.State.Current;
        Assert.Equal(LifecyclePhase.Stopped, stopped.Phase);
        Assert.Equal(AssistantState.Stopped, stopped.PublicState);
        Assert.Equal(AssistantWakeMode.Disabled, stopped.PublicWakeMode);
        Assert.Equal(0, stopped.ActiveTurn.TurnId);
        Assert.Null(stopped.EffectiveUserId);
        Assert.False(f.InputGate.IsOpen);
        Assert.True(f.Lifecycle.IsStopping);
        Assert.False(f.Lifecycle.CanOpenInput);
        Assert.True(f.Tasks.IsClosed);
        Assert.Equal(["start:First", "start:Second", "stop:Second", "stop:First"], trace);
    }

    [Fact]
    public async Task StopAsync_WithCanceledToken_CancelsCallerWaitWhileTeardownCompletes()
    {
        // Arrange (API #5: StopAsync(CancellationToken))
        var stopEntered = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        var releaseStop = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var trace = new List<string>();
        var p1 = new DelegateParticipant("SlowStop", trace, onStop: async () =>
        {
            stopEntered.TrySetResult(true);
            await releaseStop.Task.ConfigureAwait(false);
        });
        using Fixture f = CreateFixture([p1]);
        await f.Lifecycle.StartAsync();

        using var cts = new CancellationTokenSource();
        Task stopCall = f.Lifecycle.StopAsync(cts.Token);
        await stopEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));

        // Act: Cancel caller's wait token; teardown must continue cleanly once unblocked.
        cts.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => stopCall);

        releaseStop.TrySetResult();
        await f.Lifecycle.StopAsync();
        Assert.Equal(LifecyclePhase.Stopped, f.Lifecycle.Phase);
    }

    [Fact]
    public async Task ConvergeFault_AfterStopAsync_NeverRegressesStoppedPhase()
    {
        // Arrange (BUG-02)
        using Fixture f = CreateFixture();
        await f.Lifecycle.StartAsync();
        await f.Lifecycle.StopAsync();
        Assert.Equal(LifecyclePhase.Stopped, f.Lifecycle.Phase);

        // Act
        f.Lifecycle.ConvergeFault(new AssistantFailure("VBX-CTRL-006", "data-plane", "Test", "late-fault"));

        // Assert
        Assert.Equal(LifecyclePhase.Stopped, f.Lifecycle.Phase);
        Assert.Equal(AssistantState.Stopped, f.State.Current.PublicState);
        Assert.True(f.Faults.HasFault);
    }

    [Fact]
    public void UnstartedDispose_NeverStartsParticipantsOrEventWorker()
    {
        // Arrange
        var trace = new List<string>();
        var p1 = new DelegateParticipant("P1", trace);
        Fixture f = CreateFixture([p1]);

        // Act
        f.Lifecycle.Dispose();

        // Assert
        Assert.False(f.Events.IsStarted);
        Assert.True(f.Lifecycle.IsDisposed);
        Assert.Equal(LifecyclePhase.Disposed, f.Lifecycle.Phase);
        Assert.Equal(["dispose:P1"], trace);
    }

    [Fact]
    public async Task ReentrantDispose_FromEventDispatchThread_DoesNotDeadlock()
    {
        // Arrange
        Fixture f = CreateFixture();
        var disposedCalled = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        f.Events.StateChanged += (_, e) =>
        {
            if (e.To == AssistantState.Listening)
            {
                f.Lifecycle.Dispose();
                disposedCalled.TrySetResult(true);
            }
        };

        await f.Lifecycle.StartAsync();

        // Act: Trigger StateChanged on dispatch thread which calls Dispose() reentrantly.
        f.Events.PublishStateChanged(AssistantState.Idle, AssistantState.Listening);
        await disposedCalled.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await f.Lifecycle.DisposeAsync().AsTask().WaitAsync(TimeSpan.FromSeconds(5));

        // Assert
        Assert.True(f.Lifecycle.IsDisposed);
        Assert.Equal(LifecyclePhase.Disposed, f.Lifecycle.Phase);
    }

    private static Fixture CreateFixture(
        IReadOnlyList<ILifecycleParticipant>? participants = null,
        Func<AssistantEventDispatcher, ILifecycleParticipant>? extraParticipant = null)
    {
        var clock = new ManualTimeProvider();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        var stopSignal = new AssistantStopSignal();
        var assistant = new AssistantContext(new PcmFormat(16000, 1), clock, NullLoggerFactory.Instance, tasks, stopSignal);
        var state = new StateStore();
        var buffer = new AudioBuffer(16000);
        var gate = new InputGate();
        var faults = new RuntimeFaultSignal(state, gate, stopSignal, NullLogger.Instance);
        var control = new ControlChannel();
        var runtime = new RuntimeContext(assistant, state, buffer, gate, faults, control);
        var events = new AssistantEventDispatcher(new object(), state, NullLogger.Instance, control, faults, startWorker: false);
        List<ILifecycleParticipant> list = participants is null ? [] : [.. participants];
        if (extraParticipant is not null)
            list.Add(extraParticipant(events));
        var lifecycle = new RuntimeLifecycleManager(new object(), runtime, stopSignal, tasks, events, list, NullLogger.Instance);
        return new Fixture(state, gate, faults, tasks, events, lifecycle);
    }

    private sealed class Fixture(
        StateStore state,
        InputGate inputGate,
        RuntimeFaultSignal faults,
        AssistantTaskSupervisor tasks,
        AssistantEventDispatcher events,
        RuntimeLifecycleManager lifecycle) : IDisposable
    {
        public StateStore State { get; } = state;
        public InputGate InputGate { get; } = inputGate;
        public RuntimeFaultSignal Faults { get; } = faults;
        public AssistantTaskSupervisor Tasks { get; } = tasks;
        public AssistantEventDispatcher Events { get; } = events;
        public RuntimeLifecycleManager Lifecycle { get; } = lifecycle;

        public void Dispose() => Lifecycle.Dispose();
    }

    private sealed class DelegateParticipant(
        string name,
        List<string> trace,
        Func<CancellationToken, Task>? onStart = null,
        Func<Task>? onStop = null) : ILifecycleParticipant
    {
        public string Name => name;

        public async Task StartAsync(CancellationToken cancellationToken)
        {
            trace.Add($"start:{name}");
            if (onStart is not null)
                await onStart(cancellationToken).ConfigureAwait(false);
        }

        public async Task StopAsync()
        {
            trace.Add($"stop:{name}");
            if (onStop is not null)
                await onStop().ConfigureAwait(false);
        }

        public ValueTask DisposeAsync()
        {
            trace.Add($"dispose:{name}");
            return ValueTask.CompletedTask;
        }
    }
}
