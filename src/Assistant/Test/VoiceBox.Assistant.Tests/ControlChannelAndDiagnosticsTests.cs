using System.Diagnostics;
using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.CoreDomain.Context;
using VoiceBox.Assistant.CoreDomain.State;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Assistant.Runtime.Context;
using VoiceBox.Assistant.Runtime.Control;
using VoiceBox.Assistant.Runtime.Diagnostics;
using VoiceBox.Core.Services.AcousticProcessing;
using Xunit;
using Xunit.Abstractions;

namespace VoiceBox.Assistant.Tests;

public sealed class ControlChannelAndDiagnosticsTests(ITestOutputHelper output)
{
    [Fact]
    public void InputGate_InitialState_IsClosedAndTogglesAtomically()
    {
        // Arrange & Act
        var gate = new InputGate();

        // Assert (BUG-01: gate must start closed before StartAsync reaches Running).
        Assert.False(gate.IsOpen);
        gate.Open();
        Assert.True(gate.IsOpen);
        gate.Close();
        Assert.False(gate.IsOpen);
    }

    [Fact]
    public async Task RuntimeFaultSignal_TryRecord_IsStickyClosesGateSignalsStopAndPreservesStoppedPhase()
    {
        // Arrange
        var stateStore = new StateStore();
        var gate = new InputGate();
        gate.Open();
        using var stopSignal = new AssistantStopSignal();
        var faults = new RuntimeFaultSignal(stateStore, gate, stopSignal, NullLogger.Instance);
        Assert.True(stateStore.TryConvergeTerminal(LifecyclePhase.Stopped, out _, out _));

        var first = new AssistantFailure("VBX-CTRL-006", "data-plane", "Test", "first-fault");
        var second = new AssistantFailure("VBX-CTRL-007", "data-plane", "Test", "second-fault");

        // Act
        bool firstRecorded = faults.TryRecord(first);
        bool secondRecorded = faults.TryRecord(second);

        // Assert (BUG-02: sticky first fault never regresses Stopped phase).
        Assert.True(firstRecorded);
        Assert.False(secondRecorded);
        Assert.False(gate.IsOpen);
        Assert.True(stopSignal.IsStopping);
        Assert.True(faults.HasFault);
        Assert.Equal(first, faults.CurrentFault);
        Assert.Equal(first, await faults.FirstFaultTask);
        Assert.Equal(LifecyclePhase.Stopped, stateStore.Current.Phase);
        Assert.Equal(AssistantState.Stopped, stateStore.Current.PublicState);
    }

    [Fact]
    public async Task BargeInRuntimeObserver_NotifyDataPlaneFaultAfterControlStopped_FallsBackToRuntimeFaultSignal()
    {
        // Arrange (P2-B): ControlChannel has already passed stop barrier -> TryTerminate returns false -> observer falls back to RuntimeFaultSignal.
        var stateStore = new StateStore();
        var gate = new InputGate();
        using var stopSignal = new AssistantStopSignal();
        var faults = new RuntimeFaultSignal(stateStore, gate, stopSignal, NullLogger.Instance);
        using var control = new ControlChannel();
        await using var events = new Runtime.Events.AssistantEventDispatcher(new object(), stateStore, NullLogger.Instance, startWorker: false);
        await control.DrainAndCloseIngressAsync();
        Assert.True(control.IsBarrierPassed);

        var observer = new BargeInRuntimeObserver(control, events, faults);
        var lateFault = new AssistantFailure("VBX-CTRL-006", "data-plane", "RenderReference", "late-dtd-fault");

        // Act
        observer.NotifyDataPlaneFault(lateFault);

        // Assert
        Assert.False(control.HasTerminalFault);
        Assert.True(faults.HasFault);
        Assert.Equal(lateFault, faults.CurrentFault);
        Assert.Equal(lateFault, stateStore.Current.Fault);
    }

    [Fact]
    public async Task StateStore_WaitForChangeAsync_WakesImmediatelyOnMutationOrTerminalPhase()
    {
        // Arrange
        var store = new StateStore();
        AssistantSnapshot initial = store.Current;

        // Act
        Task waitTask = store.WaitForChangeAsync(initial);
        Assert.False(waitTask.IsCompleted);
        Assert.True(store.TryAdvancePhase(LifecyclePhase.Starting, out _, out AssistantSnapshot starting));

        // Assert
        await waitTask.WaitAsync(TimeSpan.FromSeconds(5));
        Task alreadyChanged = store.WaitForChangeAsync(initial);
        Assert.True(alreadyChanged.IsCompletedSuccessfully);

        Task waitTurn = store.WaitForChangeAsync(starting);
        Assert.False(waitTurn.IsCompleted);
        Assert.True(store.TryConvergeTerminal(LifecyclePhase.Stopped, out _, out _));
        await waitTurn.WaitAsync(TimeSpan.FromSeconds(5));
    }

    [Fact]
    public void ControlChannel_CriticalLane_TryEnqueueAndTryRead_SteadyState_IsZeroAllocation()
    {
        // Arrange
        using var channel = new ControlChannel();
        ControlMessage message = ControlMessage.SpeechAudioAvailable();

        for (int i = 0; i < 4; i++)
        {
            Assert.True(channel.TryEnqueueCritical(in message));
            Assert.True(channel.TryReadCriticalForTest(out _));
        }

        // Act
        long before = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 100; i++)
        {
            Assert.True(channel.TryEnqueueCritical(in message));
            Assert.True(channel.TryReadCriticalForTest(out _));
        }
        long allocated = GC.GetAllocatedBytesForCurrentThread() - before;

        // Assert
        Assert.Equal(0, allocated);
    }

    [Fact]
    public async Task ControlChannel_CriticalLaneOverflow_TriggersVbxCtrl001AndClosesBothLanes()
    {
        // Arrange
        var faulted = new TaskCompletionSource<AssistantFailure>(TaskCreationOptions.RunContinuationsAsynchronously);
        using var channel = new ControlChannel();
        ControlMessage msg = ControlMessage.SpeechAudioAvailable();
        for (int i = 0; i < ControlChannel.CriticalCapacity; i++)
            Assert.True(channel.TryEnqueueCritical(in msg));

        // Act: 65th critical message triggers VBX-CTRL-001 terminal fault.
        bool accepted65th = channel.TryEnqueueCritical(in msg);
        using var loop = new ControlLoop(channel, new DelegateHandler(_ => ControlVerdict.Rejected, f => faulted.TrySetResult(f)));
        await loop.StartAsync();
        AssistantFailure failure = await faulted.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await loop.WaitForCompletionAsync();

        // Assert
        Assert.False(accepted65th);
        Assert.True(channel.HasTerminalFault);
        Assert.False(channel.CanAcceptSignals);
        Assert.Equal("VBX-CTRL-001", failure.Code);
        Assert.False(channel.TryEnqueueCritical(in msg));
        Assert.False((await channel.EnqueueAsync(ControlMessage.TurnCompleted(1, false))).Accepted);
    }

    [Fact]
    public async Task ControlLoop_StopAsync_WithoutDispose_ExitsConsumerThreadAndAtomicallyClosesBothLanes()
    {
        // Arrange (BUG-08(①) & BUG-08(②))
        int handled = 0;
        using var channel = new ControlChannel();
        using var loop = new ControlLoop(channel, new DelegateHandler(_ =>
        {
            Interlocked.Increment(ref handled);
            return new ControlVerdict(Accepted: true, StateChanged: false);
        }));

        await loop.StartAsync();
        Assert.True(loop.IsRunning);
        ControlVerdict beforeStop = await channel.EnqueueAsync(ControlMessage.TurnCompleted(1, false));
        Assert.True(beforeStop.Accepted);

        // Act: StopAsync WITHOUT Dispose must drain, close both lanes atomically, and terminate the OS consumer thread.
        await loop.StopAsync();

        // Assert
        Assert.True(loop.LoopTask.IsCompleted);
        Assert.False(loop.IsRunning);
        Assert.False(channel.CanAcceptSignals);
        ControlMessage critical = ControlMessage.SpeechAudioAvailable();
        Assert.False(channel.TryEnqueueCritical(in critical));
        Assert.False((await channel.EnqueueAsync(ControlMessage.TurnCompleted(2, false))).Accepted);
        Assert.Equal(1, Volatile.Read(ref handled));
    }

    [Fact]
    public async Task ControlLoop_CriticalLane_EnqueueToDispatchLatency_StaysWithinCallbackBudget()
    {
        // Arrange
        const int samples = 80;
        using var channel = new ControlChannel();
        var dispatched = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        var latenciesMs = new double[samples];
        var enqueueTicks = new long[samples];
        int received = 0;

        using var loop = new ControlLoop(channel, new DelegateHandler(message =>
        {
            int idx = (int)message.TurnId;
            if (idx >= 0 && idx < samples)
            {
                long now = Stopwatch.GetTimestamp();
                latenciesMs[idx] = (now - Volatile.Read(ref enqueueTicks[idx])) * 1000.0 / Stopwatch.Frequency;
                if (Interlocked.Increment(ref received) == samples)
                    dispatched.TrySetResult(true);
            }
            return ControlVerdict.Rejected;
        }));
        await loop.StartAsync();

        // Act
        for (int i = 0; i < samples; i++)
        {
            ControlMessage message = ControlMessage.PlaybackTransportStarted(i);
            Volatile.Write(ref enqueueTicks[i], Stopwatch.GetTimestamp());
            Assert.True(channel.TryEnqueueCritical(in message));
            await Task.Delay(1);
        }

        await dispatched.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await loop.StopAsync();

        // Assert
        Array.Sort(latenciesMs);
        double p99 = latenciesMs[(int)Math.Floor((samples - 1) * 0.99)];
        double max = latenciesMs[^1];
        output.WriteLine($"ControlLoop critical lane latency: p99={p99:F2} ms, max={max:F2} ms");
        Assert.True(p99 <= 20.0, $"Expected p99 <= 20ms (1 callback period), got {p99:F2}ms.");
        Assert.True(max <= 40.0, $"Expected max <= 40ms (2 callback periods), got {max:F2}ms.");
    }

    [Fact]
    public async Task ControlLoop_NormalAndCritical_ThroughputAndSemantics()
    {
        // Arrange
        using var channel = new ControlChannel();
        int handled = 0;
        using var loop = new ControlLoop(channel, new DelegateHandler(_ =>
        {
            Interlocked.Increment(ref handled);
            return new ControlVerdict(Accepted: true, StateChanged: false);
        }));
        await loop.StartAsync();

        for (int i = 0; i < 200; i++)
            _ = await channel.EnqueueAsync(ControlMessage.TurnCompleted(i, false));

        // Act
        long startTs = Stopwatch.GetTimestamp();
        const int normalCount = 10_000;
        for (int i = 0; i < normalCount; i++)
        {
            ControlVerdict verdict = await channel.EnqueueAsync(ControlMessage.TurnCompleted(i, false));
            Assert.True(verdict.Accepted);
        }
        double elapsedMs = Stopwatch.GetElapsedTime(startTs).TotalMilliseconds;

        await channel.DrainAndCloseIngressAsync();
        Assert.False(channel.CanAcceptSignals);
        ControlVerdict afterBarrier = await channel.EnqueueAsync(ControlMessage.TurnCompleted(999, false));
        Assert.False(afterBarrier.Accepted);

        await loop.StopAsync();

        // Assert
        Assert.Equal(normalCount + 200, Volatile.Read(ref handled));
        output.WriteLine($"ControlChannel.EnqueueAsync ({normalCount} round-trips): {elapsedMs:F3} ms");
    }

    [Fact]
    public void ControlChannel_WithBenchmarkProbe_TracksInterruptionAdmissionsLockFreeAndCapturePosition()
    {
        // Arrange
        var positionProvider = new StubCapturePositionProvider(1280);
        var probe = new VoiceAssistantBenchmarkProbe(positionProvider);
        using var channel = new ControlChannel(probe);
        ControlMessage bargeIn = ControlMessage.BargeInConfirmed(7);

        // Act & Assert
        Assert.True(probe.InterruptionAdmissionsSettled);
        Assert.True(channel.TryEnqueueCritical(in bargeIn, trackInterruptionAdmission: true));
        Assert.False(probe.InterruptionAdmissionsSettled);

        probe.ObserveControlTrace("barge-in-queued", turnId: 2, operationId: 7, detail: "test");
        VoiceAssistantBenchmarkProbe.ControlTraceEntry[] trace = probe.GetControlTrace();
        Assert.Single(trace);
        Assert.Equal(1280, trace[0].CaptureSamplePosition);
        Assert.Equal("barge-in-queued", trace[0].Stage);

        Assert.True(channel.TryReadCriticalForTest(out ControlMessage read));
        Assert.Equal(ControlMessageKind.BargeInConfirmed, read.Kind);
        Assert.True(probe.InterruptionAdmissionsSettled);
    }

    [Fact]
    public void AecMetricsSampler_NullSource_IsZeroAllocAndLockFreeFastPath()
    {
        // Arrange
        var clock = new ManualTimeProvider();
        var sampler = new AecMetricsSampler(source: null, NullLogger.Instance, clock);
        sampler.SampleIfDue();

        // Act
        long before = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 1_000; i++)
        {
            sampler.SampleIfDue();
            Assert.False(sampler.TryGetLatest(out _));
        }
        long allocated = GC.GetAllocatedBytesForCurrentThread() - before;

        // Assert
        Assert.Equal(0, allocated);
    }

    [Fact]
    public void AecMetricsSampler_WithSource_ThrottlesByInjectedClockAndHandlesThrow()
    {
        // Arrange
        var clock = new ManualTimeProvider();
        var source = new StubAcousticMetricsSource();
        var sampler = new AecMetricsSampler(source, NullLogger.Instance, clock);

        // Act 1: First sample succeeds.
        sampler.SampleIfDue();
        Assert.Equal(1, source.Calls);
        Assert.True(sampler.TryGetLatest(out AcousticProcessingMetrics first));
        Assert.Equal(1, first.DelayMs);

        // Act 2: Within 20ms throttle window -> skipped.
        clock.Advance(TimeSpan.FromMilliseconds(10));
        sampler.SampleIfDue();
        Assert.Equal(1, source.Calls);

        // Act 3: Past 20ms window with throwing source -> swallowed safely, keeps previous snapshot.
        clock.Advance(TimeSpan.FromMilliseconds(15));
        source.ShouldThrow = true;
        sampler.SampleIfDue();
        Assert.Equal(2, source.Calls);
        Assert.True(sampler.TryGetLatest(out AcousticProcessingMetrics afterThrow));
        Assert.Equal(1, afterThrow.DelayMs);

        // Act 4: Reset clears cached snapshot and throttle window.
        source.ShouldThrow = false;
        sampler.Reset();
        Assert.False(sampler.TryGetLatest(out _));
        sampler.SampleIfDue();
        Assert.Equal(3, source.Calls);
        Assert.True(sampler.TryGetLatest(out AcousticProcessingMetrics afterReset));
        Assert.Equal(3, afterReset.DelayMs);
    }

    [Fact]
    public void TurnContext_PerTurnToken_CancelsOnRetireReplaceAndDisposeWithoutObjectDisposedRace()
    {
        // Arrange
        var stateStore = new StateStore();
        Assert.True(stateStore.TryAdvancePhase(LifecyclePhase.Starting, out _, out _));
        Assert.True(stateStore.TryAdvancePhase(LifecyclePhase.Running, out _, out AssistantSnapshot running));
        TurnState turn1State = TurnState.Initial with { ConversationState = AssistantState.Thinking, TurnId = 1 };
        Assert.True(stateStore.TryCommitTurnState(running.TurnVersion, turn1State, out _, out AssistantSnapshot s1));

        using var activeTurn = new ActiveTurnHolder();

        // Unknown turn returns pre-canceled lease.
        using (TurnTokenLease unknownLease = activeTurn.AcquireTurnToken(99))
            Assert.True(unknownLease.Token.IsCancellationRequested);

        // Act 1: Per-turn TurnContext(1) -> AcquireTokenLease -> Retire(cancel: true) cancels single CTS and blocks late op acquisition.
        var turn1 = new TurnContext(1, CancellationToken.None, "alice", responseOperationId: 101);
        Assert.Null(activeTurn.Replace(turn1));
        Assert.Equal(1, activeTurn.ActiveTurnId);
        Assert.Equal("alice", activeTurn.Current!.ActiveUserId);
        Assert.True(activeTurn.IsCurrentResponseOperation(1, 101, stateStore));

        TurnTokenLease lease1 = activeTurn.AcquireTurnToken(1);
        Assert.False(lease1.Token.IsCancellationRequested);
        Assert.True(activeTurn.TryDetach(1, out TurnContext? detached1));
        detached1!.Retire(cancel: true);
        Assert.True(lease1.Token.IsCancellationRequested);
        Assert.Equal(0, activeTurn.ActiveTurnId);

        // Linking a retired-but-still-leased token must NOT throw ObjectDisposedException; idempotent double Dispose is safe.
        using (var linked = CancellationTokenSource.CreateLinkedTokenSource(lease1.Token))
            Assert.True(linked.IsCancellationRequested);
        lease1.Dispose();
        lease1.Dispose();

        // Late operation token acquisition after Retire is rejected even before StateStore transitions.
        Assert.False(activeTurn.TryAcquireResponseOperationToken(1, 101, stateStore, out _));

        // Act 2: Normal playback completion retires turn WITHOUT canceling its completing token (even across a second Retire).
        TurnState turn2State = TurnState.Initial with { ConversationState = AssistantState.Speaking, TurnId = 2 };
        Assert.True(stateStore.TryCommitTurnState(s1.TurnVersion, turn2State, out _, out AssistantSnapshot s2));
        var turn2 = new TurnContext(2, CancellationToken.None, "bob");
        Assert.Null(activeTurn.Replace(turn2));
        using (TurnTokenLease lease2a = activeTurn.AcquireTurnToken(2))
        using (TurnTokenLease lease2b = activeTurn.AcquireTurnToken(2))
        {
            Assert.True(activeTurn.TryDetach(2, out TurnContext? detached2));
            detached2!.Retire(cancel: false);
            Assert.False(activeTurn.TryDetach(2, out _));
            Assert.False(lease2a.Token.IsCancellationRequested);
            Assert.False(lease2b.Token.IsCancellationRequested);
        }

        // Act 3: Throwing CancellationToken callback is absorbed cleanly without propagating AggregateException onto ControlLoop.
        TurnState turn3State = TurnState.Initial with { ConversationState = AssistantState.Thinking, TurnId = 3 };
        Assert.True(stateStore.TryCommitTurnState(s2.TurnVersion, turn3State, out _, out _));
        var turn3 = new TurnContext(3, CancellationToken.None, "alice");
        Assert.Null(activeTurn.Replace(turn3));
        using (TurnTokenLease lease3 = activeTurn.AcquireTurnToken(3))
        {
            using CancellationTokenRegistration _ = lease3.Token.Register(static () => throw new InvalidOperationException("external-callback-boom"));
            var turn4 = new TurnContext(4, CancellationToken.None, "bob");
            TurnContext? prev = activeTurn.Replace(turn4);
            Assert.Same(turn3, prev);
            prev!.Retire(cancel: true);
            Assert.True(lease3.Token.IsCancellationRequested);
        }

        using TurnTokenLease lease4 = activeTurn.AcquireTurnToken(4);
        Assert.False(lease4.Token.IsCancellationRequested);
        activeTurn.Dispose();
        Assert.True(lease4.Token.IsCancellationRequested);
        using (TurnTokenLease afterDispose = activeTurn.AcquireTurnToken(4))
            Assert.True(afterDispose.Token.IsCancellationRequested);
    }

    [Fact]
    public async Task TurnContext_ConcurrentAcquireLinkAndRetire_NeverThrowsObjectDisposedException()
    {
        // Arrange
        using var activeTurn = new ActiveTurnHolder();
        using var stop = new CancellationTokenSource();
        long currentTurn = 1;
        activeTurn.Replace(new TurnContext(1, CancellationToken.None, "alice"));

        // Act: Reader tasks concurrently acquire leases and link CTS while writer rotates/retires 200 per-turn TurnContext instances.
        Task[] readers = Enumerable.Range(0, 4).Select(_ => Task.Run(() =>
        {
            while (!stop.IsCancellationRequested)
            {
                long id = Volatile.Read(ref currentTurn);
                using TurnTokenLease lease = activeTurn.AcquireTurnToken(id);
                using var linked = CancellationTokenSource.CreateLinkedTokenSource(lease.Token);
                bool cancelled = linked.Token.IsCancellationRequested;
                if (cancelled && id < 0)
                    throw new InvalidOperationException("Unreachable guard.");
            }
        })).ToArray();

        for (long turn = 2; turn <= 200; turn++)
        {
            if (turn % 2 == 0 && activeTurn.TryDetach(turn - 1, out TurnContext? detached))
                detached!.Retire(cancel: turn % 4 == 0);
            TurnContext? previous = activeTurn.Replace(new TurnContext(turn, CancellationToken.None, "bob"));
            previous?.Retire(cancel: true);
            Volatile.Write(ref currentTurn, turn);
        }

        await stop.CancelAsync();
        await Task.WhenAll(readers).WaitAsync(TimeSpan.FromSeconds(5));

        // Assert
        Assert.Equal(200, activeTurn.ActiveTurnId);
    }

    [Fact]
    public async Task TurnContext_ConcurrentRetireCancelAndLastLeaseRelease_NeverSkipsCancellationOrThrows()
    {
        for (int i = 1; i <= 500; i++)
        {
            var turn = new TurnContext(i, CancellationToken.None, "alice");
            TurnTokenLease lease = turn.AcquireTokenLease();
            CancellationToken token = lease.Token;
            using var start = new Barrier(2);

            Task retireTask = Task.Run(() =>
            {
                start.SignalAndWait();
                turn.Retire(cancel: true);
            });
            Task releaseTask = Task.Run(() =>
            {
                start.SignalAndWait();
                lease.Dispose();
            });

            await Task.WhenAll(retireTask, releaseTask).WaitAsync(TimeSpan.FromSeconds(5));
            Assert.True(token.IsCancellationRequested, $"Iteration {i}: token was disposed without running cancellation.");
        }
    }

    private sealed class DelegateHandler(Func<ControlMessage, ControlVerdict> onMessage, Action<AssistantFailure>? onFault = null) : IControlMessageHandler
    {
        public ControlVerdict HandleMessage(ControlMessage message) => onMessage(message);

        public void HandleTerminalFault(AssistantFailure failure) => onFault?.Invoke(failure);
    }

    private sealed class StubCapturePositionProvider(long position) : ICapturePositionProvider
    {
        public long CurrentCaptureSamplePosition => position;
    }

    private sealed class StubAcousticMetricsSource : IAcousticProcessingMetricsSource
    {
        public int Calls { get; private set; }

        public bool ShouldThrow { get; set; }

        public bool TryGetLatestMetrics(out AcousticProcessingMetrics metrics)
        {
            Calls++;
            if (ShouldThrow)
                throw new InvalidOperationException("metrics-unavailable");

            metrics = new AcousticProcessingMetrics { DelayMs = Calls };
            return true;
        }
    }
}
