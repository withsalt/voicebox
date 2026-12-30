using VoiceBox.Assistant.Kernel.Signals;
using VoiceBox.Assistant.Runtime.Control;
using VoiceBox.Assistant.Runtime.Control.Contracts;
using VoiceBox.Assistant.Runtime.Control.Models;
using VoiceBox.Assistant.Runtime.Lifecycle;
using VoiceBox.Assistant.Tests.Fakes;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class ControlMailboxAndLifecycleTests
{
    [Fact]
    public async Task ControlMailbox_CriticalCapacity_ExactBoundaryAndOverflowTerminalFault()
    {
        using var mailbox = new ControlMailbox();
        ControlMessage message = ControlMessage.SpeechAudioAvailable();

        for (int i = 0; i < ControlMailbox.CriticalCapacity - 1; i++)
            Assert.True(mailbox.TryEnqueueCritical(in message));
        Assert.False(mailbox.HasTerminalFault);

        Assert.True(mailbox.TryEnqueueCritical(in message));
        Assert.False(mailbox.HasTerminalFault);

        Assert.False(mailbox.TryEnqueueCritical(in message));
        Assert.True(mailbox.HasTerminalFault);

        var faultReceived = new TaskCompletionSource<AssistantFailure>(TaskCreationOptions.RunContinuationsAsynchronously);
        mailbox.Bind(new DelegateMailboxHandler(_ => ControlVerdict.Rejected, f => faultReceived.TrySetResult(f)));
        mailbox.EnsureStarted();

        AssistantFailure fault = await faultReceived.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.Equal("VBX-CTRL-001", fault.Code);
        Assert.True(mailbox.HasSettledAllInterruptionAdmissions);
    }

    [Fact]
    public async Task ControlMailbox_StopBarrier_ConcurrentCompletionsReturnRejectedWithoutFaultOrSlotLeak()
    {
        using var mailbox = new ControlMailbox();
        using var handlerGate = new ManualResetEventSlim(initialState: false);
        var inFirst = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        int faultCount = 0;

        mailbox.Bind(new DelegateMailboxHandler(
            message =>
            {
                if (message.TurnId == 1)
                {
                    inFirst.TrySetResult(true);
                    handlerGate.Wait(TimeSpan.FromSeconds(5));
                }
                return new ControlVerdict(Accepted: true, StateChanged: message.TurnId == 1);
            },
            _ => Interlocked.Increment(ref faultCount)));
        mailbox.EnsureStarted();

        ValueTask<ControlVerdict> first = mailbox.EnqueueAsync(ControlMessage.ResponseGenerated(1, 1, "first"));
        await inFirst.Task.WaitAsync(TimeSpan.FromSeconds(5));

        Task stopTask = mailbox.DrainAndCloseIngressAsync();

        Task<ControlVerdict>[] racers = Enumerable.Range(2, 20)
            .Select(i => mailbox.EnqueueAsync(ControlMessage.ResponseGenerated(i, i, "after-stop")).AsTask())
            .ToArray();

        handlerGate.Set();
        ControlVerdict firstVerdict = await first.AsTask().WaitAsync(TimeSpan.FromSeconds(5));
        await stopTask.WaitAsync(TimeSpan.FromSeconds(5));
        ControlVerdict[] postStopVerdicts = await Task.WhenAll(racers).WaitAsync(TimeSpan.FromSeconds(5));

        Assert.True(firstVerdict.Accepted);
        Assert.True(firstVerdict.StateChanged);
        Assert.All(postStopVerdicts, static v => Assert.False(v.Accepted));
        Assert.Equal(0, faultCount);
        Assert.False(mailbox.HasTerminalFault);
        Assert.Equal(ControlMailbox.CompletionCapacity, mailbox.AvailableCompletionSlots);
    }

    [Fact]
    public async Task ControlMailbox_StopBarrier_DrainsPreBarrierCriticalItemsEvenWhenNormalWasBlocked()
    {
        using var mailbox = new ControlMailbox();
        using var releaseFirst = new ManualResetEventSlim(initialState: false);
        var enteredFirst = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        var handledCriticalIds = new List<long>();

        mailbox.Bind(new DelegateMailboxHandler(message =>
        {
            if (message.Kind == ControlMessageKind.ResponseGenerated)
            {
                enteredFirst.TrySetResult(true);
                releaseFirst.Wait(TimeSpan.FromSeconds(5));
                return new ControlVerdict(Accepted: true, StateChanged: false);
            }

            if (message.Kind == ControlMessageKind.PlaybackTransportStarted)
                handledCriticalIds.Add(message.TurnId);
            return new ControlVerdict(Accepted: true, StateChanged: false);
        }));
        mailbox.EnsureStarted();

        ValueTask<ControlVerdict> inFlight = mailbox.EnqueueAsync(ControlMessage.ResponseGenerated(1, 1, "block"));
        await enteredFirst.Task.WaitAsync(TimeSpan.FromSeconds(5));

        for (int i = 1; i <= ControlMailbox.CriticalCapacity; i++)
            Assert.True(mailbox.TryEnqueueCritical(ControlMessage.PlaybackTransportStarted(i)));

        Task barrierTask = mailbox.DrainAndCloseIngressAsync();
        Assert.False(mailbox.TryEnqueueCritical(ControlMessage.PlaybackTransportStarted(999)));

        releaseFirst.Set();
        await inFlight.AsTask().WaitAsync(TimeSpan.FromSeconds(5));
        await barrierTask.WaitAsync(TimeSpan.FromSeconds(5));

        Assert.Equal(Enumerable.Range(1, ControlMailbox.CriticalCapacity).Select(static i => (long)i).ToArray(), handledCriticalIds);
    }

    [Fact]
    public async Task ControlMailbox_TerminalFault_ConvergesAfterInFlightMessageCommit()
    {
        using var mailbox = new ControlMailbox();
        var log = new List<string>();
        var inHandler = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        using var releaseHandler = new ManualResetEventSlim(initialState: false);
        var faultHandled = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);

        mailbox.Bind(new DelegateMailboxHandler(
            message =>
            {
                inHandler.TrySetResult(true);
                releaseHandler.Wait(TimeSpan.FromSeconds(5));
                log.Add($"committed:{message.TurnId}");
                return new ControlVerdict(Accepted: true, StateChanged: true);
            },
            fault =>
            {
                log.Add($"fault:{fault.Code}");
                faultHandled.TrySetResult(true);
            }));
        mailbox.EnsureStarted();

        ValueTask<ControlVerdict> inFlight = mailbox.EnqueueAsync(ControlMessage.ResponseGenerated(7, 7, "ok"));
        await inHandler.Task.WaitAsync(TimeSpan.FromSeconds(5));

        Assert.True(mailbox.TryTerminate(new AssistantFailure("VBX-CTRL-099", "test", "unit", "simulated")));
        releaseHandler.Set();

        ControlVerdict verdict = await inFlight.AsTask().WaitAsync(TimeSpan.FromSeconds(5));
        await faultHandled.Task.WaitAsync(TimeSpan.FromSeconds(5));

        Assert.True(verdict.Accepted);
        Assert.True(verdict.StateChanged);
        Assert.Equal(["committed:7", "fault:VBX-CTRL-099"], log);
    }

    [Fact]
    public async Task ControlMailbox_DrainAndCloseIngress_DuringTerminalFault_WaitsForInFlightHandlerAndFaultConvergence()
    {
        using var mailbox = new ControlMailbox();
        var inHandler = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        using var releaseHandler = new ManualResetEventSlim(initialState: false);
        int faultConverged = 0;

        mailbox.Bind(new DelegateMailboxHandler(
            _ =>
            {
                inHandler.TrySetResult(true);
                releaseHandler.Wait(TimeSpan.FromSeconds(5));
                return new ControlVerdict(Accepted: true, StateChanged: false);
            },
            _ => Interlocked.Exchange(ref faultConverged, 1)));
        mailbox.EnsureStarted();

        ValueTask<ControlVerdict> inFlight = mailbox.EnqueueAsync(ControlMessage.ResponseGenerated(1, 1, "in-flight"));
        await inHandler.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.True(mailbox.TryTerminate(new AssistantFailure("VBX-CTRL-099", "test", "unit", "simulated")));

        Task drainTask = mailbox.DrainAndCloseIngressAsync();
        await Task.Delay(20);
        Assert.False(drainTask.IsCompleted);

        releaseHandler.Set();
        await inFlight.AsTask().WaitAsync(TimeSpan.FromSeconds(5));
        await drainTask.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.Equal(1, Volatile.Read(ref faultConverged));
        Assert.True(mailbox.HasSettledAllInterruptionAdmissions);
    }

    [Fact]
    public async Task ControlMailbox_InterruptionAdmissions_SettleAfterDispatchAndOnFault()
    {
        using var mailbox = new ControlMailbox();
        var done = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        ControlMessage interrupt = ControlMessage.BargeInConfirmed(1);

        Assert.True(mailbox.TryEnqueueCritical(in interrupt, trackInterruptionAdmission: true));
        Assert.False(mailbox.HasSettledAllInterruptionAdmissions);

        mailbox.Bind(new DelegateMailboxHandler(_ =>
        {
            done.TrySetResult(true);
            return ControlVerdict.Rejected;
        }));
        mailbox.EnsureStarted();

        await done.Task.WaitAsync(TimeSpan.FromSeconds(5));
        SpinWait.SpinUntil(() => mailbox.HasSettledAllInterruptionAdmissions, TimeSpan.FromSeconds(2));
        Assert.True(mailbox.HasSettledAllInterruptionAdmissions);
    }

    [Fact]
    public void UnstartedVoiceAssistant_Dispose_CreatesZeroControlAndEventThreads()
    {
        using var harness = new TestAssistantHarness();
        System.Reflection.FieldInfo lifecycleField = typeof(VoiceAssistant).GetField("_lifecycle", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!;
        System.Reflection.FieldInfo eventsField = typeof(VoiceAssistant).GetField("_events", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!;
        var lifecycle = (AssistantLifecycle)lifecycleField.GetValue(harness.Assistant)!;
        var events = (Runtime.Publications.Dispatching.AssistantEventPublisher)eventsField.GetValue(harness.Assistant)!;

        Assert.False(events.IsStarted);
        harness.Assistant.Dispose();
        Assert.False(events.IsStarted);
        Assert.True(lifecycle.IsDisposed);
        Assert.True(lifecycle.IsStopping);
    }

    [Fact]
    public async Task AssistantLifecycle_StopAfterRun_IsStoppingNeverRegressesToFalse()
    {
        using var harness = new TestAssistantHarness();
        System.Reflection.FieldInfo lifecycleField = typeof(VoiceAssistant).GetField("_lifecycle", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!;
        var lifecycle = (AssistantLifecycle)lifecycleField.GetValue(harness.Assistant)!;

        await harness.Assistant.StartAsync();
        Assert.False(lifecycle.IsStopping);
        Assert.True(lifecycle.CanOpenInput);

        await harness.Assistant.StopAsync();
        Assert.True(lifecycle.IsStopping);
        Assert.True(lifecycle.IsCancelled);
        Assert.False(lifecycle.CanOpenInput);
    }

    [Fact]
    public void TurnSlots_TryAttachResponseCts_NeverOverwritesNewerTurnsSlot()
    {
        using var slots = new TurnSlots();
        var store = new Runtime.Control.State.TurnStateStore();
        // Store still reflects Turn 1 while BargeInTurnFlow has begun Turn 2.
        store.Publish(Kernel.Models.TurnState.Initial with { ConversationState = Api.State.AssistantState.Speaking, TurnId = 1, NextTurnOrdinal = 2 });
        slots.BeginTurn(turnId: 2);
        slots.Store(turnId: 2, new float[] { 0.25f, 0.5f });

        using var lateTurn1Cts = new CancellationTokenSource();
        Assert.False(slots.TryAttachResponseCts(turnId: 1, lateTurn1Cts, store));

        // Turn 2's active slot and stored audio must remain completely intact.
        ReadOnlyMemory<float> audio = slots.TakeRecognitionAudio(turnId: 2);
        Assert.Equal(2, audio.Length);
        Assert.Equal(0.25f, audio.Span[0]);
    }

    [Fact]
    public void ControlMailbox_FaultedConsumer_DisposeAbsorbsFaultAndCleansResources()
    {
        var mailbox = new ControlMailbox();
        mailbox.Bind(new DelegateMailboxHandler(
            _ => throw new InvalidOperationException("Simulated consumer crash"),
            _ => throw new InvalidOperationException("Simulated fault-handler crash")));
        mailbox.EnsureStarted();
        Assert.True(mailbox.TryEnqueueCritical(ControlMessage.SpeechAudioAvailable()));

        // Wait briefly for consumer to fault, then Dispose must NOT throw or hang.
        Thread.Sleep(50);
        mailbox.Dispose();
        Assert.True(mailbox.HasSettledAllInterruptionAdmissions);
    }

    [Fact]
    public async Task ControlMailbox_Dispose_DoesNotHangPendingCompletionWaiters()
    {
        var mailbox = new ControlMailbox();
        using var handlerGate = new ManualResetEventSlim(initialState: false);
        var enteredFirst = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);

        mailbox.Bind(new DelegateMailboxHandler(_ =>
        {
            enteredFirst.TrySetResult(true);
            handlerGate.Wait(TimeSpan.FromSeconds(5));
            return new ControlVerdict(Accepted: true, StateChanged: false);
        }));
        mailbox.EnsureStarted();

        var tasks = new List<Task<ControlVerdict>>();
        tasks.Add(mailbox.EnqueueAsync(ControlMessage.ResponseGenerated(1, 1, "first"), CancellationToken.None).AsTask());
        await enteredFirst.Task.WaitAsync(TimeSpan.FromSeconds(5));

        // Fill all remaining completion slots plus overflow waiters with CancellationToken.None.
        for (int i = 2; i <= ControlMailbox.CompletionCapacity + 6; i++)
            tasks.Add(mailbox.EnqueueAsync(ControlMessage.ResponseGenerated(i, i, "queued"), CancellationToken.None).AsTask());

        Task disposeTask = Task.Run(() =>
        {
            handlerGate.Set();
            mailbox.Dispose();
        });

        await disposeTask.WaitAsync(TimeSpan.FromSeconds(5));
        ControlVerdict[] verdicts = await Task.WhenAll(tasks).WaitAsync(TimeSpan.FromSeconds(5));
        Assert.Contains(verdicts, static v => !v.Accepted);
    }

    [Fact]
    public async Task StartAsync_FailureDuringConcurrentDispose_PreservesOriginalStartupException()
    {
        var harness = new TestAssistantHarness();
        var startEntered = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        var startGate = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        harness.Record.StartEntered = startEntered;
        harness.Record.StartGate = startGate;

        Task startTask = harness.Assistant.StartAsync();
        await startEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));

        Task disposeTask = Task.Run(() => harness.Assistant.Dispose());
        await Task.Delay(20);
        startGate.TrySetException(new InvalidOperationException("Simulated audio hardware failure."));

        Exception ex = await Assert.ThrowsAnyAsync<Exception>(() => startTask.WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.True(ex is InvalidOperationException or OperationCanceledException, $"Unexpected exception type: {ex.GetType().FullName}");
        Assert.IsNotType<ObjectDisposedException>(ex);
        await disposeTask.WaitAsync(TimeSpan.FromSeconds(5));
    }

    [Fact]
    public async Task AssistantEventPublisher_PublishAfterFaultedWorker_DoesNotThrowInvalidOperationException()
    {
        var snapshots = new Runtime.Control.State.TurnStateStore();
        await using var publisher = new Runtime.Publications.Dispatching.AssistantEventPublisher(
            new object(),
            snapshots,
            Microsoft.Extensions.Logging.Abstractions.NullLogger.Instance,
            startWorker: true);

        // Simulate publisher faulted state (e.g., worker exited after fault convergence) and verify Publish* calls do not crash control plane.
        System.Reflection.MethodInfo reportFault = typeof(Runtime.Publications.Dispatching.AssistantEventPublisher)
            .GetMethod("ReportFault", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!;
        reportFault.Invoke(publisher, [new InvalidOperationException("Simulated publisher worker fault.")]);
        Assert.True(publisher.IsFaulted);

        publisher.PublishStateChanged(Api.State.AssistantState.Idle, Api.State.AssistantState.Stopped);
        publisher.PublishWakeModeChanged(Api.Events.AssistantWakeMode.Disabled, Api.Events.AssistantWakeMode.WaitingForWakeWord);
        publisher.PublishUserSpoke(new Api.Events.UserSpokeEventArgs { Text = "hi", SpeechDuration = TimeSpan.FromMilliseconds(100) });
        publisher.PublishResponseTextDelta(new Api.Events.ResponseTextDeltaEventArgs { Text = "ok", IsThinking = false });
    }

    private sealed class DelegateMailboxHandler(
        Func<ControlMessage, ControlVerdict> onMessage,
        Action<AssistantFailure>? onFault = null) : IControlMailboxHandler
    {
        public ControlVerdict HandleMessage(ControlMessage message) => onMessage(message);
        public void HandleTerminalFault(AssistantFailure failure) => onFault?.Invoke(failure);
    }
}
