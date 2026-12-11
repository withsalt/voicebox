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
        mailbox.Bind(new DelegateMailboxHandler(_ => ValueTask.FromResult(ControlVerdict.Rejected), f => faultReceived.TrySetResult(f)));
        mailbox.EnsureStarted();

        AssistantFailure fault = await faultReceived.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.Equal("VBX-CTRL-001", fault.Code);
        Assert.True(mailbox.HasSettledAllInterruptionAdmissions);
    }

    [Fact]
    public async Task ControlMailbox_StopBarrier_ConcurrentCompletionsReturnRejectedWithoutFaultOrSlotLeak()
    {
        using var mailbox = new ControlMailbox();
        var handlerGate = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        int faultCount = 0;

        mailbox.Bind(new DelegateMailboxHandler(
            async message =>
            {
                if (message.TurnId == 1)
                    await handlerGate.Task.ConfigureAwait(false);
                return new ControlVerdict(Accepted: true, StateChanged: false, PublicationSequence: message.TurnId);
            },
            _ => Interlocked.Increment(ref faultCount)));
        mailbox.EnsureStarted();

        ValueTask<ControlVerdict> first = mailbox.EnqueueAsync(ControlMessage.ResponseGenerated(1, 1, "first"));
        await Task.Delay(20);

        Task stopTask = mailbox.EnqueueCommandAsync(RuntimeCommandKind.Stop);

        Task<ControlVerdict>[] racers = Enumerable.Range(2, 20)
            .Select(i => mailbox.EnqueueAsync(ControlMessage.ResponseGenerated(i, i, "after-stop")).AsTask())
            .ToArray();

        handlerGate.TrySetResult(true);
        ControlVerdict firstVerdict = await first.AsTask().WaitAsync(TimeSpan.FromSeconds(5));
        await stopTask.WaitAsync(TimeSpan.FromSeconds(5));
        ControlVerdict[] postStopVerdicts = await Task.WhenAll(racers).WaitAsync(TimeSpan.FromSeconds(5));

        Assert.True(firstVerdict.Accepted);
        Assert.Equal(1, firstVerdict.PublicationSequence);
        Assert.All(postStopVerdicts, static v => Assert.False(v.Accepted));
        Assert.Equal(0, faultCount);
        Assert.False(mailbox.HasTerminalFault);
        Assert.Equal(ControlMailbox.CompletionCapacity, mailbox.AvailableCompletionSlots);
    }

    [Fact]
    public async Task ControlMailbox_TerminalFault_ConvergesAfterInFlightMessageCommit()
    {
        using var mailbox = new ControlMailbox();
        var log = new List<string>();
        var inHandler = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        var releaseHandler = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        var faultHandled = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);

        mailbox.Bind(new DelegateMailboxHandler(
            async message =>
            {
                inHandler.TrySetResult(true);
                await releaseHandler.Task.ConfigureAwait(false);
                log.Add($"committed:{message.TurnId}");
                return new ControlVerdict(Accepted: true, StateChanged: true, PublicationSequence: 42);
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
        releaseHandler.TrySetResult(true);

        ControlVerdict verdict = await inFlight.AsTask().WaitAsync(TimeSpan.FromSeconds(5));
        await faultHandled.Task.WaitAsync(TimeSpan.FromSeconds(5));

        Assert.True(verdict.Accepted);
        Assert.Equal(42, verdict.PublicationSequence);
        Assert.Equal(["committed:7", "fault:VBX-CTRL-099"], log);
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
            return ValueTask.FromResult(ControlVerdict.Rejected);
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

        Assert.Equal(0, events.PublisherThreadId);
        harness.Assistant.Dispose();
        Assert.Equal(0, events.PublisherThreadId);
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
    public void TurnSlots_TryAttachResponseCts_NeverOverwritesNewerTurnsSlotOrPreRoll()
    {
        using var slots = new TurnSlots();
        var store = new Runtime.Control.State.TurnStateStore();
        // Store still reflects Turn 1 while BargeInTurnFlow has begun Turn 2 with pre-roll.
        store.Publish(Kernel.Models.TurnState.Initial with { ConversationState = Api.State.AssistantState.Speaking, TurnId = 1, NextTurnOrdinal = 2 });
        slots.BeginTurn(turnId: 2, isPlaybackBargeIn: true, initialPreRoll: [[0.25f, 0.5f]]);

        using var lateTurn1Cts = new CancellationTokenSource();
        Assert.False(slots.TryAttachResponseCts(turnId: 1, lateTurn1Cts, store));

        // Turn 2's initial pre-roll must remain completely intact!
        Assert.True(slots.TryTakeInitialPreRoll(turnId: 2, out List<float[]> preRoll));
        Assert.Single(preRoll);
        Assert.Equal(0.25f, preRoll[0][0]);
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

    private sealed class DelegateMailboxHandler(Func<ControlMessage, ValueTask<ControlVerdict>> onMessage, Action<AssistantFailure>? onFault = null) : IControlMailboxHandler
    {
        public ValueTask<ControlVerdict> HandleMessageAsync(ControlMessage message, CancellationToken cancellationToken) => onMessage(message);
        public void HandleTerminalFault(AssistantFailure failure) => onFault?.Invoke(failure);
    }
}
