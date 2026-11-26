using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Kernel.Effects;
using VoiceBox.Assistant.Kernel.Signals;
using VoiceBox.Assistant.Modules.BargeIn.Controllers;
using VoiceBox.Assistant.Runtime.Control.Contracts;
using VoiceBox.Assistant.Runtime.Control.Controllers;
using VoiceBox.Assistant.Runtime.Control.Models;
using VoiceBox.Assistant.Runtime.Control.State;
using VoiceBox.Assistant.Runtime.Effects.Execution;
using VoiceBox.Assistant.Runtime.Effects.Handlers;
using VoiceBox.Assistant.Runtime.Lifecycle.Controllers;
using VoiceBox.Assistant.Runtime.Publications.Dispatching;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed partial class VoiceAssistantLifecycleTests
{
    [Fact]
    public void ControlLoopTurnWriter_RejectsOutOfLoopCommits()
    {
        AssistantControlLoopTurnWriter writer = CreateTurnWriter(isControlLoopMutation: static () => false, new RecordingEffectExecutor());

        Assert.Throws<InvalidOperationException>(() => writer.Commit(TurnSignal.InputGateChanged(1, 1, isOpen: false)));
    }

    [Fact]
    public void ControlLoopTurnWriter_ReportsStatefulPublicationSequenceAndUnchangedConversationState()
    {
        var events = new RecordingEffectExecutor();
        AssistantControlLoopTurnWriter writer = CreateTurnWriter(isControlLoopMutation: static () => true, events);

        KernelCommitResult result = writer.Commit(TurnSignal.WakeupObserved(
            operationId: 1,
            fromMode: AssistantWakeMode.Disabled,
            toMode: AssistantWakeMode.WaitingForWakeWord,
            hasWakeup: false,
            keyword: string.Empty,
            score: 0,
            threshold: 0,
            durationMs: 0,
            startTimeMs: 0,
            KernelWakeupTriggerKind.None));

        Assert.True(result.Accepted);
        Assert.False(result.StateChanged);
        Assert.True(result.PublicationSequence > 0);
        Assert.Equal(AssistantWakeMode.WaitingForWakeWord, writer.Snapshot.WakeMode);
    }

    [Fact]
    public void ControlLoopTurnWriter_RejectsAsyncEffectOnControlThread()
    {
        var events = new RecordingEffectExecutor { AsyncInputGate = true };
        AssistantControlLoopTurnWriter writer = CreateTurnWriter(isControlLoopMutation: static () => true, events);

        Assert.Throws<InvalidOperationException>(() => writer.Commit(TurnSignal.InputGateChanged(1, 1, isOpen: false)));
    }

    [Fact]
    public void ControlLoopTurnWriter_ProjectsCommittedStateBeforeCancellationEffects()
    {
        AssistantState projected = AssistantState.Idle;
        AssistantState stateObservedByCancellation = AssistantState.Stopped;
        AssistantState snapshotObservedByCancellation = AssistantState.Stopped;
        AssistantControlLoopTurnWriter? writer = null;
        var effects = new RecordingEffectExecutor
        {
            CancelOperationObserved = () =>
            {
                stateObservedByCancellation = projected;
                snapshotObservedByCancellation = writer!.Snapshot.ConversationState;
            },
        };
        writer = CreateTurnWriter(isControlLoopMutation: static () => true, effects, (_, state) => projected = state);

        Assert.True(writer.Commit(TurnSignal.SpeechStarted(1, 1)).Accepted);
        Assert.Equal(AssistantState.Listening, projected);

        Assert.True(writer.Commit(TurnSignal.CancelRequested(1, 2, "test-cancel")).Accepted);

        Assert.Equal(AssistantState.Idle, stateObservedByCancellation);
        Assert.Equal(AssistantState.Idle, snapshotObservedByCancellation);
        Assert.Equal(AssistantState.Idle, projected);
    }

    [Fact]
    public async Task ClosedEffectSwitch_DispatchesEveryCatalogedEffectOnRuntimeRunner()
    {
        var services = TestServices.Create();
        using VoiceAssistant assistant = services.CreateAssistant();
        object runtime = typeof(VoiceAssistant).GetField("_runtime", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!.GetValue(assistant)!;
        var runner = RuntimeGraphProbe.RequireField<AssistantEffectRunner>(runtime, "_effects");

        await runner.ExecuteAsync(new SetInputGateEffect(1, false));
        await runner.ExecuteAsync(new SetInputGateEffect(1, true));
        await runner.ExecuteAsync(new ClearPlaybackQueueEffect(1));
        await runner.ExecuteAsync(new StopPlaybackEffect(1));
        await runner.ExecuteAsync(new CancelResponseEffect(1));
        await runner.ExecuteAsync(new CancelOperationEffect(1, 2));
        await runner.ExecuteAsync(new CompleteTurnEffect(1));
        await runner.ExecuteAsync(new PublishStateChangedEffect(1, AssistantState.Idle, AssistantState.Listening));
        await runner.ExecuteAsync(new PublishUserSpokeEffect(1, "user", TimeSpan.Zero));
        await runner.ExecuteAsync(new PublishAssistantResponseGeneratedEffect(1, "assistant"));
        await runner.ExecuteAsync(new PublishAssistantRepliedEffect(1, "assistant", TimeSpan.Zero));
        await runner.ExecuteAsync(new PublishBargeInValidationEffect(1, BargeInValidationKind.Heard, null, null));
        await runner.ExecuteAsync(new PublishWakeModeChangedEffect(1, AssistantWakeMode.Disabled, AssistantWakeMode.WaitingForWakeWord));
        await runner.ExecuteAsync(new PublishFaultedEffect(1, new KernelFailure("code", "category", "component", "message")));

        await Assert.ThrowsAsync<ArgumentNullException>(() => runner.ExecuteAsync(null!).AsTask());
    }

    [Fact]
    public void EffectRunner_RequiresCompleteCollaborators()
    {
        Assert.Throws<ArgumentNullException>(() => new AssistantEffectRunner(null!, null!, null!, null!, null!, null!, null!));
    }

    private static AssistantControlLoopTurnWriter CreateTurnWriter(
        Func<bool> isControlLoopMutation,
        RecordingEffectExecutor executor,
        Action<TurnSignal, AssistantState>? projectCommittedState = null)
    {
        var ingress = new AssistantControlIngress();
        var publications = new OrderedPublicationBoundary(new AssistantEventDispatcher(new object(), NullLogger.Instance));
        var publicEvents = new AssistantRuntimePublicEventEffectHandler(
            publications,
            new BargeInDataPlaneController(null, new BargeInDecisionJournal(), ingress, new RuntimeRunScope()),
            new TurnStateProjection());
        executor.PublicEvents = publicEvents;
        // The host is the production latch that proves a caller runs on the single consumer.
        var loopHost = new AssistantControlLoopHost(ingress, TimeProvider.System);
        if (isControlLoopMutation())
            loopHost.BeginMutation("test");
        var writer = new AssistantControlLoopTurnWriter(
            new TurnSnapshotStore(),
            new TurnStateProjection(),
            [new DelegateCommittedTurnObserver(projectCommittedState ?? ((_, _) => { }))],
            publicEvents,
            loopHost,
            benchmarkProbe: null);
        writer.BindEffects(executor);
        return writer;
    }

    private sealed class DelegateCommittedTurnObserver(Action<TurnSignal, AssistantState> observe) : ICommittedTurnObserver
    {
        public void OnTurnCommitted(TurnSignal signal, AssistantState state) => observe(signal, state);
    }

    private sealed class RecordingEffectExecutor : IAssistantEffectExecutor
    {
        public List<string> Calls { get; } = [];
        public AssistantRuntimePublicEventEffectHandler? PublicEvents { get; set; }
        public bool AsyncInputGate { get; set; }
        public Action? CancelOperationObserved { get; set; }

        public ValueTask ExecuteAsync(AssistantEffect effect, CancellationToken cancellationToken = default)
            => effect switch
            {
                SetInputGateEffect => AsyncInputGate ? new ValueTask(Task.FromException(new InvalidCastException("async test effect"))) : Record("SetInputGate"),
                PublishWakeModeChangedEffect value => PublicEvents?.PublishWakeModeChangedAsync(value, cancellationToken) ?? Record("PublishWakeModeChanged"),
                PublishWakeupDetectedEffect value => PublicEvents?.PublishWakeupDetectedAsync(value, cancellationToken) ?? Record("PublishWakeupDetected"),
                PublishStateChangedEffect value => PublicEvents?.PublishStateChangedAsync(value, cancellationToken) ?? Record("PublishStateChanged"),
                PublishBargeInValidationEffect value => PublicEvents?.PublishBargeInValidationAsync(value, cancellationToken) ?? Record("PublishBargeInValidation"),
                PublishFaultedEffect value => PublicEvents?.PublishFaultedAsync(value, cancellationToken) ?? Record("PublishFaulted"),
                CancelOperationEffect => HandleCancelOperation(),
                _ => Record(effect.GetType().Name),
            };

        private ValueTask HandleCancelOperation()
        {
            CancelOperationObserved?.Invoke();
            return Record("CancelOperation");
        }

        private ValueTask Record(string name)
        {
            Calls.Add(name);
            return ValueTask.CompletedTask;
        }
    }
}
