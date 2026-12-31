using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.CoreDomain.State;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class StateStoreTests
{
    [Fact]
    public void InitialSnapshot_BeforeStart_ExposesIdleStateAndDisabledWakeMode()
    {
        // Arrange & Act
        var store = new StateStore();
        AssistantSnapshot snap = store.Current;

        // Assert
        Assert.Equal(LifecyclePhase.Created, snap.Phase);
        Assert.Equal(0L, snap.TurnVersion);
        Assert.Equal(AssistantState.Idle, snap.PublicState);
        Assert.Equal(AssistantWakeMode.Disabled, snap.PublicWakeMode);
        Assert.False(snap.HasFault);
        Assert.Null(snap.EffectiveUserId);
        Assert.Equal(1L, snap.NextTurnOrdinal);
    }

    [Theory]
    [InlineData(nameof(LifecyclePhase.Stopped))]
    [InlineData(nameof(LifecyclePhase.Disposed))]
    public void TryAdvancePhase_WithTerminalPhase_ThrowsArgumentOutOfRangeException(string terminalPhaseName)
    {
        // Arrange
        LifecyclePhase terminalPhase = Enum.Parse<LifecyclePhase>(terminalPhaseName);
        var store = new StateStore();
        store.TryAdvancePhase(LifecyclePhase.Starting, out _, out _);
        store.TryAdvancePhase(LifecyclePhase.Running, out _, out _);

        // Act & Assert
        Assert.Throws<ArgumentOutOfRangeException>(() => store.TryAdvancePhase(terminalPhase, out _, out _));
        Assert.Equal(LifecyclePhase.Running, store.Current.Phase);
    }

    [Theory]
    [InlineData(nameof(LifecyclePhase.Created))]
    [InlineData(nameof(LifecyclePhase.Starting))]
    [InlineData(nameof(LifecyclePhase.Running))]
    [InlineData(nameof(LifecyclePhase.Stopping))]
    public void TryConvergeTerminal_WithNonTerminalPhase_ThrowsArgumentOutOfRangeException(string nonTerminalName)
    {
        // Arrange
        LifecyclePhase nonTerminal = Enum.Parse<LifecyclePhase>(nonTerminalName);
        var store = new StateStore();

        // Act & Assert
        Assert.Throws<ArgumentOutOfRangeException>(() => store.TryConvergeTerminal(nonTerminal, out _, out _));
    }

    [Fact]
    public void TryCommitTurnState_WithStaleTurnVersion_RejectsLostUpdate()
    {
        // Arrange
        var store = new StateStore();
        Assert.True(store.TryAdvancePhase(LifecyclePhase.Starting, out _, out _));
        Assert.True(store.TryAdvancePhase(LifecyclePhase.Running, out _, out AssistantSnapshot baseline));

        TurnState t1 = baseline.ToTurnState();
        Assert.True(TurnStateMachine.TryStartListening(t1, turnId: 1, TurnAuthorizationStatus.NotRequired, out TurnState writer1Next));
        Assert.True(TurnStateMachine.TryWakeModeChanged(t1, AssistantWakeMode.Disabled, AssistantWakeMode.WaitingForWakeWord, out TurnState writer2Next));

        // Act: Writer 1 commits at version 0; Writer 2 attempts stale commit at version 0.
        bool firstCommit = store.TryCommitTurnState(baseline.TurnVersion, writer1Next, out _, out AssistantSnapshot afterFirst);
        bool staleCommit = store.TryCommitTurnState(baseline.TurnVersion, writer2Next, out _, out AssistantSnapshot afterStale);

        // Assert
        Assert.True(firstCommit);
        Assert.False(staleCommit);
        Assert.Equal(1L, afterFirst.TurnVersion);
        Assert.Equal(AssistantState.Listening, afterStale.ConversationState);
        Assert.Equal(AssistantWakeMode.Disabled, afterStale.WakeMode);
    }

    [Fact]
    public void RecordFault_AfterStopped_NeverRevertsMonotonicLifecyclePhaseOrPublicState()
    {
        // Arrange
        var store = new StateStore();
        Assert.True(store.TryAdvancePhase(LifecyclePhase.Starting, out _, out _));
        Assert.True(store.TryAdvancePhase(LifecyclePhase.Running, out _, out _));
        Assert.True(store.TryConvergeTerminal(LifecyclePhase.Stopped, out _, out AssistantSnapshot stopped));
        Assert.Equal(AssistantState.Stopped, stopped.PublicState);

        // Act
        var firstFault = new AssistantFailure("VBX-CTRL-006", "Dtd", "RenderReference", "dtd-fault");
        var secondFault = new AssistantFailure("VBX-CTRL-021", "Events", "EventPublisher", "second-fault");
        bool recordedFirst = store.TryRecordFault(firstFault, out AssistantSnapshot afterFirst);
        bool recordedSecond = store.TryRecordFault(secondFault, out AssistantSnapshot afterSecond);
        bool regressedPhase = store.TryAdvancePhase(LifecyclePhase.Running, out _, out _);

        // Assert
        Assert.True(recordedFirst);
        Assert.False(recordedSecond);
        Assert.False(regressedPhase);
        Assert.Equal(LifecyclePhase.Stopped, afterFirst.Phase);
        Assert.Equal(AssistantState.Stopped, afterFirst.PublicState);
        Assert.Equal(firstFault, afterSecond.Fault);
        Assert.Equal(AssistantState.Stopped, store.Current.PublicState);
    }

    [Fact]
    public void TryConvergeTerminal_AfterActiveTurnAndWakeMode_AtomicallyClearsUserFocusAndWakeModeWhileKeepingStickyFault()
    {
        // Arrange
        var store = new StateStore();
        Assert.True(store.TryAdvancePhase(LifecyclePhase.Starting, out _, out _));
        Assert.True(store.TryAdvancePhase(LifecyclePhase.Running, out _, out AssistantSnapshot runningBase));

        TurnState state = runningBase.ToTurnState();
        Assert.True(TurnStateMachine.TryWakeModeChanged(state, AssistantWakeMode.Disabled, AssistantWakeMode.ContinuousConversation, out state));
        Assert.True(TurnStateMachine.TryStartListening(
            state,
            turnId: 1,
            TurnAuthorizationStatus.Authorized,
            out state,
            activeUserId: "alice",
            authSource: TurnUserAuthSource.WakeupVoiceprint));
        Assert.True(store.TryCommitTurnState(runningBase.TurnVersion, state, out _, out AssistantSnapshot runningSnap));
        Assert.Equal(AssistantWakeMode.ContinuousConversation, runningSnap.PublicWakeMode);
        Assert.Equal("alice", runningSnap.EffectiveUserId);
        Assert.True(store.IsCurrentTurn(1));

        var fault = new AssistantFailure("VBX-CTRL-001", "Control", "ControlLoop", "overflow");
        Assert.True(store.TryRecordFault(fault, out _));

        // Act
        Assert.True(store.TryConvergeTerminal(LifecyclePhase.Stopped, out AssistantSnapshot prev, out AssistantSnapshot terminal));
        bool lateTurnCommit = store.TryCommitTurnState(terminal.TurnVersion, state, out _, out _);

        // Assert
        Assert.Equal(LifecyclePhase.Running, prev.Phase);
        Assert.Equal(LifecyclePhase.Stopped, terminal.Phase);
        Assert.Equal(AssistantState.Stopped, terminal.PublicState);
        Assert.Equal(AssistantWakeMode.Disabled, terminal.PublicWakeMode);
        Assert.Null(terminal.ActiveTurn.ActiveUserId);
        Assert.Null(terminal.SessionFocusUserId);
        Assert.Null(terminal.EffectiveUserId);
        Assert.Equal(0L, terminal.ActiveTurn.TurnId);
        Assert.Equal(2L, terminal.NextTurnOrdinal);
        Assert.Equal(fault, terminal.Fault);
        Assert.False(store.IsCurrentTurn(1));
        Assert.False(lateTurnCommit);
    }

    [Fact]
    public async Task ConcurrentFaultAndTerminalConvergence_PreservesStickyFaultAndMonotonicDisposedPhase()
    {
        // Arrange
        var store = new StateStore();
        store.TryAdvancePhase(LifecyclePhase.Starting, out _, out _);
        store.TryAdvancePhase(LifecyclePhase.Running, out _, out _);

        // Act
        Task[] writers = Enumerable.Range(0, 16)
            .Select(i => Task.Run(() =>
            {
                if (i % 3 == 0)
                    store.TryRecordFault(new AssistantFailure($"VBX-{i}", "Test", "Stress", "fault"), out _);
                else if (i % 3 == 1)
                    store.TryAdvancePhase(LifecyclePhase.Stopping, out _, out _);
                else
                    store.TryConvergeTerminal(LifecyclePhase.Stopped, out _, out _);
            }))
            .ToArray();
        await Task.WhenAll(writers);
        store.TryConvergeTerminal(LifecyclePhase.Disposed, out _, out AssistantSnapshot finalSnap);

        // Assert
        Assert.Equal(LifecyclePhase.Disposed, finalSnap.Phase);
        Assert.Equal(AssistantState.Stopped, finalSnap.PublicState);
        Assert.Equal(AssistantWakeMode.Disabled, finalSnap.PublicWakeMode);
        Assert.True(finalSnap.HasFault);
        Assert.Null(finalSnap.EffectiveUserId);
    }
}
