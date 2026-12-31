using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.CoreDomain.State;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class TurnStateMachineTests
{
    [Fact]
    public void TryAcceptPlaybackBargeIn_DuringSpeaking_TransitionsAtomicallyAndRejectsStaleTurnEvents()
    {
        // Arrange
        TurnState state = TurnState.Initial;
        Assert.True(TurnStateMachine.TryStartListening(state, turnId: 1, TurnAuthorizationStatus.NotRequired, out state));
        Assert.True(TurnStateMachine.TryRecognitionReady(state, turnId: 1, out state));
        Assert.True(TurnStateMachine.TryRecognitionCompleted(state, turnId: 1, out state));
        Assert.True(TurnStateMachine.TryPlaybackStarted(state, turnId: 1, out state, out bool stateChanged));
        Assert.True(stateChanged);
        Assert.Equal(AssistantState.Speaking, state.ConversationState);

        // Act
        bool accepted = TurnStateMachine.TryAcceptPlaybackBargeIn(state, ownerTurnId: 1, newTurnId: 2, out TurnState listening);

        // Assert
        Assert.True(accepted);
        Assert.Equal(AssistantState.Listening, listening.ConversationState);
        Assert.Equal(2L, listening.TurnId);
        Assert.Equal(3L, listening.NextTurnOrdinal);
        Assert.True(listening.IsPlaybackBargeIn);
        Assert.Equal(TurnOnceFlags.None, listening.CompletedFlags);

        Assert.False(TurnStateMachine.TryPlaybackCompleted(listening, turnId: 1, out _));
        Assert.False(TurnStateMachine.TryRecordResponseGenerated(listening, turnId: 1, out _));
        Assert.False(TurnStateMachine.TryReturnToIdle(listening, turnId: 1, out _));
    }

    [Fact]
    public void TryRecordResponseGeneratedAndTryPlaybackCompleted_EnforceOnceOnlySemanticsAndIdempotentPlaybackStarted()
    {
        // Arrange
        TurnState state = TurnState.Initial;
        Assert.True(TurnStateMachine.TryStartListening(state, turnId: 1, TurnAuthorizationStatus.NotRequired, out state));
        Assert.True(TurnStateMachine.TryRecognitionReady(state, turnId: 1, out state));
        Assert.False(TurnStateMachine.TryRecognitionReady(state, turnId: 1, out _));
        Assert.True(TurnStateMachine.TryRecognitionCompleted(state, turnId: 1, out state));

        // Act & Assert: ResponseGenerated accepted once in Thinking, rejected on duplicate.
        Assert.True(TurnStateMachine.TryRecordResponseGenerated(state, turnId: 1, out state));
        Assert.True(state.CompletedFlags.HasFlag(TurnOnceFlags.ResponseGenerated));
        Assert.False(TurnStateMachine.TryRecordResponseGenerated(state, turnId: 1, out _));

        // PlaybackStarted transitions Thinking -> Speaking once, second call stays true with stateChanged=false and same reference.
        Assert.True(TurnStateMachine.TryPlaybackStarted(state, turnId: 1, out TurnState speaking, out bool firstChanged));
        Assert.True(firstChanged);
        Assert.Equal(AssistantState.Speaking, speaking.ConversationState);
        Assert.True(TurnStateMachine.TryPlaybackStarted(speaking, turnId: 1, out TurnState speakingAgain, out bool secondChanged));
        Assert.False(secondChanged);
        Assert.Same(speaking, speakingAgain);

        // ResponseGenerated still rejected in Speaking; PlaybackCompleted succeeds once then rejects duplicate.
        Assert.False(TurnStateMachine.TryRecordResponseGenerated(speaking, turnId: 1, out _));
        Assert.True(TurnStateMachine.TryPlaybackCompleted(speaking, turnId: 1, out TurnState idle));
        Assert.Equal(AssistantState.Idle, idle.ConversationState);
        Assert.True(idle.CompletedFlags.HasFlag(TurnOnceFlags.ResponsePlayed | TurnOnceFlags.TurnCompleted));
        Assert.False(TurnStateMachine.TryPlaybackCompleted(idle, turnId: 1, out _));
        Assert.False(TurnStateMachine.TryReturnToIdle(idle, turnId: 1, out _));
    }

    [Fact]
    public void TryResolveSingleTalkAuthorization_Authorized_UnlocksPreviewAndRecognitionCompleted()
    {
        // Arrange
        TurnState state = TurnState.Initial;
        Assert.True(TurnStateMachine.TryStartListening(state, turnId: 1, TurnAuthorizationStatus.PendingSpeaker, out state));
        Assert.False(state.AllowsSpeakingPreview(1));
        Assert.False(TurnStateMachine.TryRecognitionCompleted(state, turnId: 1, out _));

        // Act
        bool resolved = TurnStateMachine.TryResolveSingleTalkAuthorization(
            state,
            turnId: 1,
            TurnAuthorizationStatus.Authorized,
            out state,
            matchedUserId: "alice");

        // Assert
        Assert.True(resolved);
        Assert.True(state.AllowsSpeakingPreview(1));
        Assert.Equal("alice", state.ActiveUserId);
        Assert.Equal("alice", state.SessionFocusUserId);
        Assert.Equal(TurnUserAuthSource.SingleTalkVoiceprint, state.AuthSource);

        Assert.True(TurnStateMachine.TryRecognitionCompleted(state, turnId: 1, out TurnState thinking));
        Assert.Equal(AssistantState.Thinking, thinking.ConversationState);
        Assert.True(thinking.CompletedFlags.HasFlag(TurnOnceFlags.RecognitionCompleted));
    }

    [Theory]
    [InlineData(nameof(TurnAuthorizationStatus.DeniedMismatch))]
    [InlineData(nameof(TurnAuthorizationStatus.DeniedInsufficientEvidence))]
    [InlineData(nameof(TurnAuthorizationStatus.DeniedUnavailable))]
    public void TryResolveSingleTalkAuthorization_DeniedVariants_ClearActiveUserAndPreserveSessionFocus(string deniedStatusName)
    {
        // Arrange
        TurnAuthorizationStatus deniedStatus = Enum.Parse<TurnAuthorizationStatus>(deniedStatusName);
        TurnState state = TurnState.Initial with { SessionFocusUserId = "alice" };
        Assert.True(TurnStateMachine.TryStartListening(state, turnId: 1, TurnAuthorizationStatus.PendingSpeaker, out state));

        // Act
        bool resolved = TurnStateMachine.TryResolveSingleTalkAuthorization(state, turnId: 1, deniedStatus, out TurnState denied);

        // Assert
        Assert.True(resolved);
        Assert.True(denied.IsAuthorizationDenied);
        Assert.Null(denied.ActiveUserId);
        Assert.Equal("alice", denied.SessionFocusUserId);
        Assert.False(TurnStateMachine.TryRecognitionCompleted(denied, turnId: 1, out _));
        Assert.True(TurnStateMachine.TryReturnToIdle(denied, turnId: 1, out TurnState idle));
        Assert.Equal(AssistantState.Idle, idle.ConversationState);
        Assert.Equal("alice", idle.SessionFocusUserId);
    }

    [Fact]
    public void TryWakeModeChanged_CasOverload_EnforcesExpectedFromModeAndFocusClear()
    {
        // Arrange
        TurnState state = TurnState.Initial;

        // Act & Assert: CAS overload rejects no-op and accepts valid transitions.
        Assert.False(TurnStateMachine.TryWakeModeChanged(state, AssistantWakeMode.Disabled, AssistantWakeMode.Disabled, out _));
        Assert.True(TurnStateMachine.TryWakeModeChanged(state, AssistantWakeMode.Disabled, AssistantWakeMode.WaitingForWakeWord, out state));
        Assert.True(TurnStateMachine.TryWakeModeChanged(state, AssistantWakeMode.WaitingForWakeWord, AssistantWakeMode.ContinuousConversation, out state));
        Assert.True(TurnStateMachine.TrySetSessionFocus(state, "alice", out state));
        Assert.False(TurnStateMachine.TrySetSessionFocus(state, "alice", out _));

        // CAS overload rejects mismatched expectedFromMode and succeeds with clearSessionFocus.
        bool staleOk = TurnStateMachine.TryWakeModeChanged(state, AssistantWakeMode.Disabled, AssistantWakeMode.WaitingForWakeWord, out TurnState unchanged);
        bool validOk = TurnStateMachine.TryWakeModeChanged(
            state,
            AssistantWakeMode.ContinuousConversation,
            AssistantWakeMode.WaitingForWakeWord,
            out TurnState exited,
            clearSessionFocus: true);

        Assert.False(staleOk);
        Assert.Same(state, unchanged);
        Assert.True(validOk);
        Assert.Equal(AssistantWakeMode.WaitingForWakeWord, exited.WakeMode);
        Assert.Null(exited.SessionFocusUserId);
    }

    [Fact]
    public void TryStartBackgroundResponse_EnforcesOwnerFocusWhenRequiredAndNeverHijacksSessionFocus()
    {
        // Arrange
        TurnState continuousAlice = TurnState.Initial with
        {
            WakeMode = AssistantWakeMode.ContinuousConversation,
            SessionFocusUserId = "alice",
        };
        TurnState waitingAlice = continuousAlice with { WakeMode = AssistantWakeMode.WaitingForWakeWord };

        // Act & Assert
        Assert.False(TurnStateMachine.TryStartBackgroundResponse(continuousAlice, turnId: 1, out _, userId: "bob", requireOwnerFocus: true));
        Assert.False(TurnStateMachine.TryStartBackgroundResponse(waitingAlice, turnId: 1, out _, userId: "alice", requireOwnerFocus: true));
        Assert.True(TurnStateMachine.TryStartBackgroundResponse(continuousAlice, turnId: 1, out TurnState ownerBg, userId: "alice", requireOwnerFocus: true));
        Assert.Equal(AssistantState.Thinking, ownerBg.ConversationState);
        Assert.Equal("alice", ownerBg.ActiveUserId);

        Assert.True(TurnStateMachine.TryStartBackgroundResponse(continuousAlice, turnId: 1, out TurnState publicBg, userId: "bob", requireOwnerFocus: false));
        Assert.Equal(AssistantState.Thinking, publicBg.ConversationState);
        Assert.Equal("bob", publicBg.ActiveUserId);
        Assert.Equal(TurnUserAuthSource.BackgroundOwner, publicBg.AuthSource);
        Assert.Equal("alice", publicBg.SessionFocusUserId);
    }

    [Fact]
    public void TryStartWakeupKeywordTurnAndInterrupt_EnforceWakeModeOrdinalAndActivePlaybackFlag()
    {
        // Arrange: Must reject when not in ContinuousConversation or with stale turnId.
        Assert.False(TurnStateMachine.TryStartWakeupKeywordTurn(TurnState.Initial, turnId: 1, out _));
        TurnState waiting = TurnState.Initial with { WakeMode = AssistantWakeMode.WaitingForWakeWord };
        Assert.False(TurnStateMachine.TryStartWakeupKeywordTurn(waiting, turnId: 1, out _));

        TurnState state = TurnState.Initial with { WakeMode = AssistantWakeMode.ContinuousConversation };
        Assert.False(TurnStateMachine.TryStartWakeupKeywordTurn(state, turnId: 2, out _));

        // Act: Pure wakeup keyword turn jumps Idle -> Thinking with RecognitionCompleted already set.
        Assert.True(TurnStateMachine.TryStartWakeupKeywordTurn(
            state,
            turnId: 1,
            out state,
            activeUserId: "alice",
            authSource: TurnUserAuthSource.WakeupVoiceprint));
        Assert.Equal(AssistantState.Thinking, state.ConversationState);
        Assert.True(state.CompletedFlags.HasFlag(TurnOnceFlags.RecognitionCompleted));
        Assert.Equal("alice", state.SessionFocusUserId);
        Assert.False(TurnStateMachine.TryStartWakeupKeywordTurn(state, turnId: 2, out _));

        // Interrupt Thinking with wakeup -> returns Idle, advances NextTurnOrdinal by 1, reports hadActivePlayback=true.
        Assert.True(TurnStateMachine.TryWakeupInterrupt(state, interruptedTurnId: 1, nextTurnId: 2, out TurnState interrupted, out bool hadActivePlayback));
        Assert.True(hadActivePlayback);
        Assert.Equal(AssistantState.Idle, interrupted.ConversationState);
        Assert.Equal(1L, interrupted.TurnId);
        Assert.Equal(3L, interrupted.NextTurnOrdinal);
        Assert.Null(interrupted.ActiveUserId);
    }

    [Fact]
    public void TryInterruptThinking_DuringThinking_TransitionsDirectlyToListening()
    {
        // Arrange
        TurnState state = TurnState.Initial;
        Assert.True(TurnStateMachine.TryStartListening(state, turnId: 1, TurnAuthorizationStatus.NotRequired, out state));
        Assert.True(TurnStateMachine.TryRecognitionCompleted(state, turnId: 1, out state));

        // Act
        bool interrupted = TurnStateMachine.TryInterruptThinking(
            state,
            ownerTurnId: 1,
            newTurnId: 2,
            out TurnState next,
            activeUserId: "bob",
            authSource: TurnUserAuthSource.WakeupVoiceprint);

        // Assert
        Assert.True(interrupted);
        Assert.Equal(AssistantState.Listening, next.ConversationState);
        Assert.Equal(2L, next.TurnId);
        Assert.Equal(3L, next.NextTurnOrdinal);
        Assert.Equal("bob", next.ActiveUserId);
        Assert.Equal("bob", next.SessionFocusUserId);
        Assert.False(next.IsPlaybackBargeIn);
        Assert.False(TurnStateMachine.TryInterruptThinking(next, ownerTurnId: 2, newTurnId: 3, out _));
    }
}
