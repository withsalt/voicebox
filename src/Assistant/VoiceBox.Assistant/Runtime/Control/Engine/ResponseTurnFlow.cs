using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.Kernel;
using VoiceBox.Assistant.Kernel.Models;
using VoiceBox.Assistant.Modules.Response.Controllers;
using VoiceBox.Assistant.Modules.Response.Models;
using VoiceBox.Assistant.Modules.Wakeup.Models;
using VoiceBox.Assistant.Runtime.Control.Models;

namespace VoiceBox.Assistant.Runtime.Control.Engine;

/// <summary>
/// Owns response execution scheduling, background response turn admission, Thinking -> Speaking
/// transition (EO-08) with dynamic speaker-conditioned DTD binding, ResponseGenerated (EO-18),
/// PlaybackCompleted (Bug #4 fix), and clean shutdown/cancellation handling (Bug #9c fix).
/// </summary>
internal sealed class ResponseTurnFlow(TurnEngineDependencies deps, TurnEngine engine)
{
    public void StartResponse(long turnId, string userId, string text, ConversationTurnTriggerKind triggerKind = ConversationTurnTriggerKind.Normal)
    {
        long operationId = deps.Mailbox.NextOperationId();
        deps.Tasks.Schedule("response.generate", turnId, () => RunResponseCoreAsync(turnId, operationId, userId, text, triggerKind));
    }

    public ControlVerdict HandleBackgroundResponseStarted(long turnId, string? userId, bool requireOwnerFocus)
    {
        TurnState current = engine.CurrentState;
        string effectiveUserId = userId ?? deps.UserSlots.DefaultUserId;
        if (!TurnStateMachine.TryStartBackgroundResponse(current, turnId, out TurnState thinking, effectiveUserId, requireOwnerFocus))
            return ControlVerdict.Rejected;

        deps.Candidates.Clear();
        deps.SpeakerGate.Reset();
        engine.ClearCandidateAuthorizationState();
        if (deps.NearEnd is null)
            deps.Gate.Close();
        deps.Slots.BeginTurn(turnId);
        // Background playback never alters SessionFocusUserId; commit state and publish StateChanged only.
        _ = engine.CommitStateAndPublish(thinking);
        return new ControlVerdict(Accepted: true, StateChanged: true);
    }

    public ControlVerdict HandleResponseSpeakableStarted(long turnId)
    {
        TurnState current = engine.CurrentState;
        if (!TurnStateMachine.TryPlaybackStarted(current, turnId, out TurnState speaking, out bool stateChanged))
            return ControlVerdict.Rejected;

        // Bind active speaking turn's user into speaker_conditioned_dtd before entering Speaking.
        if (stateChanged)
        {
            deps.BargeInDataPlane.SetActiveSpeakerConditioning(current.ActiveUserId);
            // Bug #8 fix: discard any Thinking-state VAD candidate when entering Speaking so it cannot bypass DTD.
            deps.Candidates.Clear();
            deps.SpeakerGate.Reset();
            _ = engine.CommitStateAndPublish(speaking);
        }
        else if (!ReferenceEquals(speaking, engine.CurrentState))
        {
            engine.CommitStateOnly(speaking);
        }

        return new ControlVerdict(Accepted: true, StateChanged: stateChanged);
    }

    public ControlVerdict HandleResponseGenerated(long turnId, string text)
    {
        TurnState current = engine.CurrentState;
        if (!TurnStateMachine.TryRecordResponseGenerated(current, turnId, out TurnState updated))
            return ControlVerdict.Rejected;

        // Refresh continuous-conversation activity for non-spoken replies completing in Thinking.
        engine.CommitStateOnly(updated, notifyWakeupActivity: current.ConversationState == AssistantState.Thinking);
        deps.Events.PublishAssistantResponseGenerated(new AssistantResponseGeneratedEventArgs
        {
            Text = text,
            Speaker = deps.UserSlots.ResolveSpeakerInfo(current.ActiveUserId),
        });
        return new ControlVerdict(Accepted: true, StateChanged: false);
    }

    public ControlVerdict HandlePlaybackCompleted(long turnId, string text, TimeSpan elapsed)
    {
        TurnState current = engine.CurrentState;
        if (!TurnStateMachine.TryPlaybackCompleted(current, turnId, out TurnState idle))
            return ControlVerdict.Rejected;

        bool wasBackgroundTurn = current.AuthSource == TurnUserAuthSource.BackgroundOwner;
        AssistantSpeakerInfo speaker = deps.UserSlots.ResolveSpeakerInfo(current.ActiveUserId);
        // Bug #4 fix + EO-11: commit Idle and reopen turn resources before publishing AssistantReplied,
        // StateChanged(Speaking -> Idle), and any trailing WakeModeChanged.
        engine.CommitStateOnly(idle, notifyWakeupActivity: !wasBackgroundTurn);
        WakeupTimeoutDecision wakeDecision = engine.CompleteTurnState(
            turnId,
            endConversationRequested: false,
            wasActiveTurn: true,
            suppressBackgroundDrain: wasBackgroundTurn);
        deps.Events.PublishAssistantReplied(new AssistantReplyEventArgs
        {
            Text = text,
            Elapsed = elapsed,
            Speaker = speaker,
        });
        deps.Events.PublishStateChanged(AssistantState.Speaking, AssistantState.Idle);
        engine.PublishTurnCompletionWakeMode(wakeDecision);
        return new ControlVerdict(Accepted: true, StateChanged: true);
    }

    public ControlVerdict HandleResponseTerminated(long turnId, bool isFailure)
    {
        TurnState current = engine.CurrentState;
        AssistantState previousState = current.ConversationState;
        bool wasActive = false;
        if (TurnStateMachine.TryReturnToIdle(current, turnId, out TurnState idle))
        {
            wasActive = true;
            bool wasBackgroundTurn = current.AuthSource == TurnUserAuthSource.BackgroundOwner;
            if (!isFailure)
                deps.Responses.Cancel(turnId);
            deps.Candidates.Clear();
            deps.SpeakerGate.Reset();
            engine.CommitStateOnly(idle);
            engine.CompleteTurnAndPublishIdle(
                turnId,
                previousState,
                endConversationRequested: false,
                wasActiveTurn: true,
                suppressBackgroundDrain: wasBackgroundTurn);
        }

        return new ControlVerdict(Accepted: true, StateChanged: wasActive);
    }

    public ControlVerdict HandleTurnCompleted(long turnId, bool endConversationRequested)
    {
        TurnState current = engine.CurrentState;
        AssistantState previousState = current.ConversationState;
        bool wasActive = false;
        if (current.TurnId == turnId && current.ConversationState != AssistantState.Idle)
        {
            if (TurnStateMachine.TryReturnToIdle(current, turnId, out TurnState idle))
            {
                wasActive = true;
                deps.Candidates.Clear();
                deps.SpeakerGate.Reset();
                engine.CommitStateOnly(idle);
            }
        }

        bool wasBackgroundTurn = current.AuthSource == TurnUserAuthSource.BackgroundOwner;
        if (wasActive)
            engine.CompleteTurnAndPublishIdle(turnId, previousState, endConversationRequested, wasActiveTurn: true, suppressBackgroundDrain: wasBackgroundTurn);
        else if (current.TurnId == turnId && current.ConversationState == AssistantState.Idle)
            engine.CompleteTurn(turnId, endConversationRequested, wasActiveTurn: false, suppressBackgroundDrain: wasBackgroundTurn);
        else
            deps.Slots.RetireTurn(turnId);

        return new ControlVerdict(Accepted: true, StateChanged: wasActive);
    }

    private async Task RunResponseCoreAsync(long turnId, long operationId, string userId, string text, ConversationTurnTriggerKind triggerKind)
    {
        bool endConversationRequested = false;
        bool operationAdmitted = true;
        try
        {
            bool canEndContinuous = deps.Options.ContinuousConversationEnabled && deps.Wakeup?.Mode == AssistantWakeMode.ContinuousConversation;
            ResponseTurnResult result = await deps.Responses.RunRecognizedTextTurnAsync(
                turnId,
                userId,
                text,
                CancellationToken.None,
                operationId,
                canEndContinuous,
                runtimeCancellationToken: deps.Lifecycle.Token,
                audio: deps.Slots.TakeRecognitionAudio(turnId),
                triggerKind: triggerKind).ConfigureAwait(false);
            endConversationRequested = result.EndConversationRequested;
        }
        catch (ResponseCoordinator.ResponseOperationAdmissionRejectedException)
        {
            operationAdmitted = false;
        }
        catch (OperationCanceledException)
        {
            deps.Logger.LogDebug("Response operation cancelled: turnId={TurnId}, user={UserId}.", turnId, userId);
        }
        catch (Exception exception)
        {
            deps.Logger.LogError(exception, "Response operation failed: turnId={TurnId}, user={UserId}.", turnId, userId);
        }
        finally
        {
            if (operationAdmitted)
            {
                try
                {
                    // Bug #9c fix: catch both OperationCanceledException and InvalidOperationException during shutdown.
                    _ = await deps.Mailbox.EnqueueAsync(ControlMessage.TurnCompleted(turnId, endConversationRequested), CancellationToken.None).ConfigureAwait(false);
                }
                catch (OperationCanceledException) when (deps.Lifecycle.IsStopping || deps.Mailbox.HasTerminalFault)
                {
                }
                catch (InvalidOperationException) when (deps.Lifecycle.IsStopping || deps.Mailbox.HasTerminalFault)
                {
                }
            }
        }
    }
}
