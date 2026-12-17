using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Kernel;
using VoiceBox.Assistant.Kernel.Models;
using VoiceBox.Assistant.Modules.Response.Controllers;
using VoiceBox.Assistant.Modules.Response.Models;
using VoiceBox.Assistant.Modules.Wakeup.Models;
using VoiceBox.Assistant.Runtime.Control.Models;

namespace VoiceBox.Assistant.Runtime.Control.Engine;

/// <summary>
/// Owns response execution scheduling, background response turn admission, Thinking -> Speaking
/// transition (EO-08), ResponseGenerated (EO-18), PlaybackCompleted (Bug #4 fix), and clean
/// shutdown/cancellation handling (Bug #9c fix).
/// </summary>
internal sealed class ResponseTurnFlow(TurnEngineDependencies deps, TurnEngine engine)
{
    public void StartResponse(long turnId, string text)
    {
        long operationId = deps.Mailbox.NextOperationId();
        deps.Tasks.Schedule("response.generate", turnId, () => RunResponseCoreAsync(turnId, operationId, text));
    }

    public ControlVerdict HandleBackgroundResponseStarted(long turnId)
    {
        if (!TurnStateMachine.TryStartBackgroundResponse(engine.CurrentState, turnId, out TurnState thinking))
            return ControlVerdict.Rejected;

        deps.Candidates.Clear();
        deps.SpeakerGate.Reset();
        engine.ClearCandidateAuthorizationState();
        if (deps.NearEnd is null)
            deps.Gate.Close();
        deps.Slots.BeginTurn(turnId);
        _ = engine.CommitStateAndPublish(thinking);
        return new ControlVerdict(Accepted: true, StateChanged: true);
    }

    public ControlVerdict HandleResponseSpeakableStarted(long turnId)
    {
        if (!TurnStateMachine.TryPlaybackStarted(engine.CurrentState, turnId, out TurnState speaking, out bool stateChanged))
            return ControlVerdict.Rejected;

        // Bug #8 fix: discard any Thinking-state VAD candidate when entering Speaking so it cannot bypass DTD.
        if (stateChanged)
        {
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
        });
        return new ControlVerdict(Accepted: true, StateChanged: false);
    }

    public ControlVerdict HandlePlaybackCompleted(long turnId, string text, TimeSpan elapsed)
    {
        if (!TurnStateMachine.TryPlaybackCompleted(engine.CurrentState, turnId, out TurnState idle))
            return ControlVerdict.Rejected;

        // Bug #4 fix + EO-11: commit Idle and reopen turn resources before publishing AssistantReplied,
        // StateChanged(Speaking -> Idle), and any trailing WakeModeChanged.
        engine.CommitStateOnly(idle, notifyWakeupActivity: true);
        WakeupTimeoutDecision wakeDecision = engine.CompleteTurnState(turnId, endConversationRequested: false, wasActiveTurn: true);
        deps.Events.PublishAssistantReplied(new AssistantReplyEventArgs
        {
            Text = text,
            Elapsed = elapsed,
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
            if (!isFailure)
                deps.Responses.Cancel(turnId);
            deps.Candidates.Clear();
            deps.SpeakerGate.Reset();
            engine.CommitStateOnly(idle);
            engine.CompleteTurnAndPublishIdle(turnId, previousState, endConversationRequested: false, wasActiveTurn: true);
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

        if (wasActive)
            engine.CompleteTurnAndPublishIdle(turnId, previousState, endConversationRequested, wasActiveTurn: true);
        else if (current.TurnId == turnId && current.ConversationState == AssistantState.Idle)
            engine.CompleteTurn(turnId, endConversationRequested, wasActiveTurn: false);
        else
            deps.Slots.RetireTurn(turnId);

        return new ControlVerdict(Accepted: true, StateChanged: wasActive);
    }

    private async Task RunResponseCoreAsync(long turnId, long operationId, string text)
    {
        bool endConversationRequested = false;
        bool operationAdmitted = true;
        try
        {
            bool canEndContinuous = deps.Options.Conversation.ContinuousConversationEnabled &&
                deps.Wakeup?.Mode == AssistantWakeMode.ContinuousConversation;
            ResponseTurnResult result = await deps.Responses.RunRecognizedTextTurnAsync(
                turnId,
                text,
                CancellationToken.None,
                operationId,
                canEndContinuous,
                runtimeCancellationToken: deps.Lifecycle.Token,
                audio: deps.Slots.TakeRecognitionAudio(turnId)).ConfigureAwait(false);
            endConversationRequested = result.EndConversationRequested;
        }
        catch (ResponseCoordinator.ResponseOperationAdmissionRejectedException)
        {
            operationAdmitted = false;
        }
        catch (OperationCanceledException)
        {
            deps.Logger.LogDebug("Response operation cancelled: turnId={TurnId}.", turnId);
        }
        catch (Exception exception)
        {
            deps.Logger.LogError(exception, "Response operation failed: turnId={TurnId}.", turnId);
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
