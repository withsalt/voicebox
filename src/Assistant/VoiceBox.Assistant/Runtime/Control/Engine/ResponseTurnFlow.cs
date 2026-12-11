using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Kernel;
using VoiceBox.Assistant.Kernel.Models;
using VoiceBox.Assistant.Modules.Response.Controllers;
using VoiceBox.Assistant.Modules.Response.Models;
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

        deps.Slots.BeginTurn(turnId, isPlaybackBargeIn: false);
        long pubSeq = engine.CommitStateAndPublish(thinking);
        return new ControlVerdict(Accepted: true, StateChanged: true, PublicationSequence: pubSeq);
    }

    public ControlVerdict HandleResponseSpeakableStarted(long turnId)
    {
        if (!TurnStateMachine.TryPlaybackStarted(engine.CurrentState, turnId, out TurnState speaking, out bool stateChanged))
            return ControlVerdict.Rejected;

        // Bug #8 fix: discard any Thinking-state VAD candidate when entering Speaking so it cannot bypass DTD.
        if (stateChanged)
            deps.Candidates.Clear();

        long pubSeq = stateChanged ? engine.CommitStateAndPublish(speaking) : 0;
        if (!stateChanged && !ReferenceEquals(speaking, engine.CurrentState))
            engine.CommitStateOnly(speaking);

        return new ControlVerdict(Accepted: true, StateChanged: stateChanged, PublicationSequence: pubSeq);
    }

    public ControlVerdict HandleResponseGenerated(long turnId, string text)
    {
        TurnState current = engine.CurrentState;
        if (!TurnStateMachine.TryRecordResponseGenerated(current, turnId, out TurnState updated))
            return ControlVerdict.Rejected;

        // Refresh continuous-conversation activity for non-spoken replies completing in Thinking.
        engine.CommitStateOnly(updated, notifyWakeupActivity: current.ConversationState == AssistantState.Thinking);
        long pubSeq = deps.Events.PublishAssistantResponseGenerated(new AssistantResponseGeneratedEventArgs { Text = text });
        return new ControlVerdict(Accepted: true, StateChanged: false, PublicationSequence: pubSeq);
    }

    public ControlVerdict HandlePlaybackCompleted(long turnId, string text, TimeSpan elapsed)
    {
        if (!TurnStateMachine.TryPlaybackCompleted(engine.CurrentState, turnId, out TurnState idle))
            return ControlVerdict.Rejected;

        // Bug #4 fix + EO-11: publish AssistantReplied, then StateChanged(Speaking -> Idle), then CompleteTurn (which may publish WakeModeChanged).
        engine.CommitStateOnly(idle, notifyWakeupActivity: true);
        _ = deps.Events.PublishAssistantReplied(new AssistantReplyEventArgs
        {
            Text = text,
            Elapsed = elapsed,
        });
        long pubSeq = deps.Events.PublishStateChanged(AssistantState.Speaking, AssistantState.Idle);
        engine.CompleteTurn(turnId, endConversationRequested: false, wasActiveTurn: true);
        return new ControlVerdict(Accepted: true, StateChanged: true, PublicationSequence: pubSeq);
    }

    public ControlVerdict HandleResponseTerminated(long turnId, bool isFailure)
    {
        bool wasActive = false;
        long pubSeq = 0;
        if (TurnStateMachine.TryReturnToIdle(engine.CurrentState, turnId, out TurnState idle))
        {
            wasActive = true;
            if (!isFailure)
                deps.Responses.Cancel(turnId);
            deps.Candidates.Clear();
            pubSeq = engine.CommitStateAndPublish(idle);
            engine.CompleteTurn(turnId, endConversationRequested: false, wasActiveTurn: true);
        }

        return new ControlVerdict(Accepted: true, StateChanged: wasActive, PublicationSequence: pubSeq);
    }

    public ControlVerdict HandleTurnCompleted(long turnId, bool endConversationRequested)
    {
        TurnState current = engine.CurrentState;
        bool wasActive = false;
        long pubSeq = 0;
        if (current.TurnId == turnId && current.ConversationState != AssistantState.Idle)
        {
            if (TurnStateMachine.TryReturnToIdle(current, turnId, out TurnState idle))
            {
                wasActive = true;
                deps.Candidates.Clear();
                pubSeq = engine.CommitStateAndPublish(idle);
            }
        }

        if (wasActive || (current.TurnId == turnId && current.ConversationState == AssistantState.Idle))
            engine.CompleteTurn(turnId, endConversationRequested, wasActiveTurn: wasActive);
        else
            deps.Slots.RetireTurn(turnId);

        return new ControlVerdict(Accepted: true, StateChanged: wasActive, PublicationSequence: pubSeq);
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
