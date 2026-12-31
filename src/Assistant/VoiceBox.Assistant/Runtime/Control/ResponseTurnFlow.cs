using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Capabilities.Response.Models;
using VoiceBox.Assistant.Capabilities.Wakeup.Models;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.CoreDomain.State;
using VoiceBox.Assistant.CoreDomain.Text;
using VoiceBox.Assistant.Runtime.Context;

namespace VoiceBox.Assistant.Runtime.Control;

/// <summary>
/// 响应调度、后台响应准入、结束词判定、播报前控制面门控（EchoGuard/StartupGuard/InputGate/BargeIn 复位）、
/// Thinking -&gt; Speaking 切换、回复生成与播报完成控制流。
/// 严格只从权威 <see cref="StateStore.Current"/> 读取唤醒模式（修复 BUG-13）。
/// </summary>
internal sealed class ResponseTurnFlow(TurnCoordinator coordinator)
{
    private readonly IReadOnlyList<string>? _endConversationKeywords =
        coordinator.Options.Wakeup.EndConversationKeywords.Count == 0 ? null : coordinator.Options.Wakeup.EndConversationKeywords.ToArray();

    public void StartResponse(long turnId, string userId, string text, ConversationTurnTriggerKind triggerKind = ConversationTurnTriggerKind.Normal)
    {
        TurnContext? turn = coordinator.ActiveTurn.TryGet(turnId);
        if (turn is null)
            return;

        if (string.IsNullOrEmpty(text) || !TranscriptTextRules.HasMeaningfulCharacters(text))
        {
            if (coordinator.Logger.IsEnabled(LogLevel.Debug))
                coordinator.Logger.LogDebug("ASR returned unusable text; skipping response generation.");
            _ = HandleTurnCompleted(turnId, endConversationRequested: false);
            return;
        }

        // BUG-13: 在单写者控制线程从权威 StateStore 读取公开唤醒模式，绝不旁路直读 WakeupSessionGate。
        bool canEndContinuous = coordinator.Options.Wakeup.EnableContinuousConversation
            && coordinator.Runtime.State.Current.PublicWakeMode == AssistantWakeMode.ContinuousConversation;
        if (canEndContinuous && TranscriptTextRules.ContainsAnyPhrase(text, _endConversationKeywords))
        {
            coordinator.NearEnd?.ResetDetectorDecisionState();
            coordinator.Logger.LogInformation("Detected continuous-conversation termination phrase; returning to wake-word mode.");
            _ = HandleTurnCompleted(turnId, endConversationRequested: true);
            return;
        }

        long operationId = coordinator.Runtime.Control.NextOperationId();
        if (!turn.TrySetResponseOperation(operationId))
            return;

        PreparePlaybackControlGuards(turnId);
        coordinator.Runtime.Tasks.Track(
            Task.Run(() => RunResponseCoreAsync(turnId, operationId, userId, text, triggerKind)),
            "response.generate",
            turnId);
    }

    public ControlVerdict HandleBackgroundResponseStarted(long turnId, long operationId, string? userId, bool requireOwnerFocus)
    {
        TurnState current = coordinator.CurrentState;
        string effectiveUserId = userId ?? coordinator.UserSlots.DefaultUserId;
        if (!TurnStateMachine.TryStartBackgroundResponse(current, turnId, out TurnState thinking, effectiveUserId, requireOwnerFocus))
            return ControlVerdict.Rejected;

        coordinator.Candidates.Clear();
        coordinator.SpeakerGate.Reset();
        coordinator.ClearCandidateAuthorizationState();
        if (coordinator.NearEnd is null)
            coordinator.Runtime.InputGate.Close();
        coordinator.BeginTurnAndFence(turnId, effectiveUserId, responseOperationId: operationId);
        // Background playback never alters SessionFocusUserId; commit state and publish StateChanged only.
        _ = coordinator.CommitStateAndPublish(thinking, notifyWakeupActivity: false, out bool committed);
        if (!committed)
        {
            coordinator.RetireTurnAndFence(turnId, cancelTurnCts: true);
            return ControlVerdict.Rejected;
        }

        PreparePlaybackControlGuards(turnId);
        return new ControlVerdict(Accepted: true, StateChanged: true);
    }

    public ControlVerdict HandleResponseSpeakableStarted(long turnId, long operationId)
    {
        if (!coordinator.ActiveTurn.MatchesResponseOperation(turnId, operationId))
            return ControlVerdict.Rejected;

        TurnState current = coordinator.CurrentState;
        if (!TurnStateMachine.TryPlaybackStarted(current, turnId, out TurnState speaking, out bool stateChanged))
            return ControlVerdict.Rejected;

        if (stateChanged)
        {
            coordinator.NearEnd?.ApplyActiveSpeakerConditioning(current.ActiveUserId);
            coordinator.Candidates.Clear();
            coordinator.SpeakerGate.Reset();
            _ = coordinator.CommitStateAndPublish(speaking, notifyWakeupActivity: false, out bool committed);
            if (!committed)
                return ControlVerdict.Rejected;
        }
        else if (!ReferenceEquals(speaking, current) && !coordinator.CommitStateOnly(speaking))
        {
            return ControlVerdict.Rejected;
        }

        return new ControlVerdict(Accepted: true, StateChanged: stateChanged);
    }

    public ControlVerdict HandleResponseGenerated(long turnId, long operationId, string text)
    {
        if (!coordinator.ActiveTurn.MatchesResponseOperation(turnId, operationId))
            return ControlVerdict.Rejected;

        TurnState current = coordinator.CurrentState;
        if (!TurnStateMachine.TryRecordResponseGenerated(current, turnId, out TurnState updated))
            return ControlVerdict.Rejected;

        if (!coordinator.CommitStateOnly(updated, notifyWakeupActivity: current.ConversationState == AssistantState.Thinking))
            return ControlVerdict.Rejected;

        coordinator.Events.PublishResponseGenerated(new ResponseGeneratedEventArgs
        {
            Text = text,
            User = coordinator.UserSlots.ResolveSpeakerInfo(current.ActiveUserId),
        });
        return new ControlVerdict(Accepted: true, StateChanged: false);
    }

    public ControlVerdict HandlePlaybackCompleted(long turnId, long operationId, string text, TimeSpan elapsed)
    {
        if (!coordinator.ActiveTurn.MatchesResponseOperation(turnId, operationId))
            return ControlVerdict.Rejected;

        TurnState current = coordinator.CurrentState;
        if (!TurnStateMachine.TryPlaybackCompleted(current, turnId, out TurnState idle))
            return ControlVerdict.Rejected;

        bool wasBackgroundTurn = current.AuthSource == TurnUserAuthSource.BackgroundOwner;
        AssistantUserIdentity speaker = coordinator.UserSlots.ResolveSpeakerInfo(current.ActiveUserId);
        if (!coordinator.CommitStateOnly(idle, notifyWakeupActivity: !wasBackgroundTurn))
            return ControlVerdict.Rejected;

        coordinator.NearEnd?.ResetDetectorDecisionState();
        // Normal playback completion retires the turn without cancelling the completing turn CTS.
        WakeupTimeoutDecision wakeDecision = coordinator.CompleteTurnState(
            turnId,
            endConversationRequested: false,
            wasActiveTurn: true,
            suppressBackgroundDrain: wasBackgroundTurn,
            cancelTurnCts: false);
        coordinator.Events.PublishResponsePlayed(new ResponsePlayedEventArgs
        {
            Text = text,
            Elapsed = elapsed,
            User = speaker,
        });
        coordinator.Events.PublishStateChanged(AssistantState.Speaking, AssistantState.Idle);
        coordinator.PublishTurnCompletionWakeMode(wakeDecision);
        return new ControlVerdict(Accepted: true, StateChanged: true);
    }

    public ControlVerdict HandleResponseTerminated(long turnId, long operationId)
    {
        if (!coordinator.ActiveTurn.MatchesResponseOperation(turnId, operationId, allowUnattached: true))
            return ControlVerdict.Rejected;

        TurnState current = coordinator.CurrentState;
        AssistantState previousState = current.ConversationState;
        bool wasActive = false;
        if (TurnStateMachine.TryReturnToIdle(current, turnId, out TurnState idle) && coordinator.CommitStateOnly(idle))
        {
            wasActive = true;
            bool wasBackgroundTurn = current.AuthSource == TurnUserAuthSource.BackgroundOwner;
            coordinator.Candidates.Clear();
            coordinator.SpeakerGate.Reset();
            coordinator.CompleteTurnAndPublishIdle(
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
        TurnState current = coordinator.CurrentState;
        AssistantState previousState = current.ConversationState;
        bool wasActive = false;
        if (current.TurnId == turnId
            && current.ConversationState != AssistantState.Idle
            && TurnStateMachine.TryReturnToIdle(current, turnId, out TurnState idle)
            && coordinator.CommitStateOnly(idle))
        {
            wasActive = true;
            coordinator.Candidates.Clear();
            coordinator.SpeakerGate.Reset();
        }

        bool wasBackgroundTurn = current.AuthSource == TurnUserAuthSource.BackgroundOwner;
        if (wasActive)
        {
            coordinator.NearEnd?.ResetDetectorDecisionState();
            coordinator.CompleteTurnAndPublishIdle(
                turnId,
                previousState,
                endConversationRequested,
                wasActiveTurn: true,
                suppressBackgroundDrain: wasBackgroundTurn);
        }
        else if (current.TurnId == turnId && current.ConversationState == AssistantState.Idle)
            coordinator.CompleteTurn(turnId, endConversationRequested, wasActiveTurn: false, suppressBackgroundDrain: wasBackgroundTurn, cancelTurnCts: false);
        else
            coordinator.RetireTurnAndFence(turnId, cancelTurnCts: false);

        return new ControlVerdict(Accepted: true, StateChanged: wasActive);
    }

    private async Task RunResponseCoreAsync(long turnId, long operationId, string userId, string text, ConversationTurnTriggerKind triggerKind)
    {
        bool operationAdmitted = true;
        try
        {
            if (!coordinator.ActiveTurn.IsCurrentResponseOperation(turnId, operationId, coordinator.Runtime.State))
            {
                operationAdmitted = false;
                return;
            }

            ReadOnlyMemory<float> audio = coordinator.ActiveTurn.TryGet(turnId)?.TakeRecognitionAudio() ?? default;
            await coordinator.Responses
                .RunRecognizedTextTurnAsync(turnId, operationId, userId, text, audio, triggerKind)
                .ConfigureAwait(false);
        }
        catch (ResponseOperationAdmissionRejectedException)
        {
            operationAdmitted = false;
        }
        catch (OperationCanceledException)
        {
            coordinator.Logger.LogDebug("Response operation cancelled: turnId={TurnId}, user={UserId}.", turnId, userId);
        }
        catch (Exception exception)
        {
            coordinator.Logger.LogError(exception, "Response operation failed: turnId={TurnId}, user={UserId}.", turnId, userId);
        }
        finally
        {
            if (operationAdmitted)
            {
                try
                {
                    _ = await coordinator.Runtime.Control
                        .EnqueueAsync(ControlMessage.TurnCompleted(turnId, endConversationRequested: false), CancellationToken.None)
                        .ConfigureAwait(false);
                }
                catch (OperationCanceledException) when (coordinator.Runtime.IsStopping || coordinator.Runtime.Control.HasTerminalFault)
                {
                }
                catch (InvalidOperationException) when (coordinator.Runtime.IsStopping || coordinator.Runtime.Control.HasTerminalFault)
                {
                }
            }
        }
    }

    private void PreparePlaybackControlGuards(long turnId)
    {
        if (!coordinator.Runtime.State.IsCurrentTurn(turnId))
            return;

        coordinator.EchoGuard.BeginResponse(turnId);
        coordinator.StartupGuard.Clear();
        if (coordinator.NearEnd is not null && coordinator.CanOpenInput && coordinator.Runtime.State.IsCurrentTurn(turnId))
            coordinator.Runtime.InputGate.Open();
        else if (coordinator.NearEnd is null)
            coordinator.Runtime.InputGate.Close();
    }
}
