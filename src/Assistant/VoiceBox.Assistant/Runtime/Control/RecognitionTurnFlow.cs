using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Capabilities.Recognition.Models;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Assistant.CoreDomain.State;
using VoiceBox.Assistant.Runtime.Context;

namespace VoiceBox.Assistant.Runtime.Control;

/// <summary>
/// 流式识别会话生命周期控制流：处理 ASR 会话就绪、收尾排空、文本提交/回声过滤、暂存单讲提交与失败收敛。
/// 无独立可变状态，与 <see cref="CaptureTurnFlow"/> 共享 <see cref="ListeningTurnState"/>。
/// </summary>
internal sealed class RecognitionTurnFlow(TurnCoordinator coordinator, ListeningTurnState state, ResponseTurnFlow response)
{
    public ControlVerdict HandleRecognitionStarted(long turnId, string sessionId)
    {
        TurnState current = coordinator.CurrentState;
        if (current.TurnId != turnId || current.ConversationState != AssistantState.Listening)
        {
            ReleaseUnattachedSession(turnId, sessionId);
            return ControlVerdict.Rejected;
        }

        bool accepted = coordinator.Recognition.TryAcceptStartedSession(turnId, sessionId, out bool speechAlreadyEnded, out TimeSpan speechDuration);
        if (!accepted)
        {
            ReleaseUnattachedSession(turnId, sessionId);
            return ControlVerdict.Rejected;
        }

        bool stateChanged = false;
        if (!current.IsPlaybackBargeIn && TurnStateMachine.TryRecognitionReady(current, turnId, out TurnState recognizing))
            stateChanged = coordinator.CommitStateAndPublish(recognizing);

        if (coordinator.Logger.IsEnabled(LogLevel.Debug))
            coordinator.Logger.LogDebug("ASR 会话已启动: {SessionId}", sessionId);

        TurnState latestState = coordinator.CurrentState;
        if (speechAlreadyEnded)
            BeginFinishRecognition(turnId, sessionId, speechDuration);
        else if (latestState.AllowsSpeakingPreview(turnId))
            coordinator.Recognition.OpenPreview(turnId, sessionId);

        return new ControlVerdict(Accepted: true, StateChanged: stateChanged);
    }

    public ControlVerdict HandleRecognitionCompleted(long turnId, string text, TimeSpan speechDuration)
    {
        TurnState current = coordinator.CurrentState;
        if (current.TurnId != turnId || current.ConversationState is not (AssistantState.Listening or AssistantState.Recognizing))
            return ControlVerdict.Rejected;

        if (current.Authorization == TurnAuthorizationStatus.PendingSpeaker)
        {
            state.ParkedSingleTalk = new ListeningTurnState.ParkedRecognition(turnId, text, speechDuration);
            if (coordinator.Logger.IsEnabled(LogLevel.Debug))
                coordinator.Logger.LogDebug("单讲识别结果已暂存, 等待说话人裁决: turnId={TurnId}, text=\"{Text}\"。", turnId, text);
            return new ControlVerdict(Accepted: true, StateChanged: false);
        }

        if (current.IsAuthorizationDenied)
        {
            CompleteTurnWithoutResponse(turnId);
            return new ControlVerdict(Accepted: true, StateChanged: true);
        }

        if (current.IsPlaybackBargeIn && PlaybackEchoFilter.ShouldRejectBargeInText(text, coordinator.EchoGuard, out string rejectReason))
        {
            if (coordinator.Logger.IsEnabled(LogLevel.Debug))
                coordinator.Logger.LogDebug("播放期打断整句文本无效, 不生成新回复: turnId={TurnId}, reason={Reason}.", turnId, rejectReason);

            CompleteTurnWithoutResponse(turnId);
            return new ControlVerdict(Accepted: true, StateChanged: true);
        }

        return CommitRecognizedTurn(turnId, text, speechDuration);
    }

    public ControlVerdict HandleRecognitionFailed(long turnId)
    {
        TurnState current = coordinator.CurrentState;
        bool isCurrentListeningTurn = current.TurnId == turnId
            && current.ConversationState is (AssistantState.Listening or AssistantState.Recognizing);

        coordinator.VadIngress.ClearDirectSession(turnId);
        coordinator.Recognition.ReleaseTurn(turnId);
        state.ClearActiveTurnWakeup(turnId);
        state.ClearParkedForTurn(turnId);

        if (!isCurrentListeningTurn)
            return ControlVerdict.Rejected;

        AssistantState previousState = current.ConversationState;
        bool wasPlaybackBargeIn = current.IsPlaybackBargeIn;
        bool wasActive = false;
        bool stateChanged = false;

        if (TurnStateMachine.TryReturnToIdle(current, turnId, out TurnState idle) && coordinator.CommitStateOnly(idle))
        {
            wasActive = true;
            stateChanged = previousState != AssistantState.Idle;
        }

        if (wasPlaybackBargeIn)
            coordinator.NearEnd?.StopCapture(turnId, startCooldown: true);

        coordinator.Candidates.Clear();
        coordinator.SpeakerGate.Reset();
        state.ClearCandidateAuthorization();

        if (wasActive)
            coordinator.CompleteTurnAndPublishIdle(turnId, previousState, endConversationRequested: false, wasActiveTurn: true);

        return new ControlVerdict(Accepted: true, StateChanged: stateChanged);
    }

    public void BeginFinishRecognition(long turnId, string sessionId, TimeSpan speechDuration)
    {
        TurnState current = coordinator.CurrentState;
        coordinator.VadIngress.ClearDirectSession(turnId);

        if (!current.IsPlaybackBargeIn
            && current.ConversationState == AssistantState.Listening
            && TurnStateMachine.TryRecognitionReady(current, turnId, out TurnState recognizing))
        {
            _ = coordinator.CommitStateAndPublish(recognizing);
        }

        coordinator.Runtime.InputGate.Close();
        coordinator.Candidates.Clear();

        TurnTokenLease turnLease = coordinator.ActiveTurn.AcquireTurnToken(turnId);
        coordinator.Runtime.Tasks.Track(
            Task.Run(() => FinishRecognitionCoreAsync(turnId, sessionId, speechDuration, turnLease)),
            "recognition.finish",
            turnId);
    }

    public ControlVerdict CommitRecognizedTurn(long turnId, string text, TimeSpan speechDuration)
    {
        TurnState previous = coordinator.CurrentState;
        string? userId = coordinator.IdentityRequired ? previous.ActiveUserId : (previous.ActiveUserId ?? coordinator.UserSlots.DefaultUserId);
        if (coordinator.IdentityRequired && !coordinator.UserSlots.ContainsUser(userId))
        {
            coordinator.PublishSpeakerRejected(SpeakerRejectionStage.SingleTalk, SpeakerVerificationStatus.Unavailable, SpeakerVerificationReason.NotReady);
            CompleteTurnWithoutResponse(turnId);
            return new ControlVerdict(Accepted: true, StateChanged: true);
        }

        WakeupFollowUp activeWakeup = state.TakeActiveTurnWakeup(turnId);
        string effectiveUserId = userId ?? coordinator.UserSlots.DefaultUserId;
        if (WakeupFollowUpPolicy.TryNormalizeFollowUpText(
            in activeWakeup,
            coordinator.IdentityRequired,
            effectiveUserId,
            text,
            out bool isOwnWakeupFollowUp,
            out string normalizedText))
        {
            if (coordinator.Logger.IsEnabled(LogLevel.Debug))
            {
                coordinator.Logger.LogDebug(
                    "唤醒随访识别结果为空或仅含唤醒词尾音，已归一化为标准唤醒词: turnId={TurnId}, rawText=\"{RawText}\", keyword=\"{Keyword}\"。",
                    turnId,
                    text,
                    activeWakeup.Keyword);
            }
            text = normalizedText;
        }

        ConversationTurnTriggerKind triggerKind = WakeupFollowUpPolicy.ResolveTriggerKind(in previous, isOwnWakeupFollowUp);

        if (!TurnStateMachine.TryRecognitionCompleted(previous, turnId, out TurnState thinking) || !coordinator.CommitStateOnly(thinking))
            return ControlVerdict.Rejected;

        // EO-03 & EO-06: UserSpoke strictly precedes StateChanged(Recognizing/Listening -> Thinking).
        coordinator.PublishUserSpoke(effectiveUserId, text, speechDuration);
        coordinator.Events.PublishStateChanged(previous.ConversationState, AssistantState.Thinking);
        response.StartResponse(turnId, effectiveUserId, text, triggerKind);
        return new ControlVerdict(Accepted: true, StateChanged: true);
    }

    public bool CompleteTurnWithoutResponse(long turnId)
    {
        state.ClearActiveTurnWakeup(turnId);
        TurnState current = coordinator.CurrentState;
        if (TurnStateMachine.TryReturnToIdle(current, turnId, out TurnState idle) && coordinator.CommitStateOnly(idle))
        {
            bool stateChanged = current.ConversationState != AssistantState.Idle;
            coordinator.CompleteTurnAndPublishIdle(turnId, current.ConversationState, endConversationRequested: false, wasActiveTurn: true);
            return stateChanged;
        }

        coordinator.CompleteTurn(turnId, endConversationRequested: false, wasActiveTurn: false);
        return false;
    }

    private async Task FinishRecognitionCoreAsync(long turnId, string sessionId, TimeSpan speechDuration, TurnTokenLease turnLease)
    {
        using (turnLease)
        {
            CancellationToken turnToken = turnLease.Token;
            try
            {
                RecognitionOutcome outcome = await coordinator.Recognition.FinishAsync(turnId, sessionId, speechDuration, turnToken).ConfigureAwait(false);
                if (outcome.AlreadyPublished)
                    return;

                ControlMessage message = outcome.Kind switch
                {
                    RecognitionOutcomeKind.Completed or RecognitionOutcomeKind.Empty =>
                        ControlMessage.RecognitionCompleted(turnId, outcome.Text, outcome.SpeechDuration),
                    RecognitionOutcomeKind.Cancelled or RecognitionOutcomeKind.Failed => ControlMessage.RecognitionFailed(turnId),
                    _ => throw new ArgumentOutOfRangeException(nameof(outcome), outcome.Kind, null),
                };
                _ = await coordinator.Runtime.Control.EnqueueAsync(message, turnToken).ConfigureAwait(false);
            }
            catch (OperationCanceledException) when (turnToken.IsCancellationRequested)
            {
            }
            finally
            {
                coordinator.Recognition.ReleaseTurn(turnId);
            }
        }
    }

    private void ReleaseUnattachedSession(long turnId, string sessionId)
    {
        coordinator.VadIngress.ClearDirectSession(turnId);
        coordinator.Recognition.ReleaseTurn(turnId);
        if (!string.IsNullOrWhiteSpace(sessionId))
            coordinator.Runtime.Tasks.Track(coordinator.Recognition.CancelSessionAsync(sessionId), "recognition.cleanup-unattached-session", turnId);
    }
}
