using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Capabilities.Wakeup.Models;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Assistant.CoreDomain.State;
using VoiceBox.Assistant.Runtime.Context;
using VoiceBox.Core.Services.WakeupService.Models;

namespace VoiceBox.Assistant.Runtime.Control;

/// <summary>
/// 唤醒模式跃迁、会话内唤醒打断与唤醒随访超时归一化控制流。
/// 统一走 <see cref="TurnAdmissionPolicy.AllowsUserSwitch"/>，彻底封堵连续对话锁定时异说话人唤醒抢占焦点漏洞（修复 BUG-03）。
/// </summary>
internal sealed class WakeupTurnFlow(TurnCoordinator coordinator, ListeningTurnState listeningState, ResponseTurnFlow response)
{
    public ControlVerdict HandleWakeModeChanged(AssistantWakeMode fromMode, AssistantWakeMode toMode)
    {
        TurnState current = coordinator.CurrentState;
        bool clearFocus = coordinator.IdentityRequired && toMode == AssistantWakeMode.WaitingForWakeWord;
        if (!TurnStateMachine.TryWakeModeChanged(current, fromMode, toMode, out TurnState next, clearSessionFocus: clearFocus)
            || !coordinator.CommitStateOnly(next))
        {
            return ControlVerdict.Rejected;
        }

        coordinator.Events.PublishWakeModeChanged(fromMode, toMode);
        if (clearFocus && current.SessionFocusUserId is not null)
            coordinator.PublishActiveUserChangedIfNeeded(current.SessionFocusUserId, null, ActiveUserChangeReason.IdleReset);

        return new ControlVerdict(Accepted: true, StateChanged: false);
    }

    public ControlVerdict HandleWakeupObserved(WakeupAudioDecision decision, long wakeupSequence)
    {
        TurnState current = coordinator.CurrentState;
        string? wakeupUserId = decision.Wakeup is null
            ? null
            : (coordinator.IdentityRequired ? decision.MatchedUserId : coordinator.UserSlots.DefaultUserId);

        if (decision.Wakeup is not null)
        {
            // BUG-03: 先于任何唤醒模式与焦点修改执行多用户切换策略校验；锁定连续对话时拒绝异说话人抢占。
            if (coordinator.IdentityRequired && !coordinator.AllowsUserSwitch(current, wakeupUserId))
            {
                if (wakeupSequence > 0)
                    coordinator.CaptureRouter.CancelPendingInSessionWakeup(wakeupSequence);

                coordinator.PublishSpeakerRejected(
                    SpeakerRejectionStage.Wakeup,
                    SpeakerVerificationStatus.Mismatch,
                    SpeakerVerificationReason.MajorityMismatch);
                return ControlVerdict.Rejected;
            }
        }

        string? previousFocus = current.SessionFocusUserId;
        bool modeChanged = decision.OldMode != decision.NewMode;
        bool clearFocus = coordinator.IdentityRequired && decision.NewMode == AssistantWakeMode.WaitingForWakeWord && decision.Wakeup is null;
        if (modeChanged)
        {
            // BUG-13: 唤醒模式跃迁 CAS 失败时必须拒绝整条陈旧决策，绝不继续发出焦点/唤醒事件或触发打断。
            if (!TurnStateMachine.TryWakeModeChanged(current, decision.OldMode, decision.NewMode, out TurnState nextMode, clearSessionFocus: clearFocus)
                || !coordinator.CommitStateOnly(nextMode))
            {
                if (wakeupSequence > 0)
                    coordinator.CaptureRouter.CancelPendingInSessionWakeup(wakeupSequence);
                return ControlVerdict.Rejected;
            }

            coordinator.Events.PublishWakeModeChanged(decision.OldMode, decision.NewMode);
            if (clearFocus && previousFocus is not null)
                coordinator.PublishActiveUserChangedIfNeeded(previousFocus, null, ActiveUserChangeReason.IdleReset);
        }

        if (decision.Wakeup is { } wakeup)
        {
            if (decision.WakeupGeneration > 0)
                listeningState.ObserveWakeupGeneration(decision.WakeupGeneration);

            TurnState stateForFocus = coordinator.CurrentState;
            if (wakeupUserId is not null
                && TurnStateMachine.TrySetSessionFocus(stateForFocus, wakeupUserId, out TurnState focused)
                && coordinator.CommitStateOnly(focused))
            {
                coordinator.PublishActiveUserChangedIfNeeded(stateForFocus.SessionFocusUserId, wakeupUserId, ActiveUserChangeReason.Wakeup);
            }

            coordinator.Events.PublishWakeupDetected(new AssistantWakeupDetectedEventArgs
            {
                Wakeup = new WakeupEventArgs(wakeup.Keyword, wakeup.Score, wakeup.Threshold, wakeup.DurationMs, wakeup.StartTimeMs),
                User = coordinator.UserSlots.ResolveSpeakerInfo(wakeupUserId),
            });
        }

        if (decision.TriggerKind == WakeupTriggerKind.InSessionWakeup && decision.Wakeup is not null)
            HandleInSessionWakeupInterrupt(decision, wakeupSequence);
        else if (wakeupSequence > 0)
            coordinator.CaptureRouter.CancelPendingInSessionWakeup(wakeupSequence);

        return new ControlVerdict(Accepted: true, StateChanged: false);
    }

    public ControlVerdict HandleWakeupFollowUpExpired(WakeupFollowUp followUp)
    {
        if (!followUp.IsValid
            || followUp.Id <= listeningState.LastHandledWakeupFollowUpId
            || followUp.WakeupGeneration < listeningState.LatestWakeupGeneration
            || !coordinator.VadIngress.IsCurrentAdmissionEpoch(followUp.AdmissionEpoch))
        {
            return ControlVerdict.Rejected;
        }
        if (coordinator.Candidates.IsCandidateActive || coordinator.NearEnd?.HasActiveCapture == true)
            return ControlVerdict.Rejected;
        if (coordinator.StartupGuard.IsActive)
        {
            if (coordinator.Logger.IsEnabled(LogLevel.Trace))
            {
                coordinator.Logger.LogTrace(
                    "播放启动保护期忽略 WakeupFollowUpExpired: remainingMs={RemainingMs}.",
                    coordinator.StartupGuard.RemainingMilliseconds);
            }
            return ControlVerdict.Rejected;
        }

        TurnState state = coordinator.CurrentState;
        if (state.ConversationState != AssistantState.Idle || state.WakeMode != AssistantWakeMode.ContinuousConversation)
            return ControlVerdict.Rejected;

        string? userId = coordinator.IdentityRequired ? followUp.UserId : coordinator.UserSlots.DefaultUserId;
        if (coordinator.IdentityRequired && !coordinator.AllowsUserSwitch(state, userId))
            return ControlVerdict.Rejected;

        string effectiveUserId = userId ?? coordinator.UserSlots.DefaultUserId;
        TurnUserAuthSource authSource = coordinator.IdentityRequired ? TurnUserAuthSource.WakeupVoiceprint : TurnUserAuthSource.DefaultSlot;
        long turnId = state.NextTurnOrdinal;
        if (!TurnStateMachine.TryStartWakeupKeywordTurn(state, turnId, out TurnState thinking, effectiveUserId, authSource))
            return ControlVerdict.Rejected;

        listeningState.MarkWakeupFollowUpHandled(followUp.Id);
        coordinator.VadIngress.ClearWakeupFollowUp(followUp.Id);
        coordinator.Candidates.Clear();
        coordinator.SpeakerGate.Reset();
        listeningState.ClearCandidateAuthorization();
        if (coordinator.NearEnd is null)
            coordinator.Runtime.InputGate.Close();
        coordinator.BeginTurnAndFence(turnId, effectiveUserId, ConversationTurnTriggerKind.Wakeup, wakeupFollowUp: followUp);

        if (!coordinator.CommitStateOnly(thinking, notifyWakeupActivity: true))
        {
            coordinator.RetireTurnAndFence(turnId, cancelTurnCts: true);
            return ControlVerdict.Rejected;
        }

        coordinator.PublishActiveUserChangedIfNeeded(state.SessionFocusUserId, thinking.SessionFocusUserId, ActiveUserChangeReason.Wakeup);
        // EO-06: UserSpoke strictly precedes StateChanged(Idle -> Thinking).
        coordinator.PublishUserSpoke(effectiveUserId, followUp.Keyword, followUp.Duration);
        coordinator.Events.PublishStateChanged(AssistantState.Idle, AssistantState.Thinking);
        if (coordinator.Logger.IsEnabled(LogLevel.Debug))
        {
            coordinator.Logger.LogDebug(
                "唤醒后未检测到连说指令，已归一化为标准唤醒词回合: turnId={TurnId}, keyword=\"{Keyword}\", user={UserId}。",
                turnId,
                followUp.Keyword,
                effectiveUserId);
        }

        response.StartResponse(turnId, effectiveUserId, followUp.Keyword, ConversationTurnTriggerKind.Wakeup);
        return new ControlVerdict(Accepted: true, StateChanged: true);
    }

    private void HandleInSessionWakeupInterrupt(WakeupAudioDecision decision, long wakeupSequence)
    {
        TurnState current = coordinator.CurrentState;
        string? wakeupUserId = coordinator.IdentityRequired ? decision.MatchedUserId : coordinator.UserSlots.DefaultUserId;
        if (current.ConversationState == AssistantState.Idle)
        {
            long idleReplayToken = coordinator.VadIngress.ResetAfterWakeupInterrupt(muteUntilWakeupReplay: true);
            coordinator.Candidates.Clear();
            coordinator.SpeakerGate.Reset();
            coordinator.ClearCandidateAuthorizationState();
            coordinator.NearEnd?.ResetDetectorDecisionState();
            coordinator.NearEnd?.Reset();
            coordinator.Wakeup?.MarkUserActivity();
            if (coordinator.CanOpenInput)
                coordinator.Runtime.InputGate.Open();

            CompleteInSessionWakeup(wakeupSequence, decision, idleReplayToken, wakeupUserId);
            return;
        }

        long nextTurnId = current.NextTurnOrdinal;
        if (!TurnStateMachine.TryWakeupInterrupt(current, current.TurnId, nextTurnId, out TurnState idle, out bool hadActivePlayback))
        {
            coordinator.CaptureRouter.CancelPendingInSessionWakeup(wakeupSequence);
            return;
        }

        long interruptedTurnId = current.TurnId;
        if (coordinator.Logger.IsEnabled(LogLevel.Debug))
        {
            coordinator.Logger.LogDebug(
                "会话内唤醒词命中, 打断当前回合: keyword={Keyword}, oldState={OldState}, interruptedTurnId={InterruptedTurnId}, user={UserId}.",
                decision.Wakeup?.Keyword,
                current.ConversationState,
                interruptedTurnId,
                wakeupUserId ?? "default");
        }

        long replayToken = coordinator.VadIngress.ResetAfterWakeupInterrupt(muteUntilWakeupReplay: true);

        if (hadActivePlayback)
            _ = coordinator.Playback.StopOwnedPlayback(interruptedTurnId);
        coordinator.RetireTurnAndFence(interruptedTurnId, cancelTurnCts: true);

        string? abandonedAsr = coordinator.Recognition.AbandonTurn(interruptedTurnId);
        coordinator.Candidates.Clear();
        coordinator.SpeakerGate.Reset();
        listeningState.ClearTurnState(interruptedTurnId);
        coordinator.NearEnd?.ResetDetectorDecisionState();
        coordinator.NearEnd?.Reset();
        coordinator.Wakeup?.MarkUserActivity();

        _ = coordinator.CommitStateAndPublish(idle);
        coordinator.CompleteTurn(
            interruptedTurnId,
            endConversationRequested: false,
            wasActiveTurn: true,
            suppressWakeWordReturn: true,
            openInput: false,
            retireTurn: false);

        if (abandonedAsr is not null)
        {
            Task cleanupTask = coordinator.Recognition.CancelSessionAsync(abandonedAsr);
            coordinator.Runtime.Tasks.Track(cleanupTask, "recognition.cleanup-abandoned-session", interruptedTurnId);
        }

        if (coordinator.CanOpenInput)
            coordinator.Runtime.InputGate.Open();

        CompleteInSessionWakeup(wakeupSequence, decision, replayToken, wakeupUserId);
    }

    private void CompleteInSessionWakeup(long wakeupSequence, WakeupAudioDecision decision, long replayToken, string? wakeupUserId)
    {
        TimeSpan wakeupDuration = TimeSpan.FromMilliseconds(Math.Max(0, decision.Wakeup?.DurationMs ?? 0));
        coordinator.CaptureRouter.CompleteInSessionWakeup(
            wakeupSequence,
            decision.ReplaySegment,
            decision.WakeAnchor,
            replayToken,
            wakeupUserId,
            decision.Wakeup?.Keyword,
            wakeupDuration,
            decision.WakeEndSample,
            decision.WakeupGeneration,
            decision.PostWakeGuardEndSample);
    }
}
