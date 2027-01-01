using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Models;
using VoiceBox.Assistant.Capabilities.Recognition.Controllers;
using VoiceBox.Assistant.Capabilities.TurnBoundary.Models;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Assistant.CoreDomain.State;
using VoiceBox.Assistant.Runtime.Context;
using VoiceBox.Core.Models.Buffering;

namespace VoiceBox.Assistant.Runtime.Control;

/// <summary>
/// 语音边界监听、单讲声纹门控、Thinking 打断准入与无主播报采集打断收敛（修复 BUG-03 / BUG-06 / BUG-14）控制流。
/// </summary>
internal sealed class CaptureTurnFlow(
    TurnCoordinator coordinator,
    ListeningTurnState state,
    BargeInTurnFlow bargeIn,
    RecognitionTurnFlow recognition)
{
    // Cap per-dispatch deferred audio draining below RecognitionSession.ChannelCapacity / ControlChannel.CriticalBatchLimit
    // so sustained high-rate capture bursts cannot starve Normal control messages (e.g. RecognitionStarted) and trigger VBX-CTRL-020.
    private const int MaxDrainSegmentsPerDispatch = 8;

    public ControlVerdict HandleSpeechStarted(
        bool endpointObservationApplied,
        long admissionEpoch,
        bool wakeupReplayAuthorized,
        long utteranceId,
        string? wakeupReplayUserId = null,
        WakeupFollowUp? wakeupFollowUp = null)
    {
        if (!coordinator.VadIngress.IsCurrentAdmissionEpoch(admissionEpoch))
            return ControlVerdict.Rejected;

        state.CurrentAdmissionEpoch = admissionEpoch;
        state.CurrentUtteranceId = utteranceId;
        HandleSpeechStartedCore(endpointObservationApplied, wakeupReplayAuthorized, wakeupReplayUserId, wakeupFollowUp, admissionEpoch, utteranceId);
        DrainSpeechIngressAudio(utteranceId, MaxDrainSegmentsPerDispatch);
        if (coordinator.VadIngress.HasDeferredSpeakingAudioFor(utteranceId))
            coordinator.VadIngress.ScheduleDeferredSpeakingDrain();
        return new ControlVerdict(Accepted: true, StateChanged: false);
    }

    public ControlVerdict HandleSpeechAudioAvailable()
    {
        coordinator.VadIngress.ReleaseAudioDrainSchedule();
        DrainSpeechIngressAudio(state.CurrentUtteranceId, MaxDrainSegmentsPerDispatch);
        if (coordinator.VadIngress.HasDeferredSpeakingAudioFor(state.CurrentUtteranceId))
            coordinator.VadIngress.ScheduleDeferredSpeakingDrain();
        return ControlVerdict.Rejected;
    }

    public ControlVerdict HandleSpeechEnded(TimeSpan duration, bool endpointObservationApplied, long admissionEpoch, long utteranceId)
    {
        // BUG-14: 同时校验 AdmissionEpoch 与 UtteranceId，过滤重置/旧语句残留的陈旧结束事件。
        if (!coordinator.VadIngress.IsCurrentAdmissionEpoch(admissionEpoch))
            return ControlVerdict.Rejected;
        if (utteranceId > 0 && state.CurrentUtteranceId > 0 && utteranceId != state.CurrentUtteranceId)
            return ControlVerdict.Rejected;

        if (!endpointObservationApplied)
            DrainSpeechIngressAudio(utteranceId > 0 ? utteranceId : state.CurrentUtteranceId, int.MaxValue);
        HandleSpeechEndedEntry(duration, endpointObservationApplied);
        return new ControlVerdict(Accepted: true, StateChanged: false);
    }

    public ControlVerdict HandleNearEndSpeechEnded(long turnId, TimeSpan duration)
    {
        TurnState current = coordinator.CurrentState;
        if (current.TurnId != turnId || current.ConversationState is not (AssistantState.Listening or AssistantState.Recognizing))
            return ControlVerdict.Rejected;

        HandleSpeechEndedCore(duration);
        return new ControlVerdict(Accepted: true, StateChanged: false);
    }

    public ControlVerdict HandleCaptureDiscontinuity()
    {
        coordinator.VadIngress.ReleaseCaptureDiscontinuitySchedule();
        return AbortActiveCapture(isDiscontinuity: true);
    }

    /// <summary>无主播报抑制导致 VAD 复位时，优雅终止在途 Listening/Recognizing 采集并回到 Idle（修复 BUG-06）。</summary>
    public ControlVerdict HandleCaptureInterrupted(long admissionEpoch)
    {
        coordinator.VadIngress.ReleaseCaptureInterruptSchedule(admissionEpoch);
        if (admissionEpoch > 0 && !coordinator.VadIngress.IsCurrentAdmissionEpoch(admissionEpoch))
            return ControlVerdict.Rejected;

        return AbortActiveCapture(isDiscontinuity: false);
    }

    public ControlVerdict HandleSpeakerGateResolved(VadSpeakerGateVerdict verdict)
    {
        if (!coordinator.SpeakerGate.TryConsumeVerdict(verdict.Generation))
            return ControlVerdict.Rejected;

        if (verdict.Purpose == SpeakerVerificationPurpose.SingleTalk)
        {
            bool stateChanged = ApplySingleTalkVerdict(verdict.Status, verdict.VerificationStatus, verdict.MatchedUserId, verdict.Reason, resetGate: false);
            return new ControlVerdict(Accepted: true, StateChanged: stateChanged);
        }

        TurnState current = coordinator.CurrentState;
        SpeakingDecision decision = coordinator.Candidates.ResolveSpeakerGate(in current, verdict.Status, current.NextTurnOrdinal);
        if (decision.Kind == SpeakingDecisionKind.RejectedBySpeaker)
        {
            coordinator.Logger.LogDebug("barge-in 候选未通过说话人验证，保持当前回复: state={State}, samples={Samples}.", decision.OldState, decision.CandidateSamples);
            coordinator.PublishSpeakerRejected(SpeakerRejectionStage.BargeIn, verdict.VerificationStatus, verdict.Reason);
            return ControlVerdict.Rejected;
        }

        if (decision.Kind == SpeakingDecisionKind.ConfirmedBargeIn && decision.OldState == AssistantState.Thinking)
        {
            if (TryAdmitThinkingBargeIn(current, decision, verdict.MatchedUserId) is { } session)
            {
                if (verdict.PendingSpeechEnd is { } duration)
                    HandleSpeechEndedCore(duration);
                else
                    _ = coordinator.VadIngress.AttachDirectSession(session, state.CurrentAdmissionEpoch, state.CurrentUtteranceId);
            }
        }

        return ControlVerdict.Rejected;
    }

    private ControlVerdict AbortActiveCapture(bool isDiscontinuity)
    {
        TurnState current = coordinator.CurrentState;
        if (current.IsPlaybackBargeIn || coordinator.NearEnd?.HasActiveCapture == true)
            return ControlVerdict.Rejected;

        // 采集不连续时保留已进入收尾或待声纹裁决的识别会话以尽量产出结果；
        // 但无主播报打断（BUG-06, isDiscontinuity=false）必须立即终止含收尾中 Recognizing 与暂存单讲在内的全部普通监听回合。
        if (isDiscontinuity
            && current.TurnId > 0
            && current.ConversationState is (AssistantState.Listening or AssistantState.Recognizing)
            && (state.ParkedSingleTalk?.TurnId == current.TurnId || coordinator.Recognition.GetActiveSession(current.TurnId) is not { IsClosing: false }))
        {
            coordinator.Candidates.Clear();
            return ControlVerdict.Rejected;
        }

        bool hadCandidate = coordinator.Candidates.IsCandidateActive;
        coordinator.Candidates.Clear();
        coordinator.SpeakerGate.Reset();
        state.ClearCandidateAuthorization();

        if (current.TurnId <= 0 || current.ConversationState is not (AssistantState.Listening or AssistantState.Recognizing))
        {
            if (isDiscontinuity
                && current.ConversationState == AssistantState.Idle
                && current.WakeMode == AssistantWakeMode.ContinuousConversation
                && current.SessionFocusUserId is { } focusedUserId)
            {
                coordinator.BackgroundDelivery.NotifyUserFocused(focusedUserId);
            }

            return new ControlVerdict(Accepted: hadCandidate, StateChanged: false);
        }

        coordinator.VadIngress.ClearDirectSession(current.TurnId);
        string? abandonedAsr = coordinator.Recognition.AbandonTurn(current.TurnId);
        state.ClearTurnState(current.TurnId);

        AssistantState previousState = current.ConversationState;
        bool stateChanged = false;
        if (TurnStateMachine.TryReturnToIdle(current, current.TurnId, out TurnState idle) && coordinator.CommitStateOnly(idle))
        {
            stateChanged = previousState != AssistantState.Idle;
            coordinator.CompleteTurnAndPublishIdle(current.TurnId, previousState, endConversationRequested: false, wasActiveTurn: true);
            if (coordinator.CurrentState.WakeMode == AssistantWakeMode.WaitingForWakeWord)
            {
                _ = coordinator.VadIngress.ResetAfterWakeupInterrupt();
                coordinator.CaptureRouter.ResetVad();
            }
        }

        if (abandonedAsr is not null)
            coordinator.Runtime.Tasks.Track(coordinator.Recognition.CancelSessionAsync(abandonedAsr), "recognition.cleanup-abandoned-session", current.TurnId);

        return new ControlVerdict(Accepted: true, StateChanged: stateChanged);
    }

    private void HandleSpeechStartedCore(
        bool endpointObservationApplied,
        bool wakeupReplayAuthorized,
        string? wakeupReplayUserId,
        WakeupFollowUp? wakeupFollowUp,
        long admissionEpoch,
        long utteranceId)
    {
        TurnState current = coordinator.CurrentState;
        if (endpointObservationApplied || current.IsPlaybackBargeIn || coordinator.NearEnd?.HasActiveCapture == true)
            return;
        if (IgnoreDuringPlaybackStartupGuard("OnSpeechStarted"))
            return;

        if (current.WakeMode == AssistantWakeMode.WaitingForWakeWord && !wakeupReplayAuthorized)
            return;

        state.ClearCandidateAuthorization();
        string? resolvedWakeupUser = wakeupReplayAuthorized
            ? (coordinator.IdentityRequired ? wakeupReplayUserId : coordinator.UserSlots.DefaultUserId)
            : null;
        // BUG-03 纵深防御：即使 InitialWakeup 重放先于 WakeupObserved 落地，连续对话锁定时也不放行异说话人。
        bool effectiveWakeupReplayAuthorized = wakeupReplayAuthorized
            && (!coordinator.IdentityRequired
                || (coordinator.UserSlots.ContainsUser(resolvedWakeupUser) && coordinator.AllowsUserSwitch(current, resolvedWakeupUser)));
        WakeupFollowUp followUp = wakeupFollowUp is { IsValid: true } pendingFollowUp ? pendingFollowUp : default;

        SpeechStartedDecision decision = coordinator.Candidates.ObserveSpeechStarted(in current, coordinator.NearEnd is not null, current.NextTurnOrdinal);
        switch (decision.Kind)
        {
            case SpeechStartedDecisionKind.ListeningCandidate:
                state.CandidateWakeupFollowUp = followUp;
                if (effectiveWakeupReplayAuthorized)
                {
                    state.SkipSingleTalkForWakeupReplay = true;
                    state.WakeupReplayUserId = resolvedWakeupUser;
                    if (coordinator.Logger.IsEnabled(LogLevel.Debug))
                    {
                        coordinator.Logger.LogDebug(
                            "唤醒回放已通过 Wakeup 声纹认证，跳过 SingleTalk 身份复核: turnId={TurnId}, user={UserId}。",
                            decision.TurnId,
                            resolvedWakeupUser);
                    }
                }
                else
                {
                    _ = EnsureSingleTalkCandidate(wakeupReplayAuthorized: false);
                }
                return;

            case SpeechStartedDecisionKind.BargeInCandidate:
                _ = coordinator.SpeakerGate.BeginCandidate(SpeakerVerificationPurpose.BargeInCommand);
                return;

            case SpeechStartedDecisionKind.Ignored:
                return;

            case SpeechStartedDecisionKind.StartListening:
                TurnAuthorizationStatus startAuth = decision.OldState == AssistantState.Idle
                    ? EnsureSingleTalkCandidate(effectiveWakeupReplayAuthorized)
                    : TurnAuthorizationStatus.NotRequired;
                if (!TryResolveListeningUser(
                    current,
                    startAuth,
                    preResolved: null,
                    preResolvedUserId: null,
                    effectiveWakeupReplayAuthorized,
                    resolvedWakeupUser,
                    in followUp,
                    out string? activeUserId,
                    out TurnUserAuthSource authSource))
                {
                    return;
                }

                if (coordinator.Logger.IsEnabled(LogLevel.Debug))
                {
                    coordinator.Logger.LogDebug(
                        "VAD 监听到用户说话: turnId={TurnId}, user={UserId}, 直接进入 Listening 并启动 ASR。",
                        decision.TurnId,
                        activeUserId ?? "pending");
                }

                StartListeningTurn(
                    decision.TurnId,
                    startAuth,
                    activeUserId,
                    authSource,
                    clearCandidates: true,
                    AudioSegment.Empty,
                    admissionEpoch,
                    utteranceId,
                    followUp);
                return;
        }
    }

    private void DrainSpeechIngressAudio(long maxUtteranceId, int maxSegments)
    {
        int drained = 0;
        while (drained < maxSegments && coordinator.VadIngress.TryReadAdmittedSegment(maxUtteranceId, out AudioSegment segment))
        {
            drained++;
            HandleSpeakingSegment(in segment);
        }
    }

    private void HandleSpeakingSegment(in AudioSegment segment)
    {
        if (!segment.IsNonEmpty || coordinator.CurrentState.IsPlaybackBargeIn || coordinator.NearEnd?.HasActiveCapture == true)
            return;
        if (IgnoreDuringPlaybackStartupGuard("OnSpeaking"))
            return;

        BargeInSpeakerGateStatus speakerStatus = coordinator.SpeakerGate.Evaluate(in segment);
        string? gateMatchedUserId = coordinator.SpeakerGate.LastMatchedUserId;
        SpeakerVerificationStatus gateDeniedStatus = coordinator.SpeakerGate.LastDeniedStatus;
        SpeakerVerificationReason gateDeniedReason = coordinator.SpeakerGate.LastDeniedReason;
        bool singleTalkVerdictReady = false;
        BargeInSpeakerGateStatus singleTalkStatus = BargeInSpeakerGateStatus.Pending;
        if (coordinator.SpeakerGate.ActivePurpose == SpeakerVerificationPurpose.SingleTalk)
        {
            if (speakerStatus != BargeInSpeakerGateStatus.Pending)
            {
                singleTalkVerdictReady = true;
                singleTalkStatus = speakerStatus;
            }
            speakerStatus = BargeInSpeakerGateStatus.Match;
        }

        TurnState current = coordinator.CurrentState;
        if (coordinator.Candidates.TryObserveCandidateSegment(in current, in segment, speakerStatus, current.NextTurnOrdinal, out SpeakingDecision decision))
        {
            switch (decision.Kind)
            {
                case SpeakingDecisionKind.RejectedBySpeaker:
                    state.ClearCandidateAuthorization();
                    coordinator.SpeakerGate.Reset();
                    coordinator.PublishSpeakerRejected(SpeakerRejectionStage.BargeIn, gateDeniedStatus, gateDeniedReason);
                    return;

                case SpeakingDecisionKind.ConfirmedListening:
                    HandleConfirmedListeningCandidate(
                        current,
                        decision.TurnId,
                        singleTalkVerdictReady,
                        singleTalkStatus,
                        gateDeniedStatus,
                        gateMatchedUserId,
                        gateDeniedReason);
                    return;

                case SpeakingDecisionKind.ConfirmedBargeIn when decision.OldState == AssistantState.Thinking:
                    state.ClearCandidateAuthorization();
                    coordinator.SpeakerGate.Reset();
                    if (TryAdmitThinkingBargeIn(current, decision, gateMatchedUserId) is { } bargeInSession)
                        _ = coordinator.VadIngress.AttachDirectSession(bargeInSession, state.CurrentAdmissionEpoch, state.CurrentUtteranceId);
                    return;
            }
        }
        else if (current.TurnId > 0 && current.ConversationState is (AssistantState.Listening or AssistantState.Recognizing))
        {
            if (!(singleTalkVerdictReady && singleTalkStatus != BargeInSpeakerGateStatus.Match))
            {
                if (!coordinator.Recognition.TryAdvanceAudio(current.TurnId, in segment))
                    ReportRecognitionQueueOverflow(current.TurnId);
            }
        }

        if (singleTalkVerdictReady)
        {
            if (coordinator.CurrentState.ConversationState == AssistantState.Idle && coordinator.Candidates.IsCandidateActive)
            {
                state.CandidateSingleTalkAuthorization = SingleTalkResolutionPolicy.MapStatus(singleTalkStatus, gateDeniedStatus);
                state.CandidateSingleTalkUserId = singleTalkStatus == BargeInSpeakerGateStatus.Match ? gateMatchedUserId : null;
                state.CandidateDeniedStatus = gateDeniedStatus;
                state.CandidateDeniedReason = gateDeniedReason;
                coordinator.SpeakerGate.Reset();
            }
            else
            {
                _ = ApplySingleTalkVerdict(singleTalkStatus, gateDeniedStatus, gateMatchedUserId, gateDeniedReason, resetGate: true);
            }
        }
    }

    private void HandleConfirmedListeningCandidate(
        TurnState current,
        long turnId,
        bool singleTalkVerdictReady,
        BargeInSpeakerGateStatus singleTalkStatus,
        SpeakerVerificationStatus gateDeniedStatus,
        string? gateMatchedUserId,
        SpeakerVerificationReason gateDeniedReason)
    {
        TurnAuthorizationStatus? preResolved = state.CandidateSingleTalkAuthorization;
        string? preResolvedUserId = state.CandidateSingleTalkUserId;
        SpeakerVerificationStatus deniedStatus = state.CandidateDeniedStatus;
        SpeakerVerificationReason deniedReason = state.CandidateDeniedReason;
        bool wakeupReplay = state.SkipSingleTalkForWakeupReplay;
        string? wakeupUserId = state.WakeupReplayUserId;
        WakeupFollowUp followUp = state.CandidateWakeupFollowUp;
        state.ClearCandidateAuthorization();

        if (singleTalkVerdictReady)
        {
            SingleTalkResolutionPolicy.Resolution resolved = SingleTalkResolutionPolicy.Resolve(
                singleTalkStatus,
                gateDeniedStatus,
                gateMatchedUserId,
                gateDeniedReason,
                allowsUserSwitch: coordinator.AllowsUserSwitch(current, gateMatchedUserId));
            preResolved = resolved.Authorization;
            preResolvedUserId = resolved.MatchedUserId;
            deniedStatus = resolved.VerificationStatus;
            deniedReason = resolved.Reason;
            coordinator.SpeakerGate.Reset();
        }
        else if (preResolved == TurnAuthorizationStatus.Authorized && !coordinator.AllowsUserSwitch(current, preResolvedUserId))
        {
            preResolved = TurnAuthorizationStatus.DeniedMismatch;
            preResolvedUserId = null;
            deniedStatus = SpeakerVerificationStatus.Mismatch;
            deniedReason = SpeakerVerificationReason.MajorityMismatch;
        }

        if (SingleTalkResolutionPolicy.IsDenied(preResolved))
        {
            if (followUp.IsValid)
                ConsumeWakeupFollowUp(followUp.Id);
            coordinator.Candidates.Clear();
            coordinator.SpeakerGate.Reset();
            coordinator.PublishSpeakerRejected(SpeakerRejectionStage.SingleTalk, deniedStatus, deniedReason);
            return;
        }

        AudioSegment initialSegment = coordinator.Candidates.TakePendingSegmentAndClear();
        TurnAuthorizationStatus startAuth = preResolved ?? EnsureSingleTalkCandidate(wakeupReplay);
        if (!TryResolveListeningUser(
            current,
            startAuth,
            preResolved,
            preResolvedUserId,
            wakeupReplay,
            wakeupUserId,
            in followUp,
            out string? activeUserId,
            out TurnUserAuthSource authSource))
        {
            return;
        }

        StartListeningTurn(
            turnId,
            startAuth,
            activeUserId,
            authSource,
            clearCandidates: false,
            initialSegment,
            state.CurrentAdmissionEpoch,
            state.CurrentUtteranceId,
            followUp);
    }

    private RecognitionSession? TryAdmitThinkingBargeIn(TurnState current, SpeakingDecision decision, string? matchedUserId)
    {
        string? bargeInUserId = coordinator.IdentityRequired ? matchedUserId : coordinator.UserSlots.DefaultUserId;
        if (coordinator.IdentityRequired && !coordinator.UserSlots.ContainsUser(bargeInUserId))
        {
            coordinator.Candidates.Clear();
            coordinator.SpeakerGate.Reset();
            coordinator.PublishSpeakerRejected(SpeakerRejectionStage.BargeIn, SpeakerVerificationStatus.Unavailable, SpeakerVerificationReason.NotReady);
            return null;
        }

        if (coordinator.IdentityRequired && !coordinator.AllowsUserSwitch(current, bargeInUserId))
        {
            coordinator.Candidates.Clear();
            coordinator.SpeakerGate.Reset();
            coordinator.PublishSpeakerRejected(SpeakerRejectionStage.BargeIn, SpeakerVerificationStatus.Mismatch, SpeakerVerificationReason.MajorityMismatch);
            return null;
        }

        TurnUserAuthSource authSource = coordinator.IdentityRequired ? TurnUserAuthSource.BargeInVoiceprint : TurnUserAuthSource.DefaultSlot;
        return bargeIn.HandleThinkingBargeIn(decision, bargeInUserId, authSource);
    }

    private bool TryResolveListeningUser(
        TurnState current,
        TurnAuthorizationStatus startAuth,
        TurnAuthorizationStatus? preResolved,
        string? preResolvedUserId,
        bool wakeupReplay,
        string? wakeupUserId,
        in WakeupFollowUp followUp,
        out string? activeUserId,
        out TurnUserAuthSource authSource)
    {
        if (startAuth == TurnAuthorizationStatus.PendingSpeaker)
        {
            activeUserId = null;
            authSource = TurnUserAuthSource.None;
            return true;
        }

        if (!coordinator.IdentityRequired)
        {
            activeUserId = coordinator.UserSlots.DefaultUserId;
            authSource = TurnUserAuthSource.DefaultSlot;
            return true;
        }

        if (preResolved == TurnAuthorizationStatus.Authorized)
        {
            activeUserId = preResolvedUserId;
            authSource = TurnUserAuthSource.SingleTalkVoiceprint;
            return true;
        }

        if (wakeupReplay && coordinator.UserSlots.ContainsUser(wakeupUserId) && coordinator.AllowsUserSwitch(current, wakeupUserId))
        {
            activeUserId = wakeupUserId;
            authSource = TurnUserAuthSource.WakeupVoiceprint;
            return true;
        }

        activeUserId = ResolveNonSingleTalkUserId();
        if (!coordinator.UserSlots.ContainsUser(activeUserId))
        {
            if (followUp.IsValid)
                ConsumeWakeupFollowUp(followUp.Id);
            coordinator.Candidates.Clear();
            coordinator.SpeakerGate.Reset();
            coordinator.PublishSpeakerRejected(SpeakerRejectionStage.SingleTalk, SpeakerVerificationStatus.Unavailable, SpeakerVerificationReason.NotReady);
            authSource = TurnUserAuthSource.None;
            return false;
        }

        authSource = TurnUserAuthSource.SingleTalkVoiceprint;
        return true;
    }

    private void HandleSpeechEndedEntry(TimeSpan duration, bool endpointObservationApplied)
    {
        state.ClearCandidateAuthorization();
        if (endpointObservationApplied)
        {
            coordinator.SpeakerGate.Reset();
            return;
        }

        if (coordinator.NearEnd?.HasActiveCapture == true)
        {
            coordinator.NearEnd.ObserveEndpointSpeechEnded(captureCommittedAfterEndpoint: true);
            coordinator.SpeakerGate.Reset();
            return;
        }

        if (coordinator.CurrentState.IsPlaybackBargeIn)
        {
            coordinator.NearEnd?.ObserveEndpointSpeechEnded();
            coordinator.SpeakerGate.Reset();
            return;
        }

        coordinator.NearEnd?.ObserveEndpointSpeechEnded();
        if (IgnoreDuringPlaybackStartupGuard("OnSpeechEnded"))
        {
            coordinator.SpeakerGate.Reset();
            return;
        }

        if (coordinator.Candidates.IsAwaitingSpeaker && coordinator.SpeakerGate.IsIdentityRequired)
        {
            coordinator.SpeakerGate.CompleteInput(duration);
            return;
        }

        TurnState current = coordinator.CurrentState;
        if (coordinator.SpeakerGate.ActivePurpose == SpeakerVerificationPurpose.SingleTalk
            && current.ConversationState is (AssistantState.Listening or AssistantState.Recognizing)
            && current.Authorization == TurnAuthorizationStatus.PendingSpeaker
            && !coordinator.Candidates.IsCandidateActive)
        {
            coordinator.SpeakerGate.CompleteInput(duration);
            HandleSpeechEndedCore(duration);
            return;
        }

        coordinator.SpeakerGate.Reset();
        HandleSpeechEndedCore(duration);
    }

    private void HandleSpeechEndedCore(TimeSpan duration)
    {
        TurnState current = coordinator.CurrentState;
        if (coordinator.Candidates.TryDiscardOnSpeechEnded(in current, duration, out SpeechEndedDecision discarded))
        {
            if (discarded.TurnId != 0)
                coordinator.NearEnd?.StopCapture(discarded.TurnId, startCooldown: true);

            if (discarded.Kind == SpeechEndedDecisionKind.DiscardedListeningCandidate)
            {
                coordinator.Journal.LogDiscardedListeningCandidate(
                    discarded.TurnId,
                    checked((int)discarded.DiscardedCandidateSamples),
                    (float)discarded.DiscardedCandidateRms);
            }
            else if (discarded.Kind == SpeechEndedDecisionKind.DiscardedBargeInCandidate)
            {
                coordinator.Journal.RecordDiscardedPlaybackCandidate(
                    discarded.TurnId,
                    checked((int)discarded.DiscardedCandidateSamples),
                    (float)discarded.DiscardedCandidateRms,
                    current.ConversationState);
            }
            return;
        }

        if (current.TurnId <= 0 || current.ConversationState is not (AssistantState.Listening or AssistantState.Recognizing))
            return;

        coordinator.VadIngress.ClearDirectSession(current.TurnId);
        coordinator.NearEnd?.StopCapture(current.TurnId, startCooldown: true);
        if (!coordinator.Recognition.TryMarkSpeechEnded(current.TurnId, duration, out string? readySessionId))
            return;

        if (readySessionId is null)
        {
            coordinator.Runtime.InputGate.Close();
            return;
        }

        recognition.BeginFinishRecognition(current.TurnId, readySessionId, duration);
    }

    private void StartListeningTurn(
        long turnId,
        TurnAuthorizationStatus authorization,
        string? activeUserId,
        TurnUserAuthSource authSource,
        bool clearCandidates,
        AudioSegment initialSegment,
        long admissionEpoch,
        long utteranceId,
        WakeupFollowUp wakeupFollowUp = default)
    {
        TurnState previous = coordinator.CurrentState;
        if (!TurnStateMachine.TryStartListening(previous, turnId, authorization, out TurnState listening, activeUserId, authSource))
            return;

        if (wakeupFollowUp.IsValid)
            ConsumeWakeupFollowUp(wakeupFollowUp.Id);
        state.SetActiveTurnWakeup(turnId, in wakeupFollowUp);

        bool speakerResolved = authorization != TurnAuthorizationStatus.PendingSpeaker;
        ConversationTurnTriggerKind initialTrigger = authSource == TurnUserAuthSource.WakeupVoiceprint || wakeupFollowUp.IsValid
            ? ConversationTurnTriggerKind.Wakeup
            : ConversationTurnTriggerKind.Normal;
        coordinator.BeginTurnAndFence(turnId, activeUserId, initialTrigger, wakeupFollowUp: wakeupFollowUp.IsValid ? wakeupFollowUp : null);
        bool committed;
        if (activeUserId is not null)
        {
            ActiveUserChangeReason reason = authSource switch
            {
                TurnUserAuthSource.WakeupVoiceprint => ActiveUserChangeReason.Wakeup,
                TurnUserAuthSource.SingleTalkVoiceprint => ActiveUserChangeReason.SingleTalk,
                _ => ActiveUserChangeReason.Initialized,
            };
            _ = coordinator.CommitStateWithUserChangeAndPublish(listening, reason, notifyWakeupActivity: speakerResolved, out committed);
        }
        else
        {
            _ = coordinator.CommitStateAndPublish(listening, notifyWakeupActivity: speakerResolved, out committed);
        }

        if (!committed)
        {
            coordinator.RetireTurnAndFence(turnId, cancelTurnCts: true);
            return;
        }

        if (clearCandidates)
        {
            if (coordinator.CanOpenInput)
                coordinator.Runtime.InputGate.Open();
            coordinator.Candidates.Clear();
            state.ClearCandidateAuthorization();
        }

        RecognitionSession? session = coordinator.StartRecognitionTurn(turnId, initialSegment);
        if (session is null)
        {
            coordinator.SpeakerGate.Reset();
            _ = recognition.CompleteTurnWithoutResponse(turnId);
            return;
        }

        if (speakerResolved)
            _ = coordinator.VadIngress.AttachDirectSession(session, admissionEpoch, utteranceId);
    }

    private string? ResolveNonSingleTalkUserId()
    {
        if (!coordinator.IdentityRequired)
            return coordinator.UserSlots.DefaultUserId;
        if (!coordinator.SpeakerGate.IsSingleTalkEffective && coordinator.UserSlots.RegisteredUsers.Count == 1)
            return coordinator.UserSlots.RegisteredUsers[0].UserId;
        return null;
    }

    private bool ApplySingleTalkVerdict(
        BargeInSpeakerGateStatus status,
        SpeakerVerificationStatus verificationStatus,
        string? matchedUserId,
        SpeakerVerificationReason reason,
        bool resetGate)
    {
        if (status == BargeInSpeakerGateStatus.Pending)
            return false;

        TurnState current = coordinator.CurrentState;
        SingleTalkResolutionPolicy.Resolution resolved = SingleTalkResolutionPolicy.Resolve(
            status,
            verificationStatus,
            matchedUserId,
            reason,
            allowsUserSwitch: coordinator.AllowsUserSwitch(current, matchedUserId));

        if (resetGate)
            coordinator.SpeakerGate.Reset();

        if (!TurnStateMachine.TryResolveSingleTalkAuthorization(current, current.TurnId, resolved.Authorization, out TurnState next, resolved.MatchedUserId)
            || !coordinator.CommitStateOnly(next, notifyWakeupActivity: resolved.Authorization == TurnAuthorizationStatus.Authorized))
        {
            return false;
        }

        if (resolved.Authorization == TurnAuthorizationStatus.Authorized)
        {
            coordinator.ActiveTurn.TryGet(current.TurnId)?.SetActiveUser(next.ActiveUserId);
            coordinator.PublishActiveUserChangedIfNeeded(current.SessionFocusUserId, next.SessionFocusUserId, ActiveUserChangeReason.SingleTalk);

            if (next.ConversationState is (AssistantState.Listening or AssistantState.Recognizing)
                && coordinator.Recognition.GetActiveSession(current.TurnId) is { IsClosing: false } activeSession)
            {
                _ = coordinator.VadIngress.AttachDirectSession(activeSession, state.CurrentAdmissionEpoch, state.CurrentUtteranceId);
                if (activeSession.IsAcceptedByControl)
                    coordinator.Recognition.OpenPreview(current.TurnId, activeSession.ProviderSessionId);
            }

            if (state.ParkedSingleTalk is { } parked && parked.TurnId == current.TurnId)
            {
                state.ParkedSingleTalk = null;
                return recognition.CommitRecognizedTurn(parked.TurnId, parked.Text, parked.SpeechDuration).StateChanged;
            }

            return false;
        }

        state.ClearParkedForTurn(current.TurnId);
        coordinator.PublishSpeakerRejected(SpeakerRejectionStage.SingleTalk, resolved.VerificationStatus, resolved.Reason);

        coordinator.VadIngress.ClearDirectSession(current.TurnId);
        string? abandonedAsr = coordinator.Recognition.AbandonTurn(current.TurnId);
        if (abandonedAsr is not null)
            coordinator.Runtime.Tasks.Track(coordinator.Recognition.CancelSessionAsync(abandonedAsr), "recognition.cleanup-abandoned-session", current.TurnId);

        AssistantWakeMode previousWakeMode = next.WakeMode;
        bool stateChanged = recognition.CompleteTurnWithoutResponse(current.TurnId);
        if (previousWakeMode != AssistantWakeMode.WaitingForWakeWord && coordinator.CurrentState.WakeMode == AssistantWakeMode.WaitingForWakeWord)
        {
            _ = coordinator.VadIngress.ResetAfterWakeupInterrupt();
            coordinator.CaptureRouter.ResetVad();
        }

        return stateChanged;
    }

    private TurnAuthorizationStatus EnsureSingleTalkCandidate(bool wakeupReplayAuthorized)
    {
        if (!coordinator.SpeakerGate.IsSingleTalkEffective)
            return TurnAuthorizationStatus.NotRequired;
        if (wakeupReplayAuthorized || state.SkipSingleTalkForWakeupReplay)
        {
            state.SkipSingleTalkForWakeupReplay = false;
            return TurnAuthorizationStatus.NotRequired;
        }

        if (coordinator.SpeakerGate.ActivePurpose != SpeakerVerificationPurpose.SingleTalk)
            _ = coordinator.SpeakerGate.BeginCandidate(SpeakerVerificationPurpose.SingleTalk);
        return TurnAuthorizationStatus.PendingSpeaker;
    }

    private void ReportRecognitionQueueOverflow(long turnId)
    {
        string reason = coordinator.Recognition.HasAttachedSession(turnId) ? "asr-feed-queue-overflow" : "asr-pending-queue-overflow";
        _ = coordinator.Runtime.Control.TryTerminate(new AssistantFailure("VBX-CTRL-020", "capacity", "recognition-audio-data-plane", reason));
    }

    private bool IgnoreDuringPlaybackStartupGuard(string eventName)
    {
        if (!coordinator.StartupGuard.IsActive)
            return false;

        if (coordinator.Logger.IsEnabled(LogLevel.Trace))
            coordinator.Logger.LogTrace("播放启动保护期忽略 {EventName}: remainingMs={RemainingMs}.", eventName, coordinator.StartupGuard.RemainingMilliseconds);
        return true;
    }

    private void ConsumeWakeupFollowUp(long followUpId)
    {
        if (followUpId <= 0)
            return;

        state.MarkWakeupFollowUpHandled(followUpId);
        coordinator.VadIngress.ClearWakeupFollowUp(followUpId);
    }
}
