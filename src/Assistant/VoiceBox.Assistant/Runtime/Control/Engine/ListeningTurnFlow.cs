using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.Kernel;
using VoiceBox.Assistant.Kernel.Models;
using VoiceBox.Assistant.Kernel.Signals;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.Recognition.Controllers;
using VoiceBox.Assistant.Modules.Recognition.Formatting;
using VoiceBox.Assistant.Modules.Recognition.Models;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.TurnBoundary.Models;
using VoiceBox.Assistant.Modules.Wakeup.Models;
using VoiceBox.Assistant.Runtime.Control.Models;
using VoiceBox.Core.Models.Buffering;

namespace VoiceBox.Assistant.Runtime.Control.Engine;

/// <summary>
/// Owns speech boundary handling, single-talk 1:N speaker gating, ASR session lifecycle,
/// playback barge-in utterance filtering (5-line filler/echo filter), and EO-14 migrated
/// ASR-start-failure wake-word recovery.
/// </summary>
internal sealed class ListeningTurnFlow(TurnEngineDependencies deps, TurnEngine engine, BargeInTurnFlow bargeIn, ResponseTurnFlow response)
{
    private bool _skipSingleTalkForWakeupReplay;
    private string? _wakeupReplayUserId;
    private WakeupFollowUp _candidateWakeupFollowUp;
    private long _activeTurnWakeupTurnId;
    private WakeupFollowUp _activeTurnWakeupFollowUp;
    private long _lastHandledWakeupFollowUpId;
    private long _latestWakeupGeneration;
    private TurnAuthorizationStatus? _candidateSingleTalkAuthorization;
    private string? _candidateSingleTalkUserId;
    private SpeakerVerificationStatus _candidateDeniedStatus = SpeakerVerificationStatus.Unavailable;
    private SpeakerVerificationReason _candidateDeniedReason = SpeakerVerificationReason.None;
    private ParkedRecognition? _parkedSingleTalk;
    private long _currentAdmissionEpoch;
    private long _currentUtteranceId;

    public void ResetSessionTracking()
    {
        _parkedSingleTalk = null;
        _skipSingleTalkForWakeupReplay = false;
        _wakeupReplayUserId = null;
        _candidateWakeupFollowUp = default;
        _activeTurnWakeupTurnId = 0;
        _activeTurnWakeupFollowUp = default;
        _lastHandledWakeupFollowUpId = 0;
        _latestWakeupGeneration = 0;
        _candidateSingleTalkAuthorization = null;
        _candidateSingleTalkUserId = null;
        _candidateDeniedStatus = SpeakerVerificationStatus.Unavailable;
        _candidateDeniedReason = SpeakerVerificationReason.None;
        _currentAdmissionEpoch = 0;
        _currentUtteranceId = 0;
    }

    public void ObserveWakeupGeneration(long wakeupGeneration)
    {
        if (wakeupGeneration > _latestWakeupGeneration)
            _latestWakeupGeneration = wakeupGeneration;
    }

    public ControlVerdict HandleSpeechStarted(
        bool endpointObservationApplied,
        long admissionEpoch,
        bool wakeupReplayAuthorized,
        long utteranceId,
        string? wakeupReplayUserId = null,
        WakeupFollowUp? wakeupFollowUp = null)
    {
        if (!deps.SpeechIngress.IsCurrentAdmissionEpoch(admissionEpoch))
        {
            deps.SpeechIngress.SettlePendingSpeechStart(utteranceId);
            return ControlVerdict.Rejected;
        }

        _currentAdmissionEpoch = admissionEpoch;
        _currentUtteranceId = utteranceId;
        HandleSpeechStartedCore(endpointObservationApplied, wakeupReplayAuthorized, wakeupReplayUserId, wakeupFollowUp, admissionEpoch, utteranceId);
        deps.SpeechIngress.SettlePendingSpeechStart(utteranceId);
        DrainSpeechIngressAudio(utteranceId);
        return new ControlVerdict(Accepted: true, StateChanged: false);
    }

    public ControlVerdict HandleWakeupFollowUpExpired(WakeupFollowUp followUp)
    {
        if (!followUp.IsValid
            || followUp.Id <= _lastHandledWakeupFollowUpId
            || followUp.WakeupGeneration < _latestWakeupGeneration
            || !deps.SpeechIngress.IsCurrentAdmissionEpoch(followUp.AdmissionEpoch))
        {
            return ControlVerdict.Rejected;
        }
        if (deps.Candidates.IsCandidateActive || deps.NearEnd?.HasActiveCapture == true)
            return ControlVerdict.Rejected;
        if (IgnoreDuringPlaybackStartupGuard("WakeupFollowUpExpired"))
            return ControlVerdict.Rejected;

        TurnState state = engine.CurrentState;
        if (state.ConversationState != AssistantState.Idle || state.WakeMode != AssistantWakeMode.ContinuousConversation)
            return ControlVerdict.Rejected;

        string? userId = deps.IdentityRequired ? followUp.UserId : deps.UserSlots.DefaultUserId;
        if (deps.IdentityRequired && !deps.UserSlots.ContainsUser(userId))
            return ControlVerdict.Rejected;

        string effectiveUserId = userId ?? deps.UserSlots.DefaultUserId;
        TurnUserAuthSource authSource = deps.IdentityRequired ? TurnUserAuthSource.WakeupVoiceprint : TurnUserAuthSource.DefaultSlot;
        long turnId = state.NextTurnOrdinal;
        if (!TurnStateMachine.TryStartWakeupKeywordTurn(state, turnId, out TurnState thinking, effectiveUserId, authSource))
            return ControlVerdict.Rejected;

        ConsumeWakeupFollowUp(followUp.Id);
        deps.Candidates.Clear();
        deps.SpeakerGate.Reset();
        ClearCandidateAuthorizationState();
        if (deps.NearEnd is null)
            deps.Gate.Close();
        deps.Slots.BeginTurn(turnId);

        engine.CommitStateOnly(thinking, notifyWakeupActivity: true);
        engine.PublishActiveUserChangedIfNeeded(state.SessionFocusUserId, thinking.SessionFocusUserId, ActiveUserChangeReason.Wakeup);
        // EO-06: UserSpoke strictly precedes StateChanged(Idle -> Thinking).
        PublishUserSpoke(effectiveUserId, followUp.Keyword, followUp.Duration);
        deps.Events.PublishStateChanged(AssistantState.Idle, AssistantState.Thinking);
        if (deps.Logger.IsEnabled(LogLevel.Debug))
            deps.Logger.LogDebug("唤醒后未检测到连说指令，已归一化为标准唤醒词回合: turnId={TurnId}, keyword=\"{Keyword}\", user={UserId}。", turnId, followUp.Keyword, effectiveUserId);

        response.StartResponse(turnId, effectiveUserId, followUp.Keyword, ConversationTurnTriggerKind.Wakeup);
        return new ControlVerdict(Accepted: true, StateChanged: true);
    }

    public ControlVerdict HandleSpeechAudioAvailable()
    {
        deps.SpeechIngress.ReleaseAudioDrainSchedule();
        DrainSpeechIngressAudio(_currentUtteranceId);
        if (deps.SpeechIngress.HasDeferredSpeakingAudioFor(_currentUtteranceId))
            deps.SpeechIngress.ScheduleDeferredSpeakingDrain();
        return ControlVerdict.Rejected;
    }

    public ControlVerdict HandleSpeechEnded(TimeSpan duration, bool endpointObservationApplied, long admissionEpoch, long utteranceId)
    {
        if (!deps.SpeechIngress.IsCurrentAdmissionEpoch(admissionEpoch))
            return ControlVerdict.Rejected;

        if (!endpointObservationApplied)
            DrainSpeechIngressAudio(utteranceId);

        HandleSpeechEndedEntry(duration, endpointObservationApplied);
        return ControlVerdict.Rejected;
    }

    public ControlVerdict HandleNearEndSpeechEnded(long turnId, TimeSpan duration)
    {
        TurnState state = engine.CurrentState;
        if (state.TurnId == turnId && state.IsPlaybackBargeIn)
            HandleSpeechEndedCore(duration);
        return ControlVerdict.Rejected;
    }

    public void ClearCandidateAuthorizationState()
    {
        _candidateSingleTalkAuthorization = null;
        _candidateSingleTalkUserId = null;
        _candidateDeniedStatus = SpeakerVerificationStatus.Unavailable;
        _candidateDeniedReason = SpeakerVerificationReason.None;
        _skipSingleTalkForWakeupReplay = false;
        _wakeupReplayUserId = null;
        _candidateWakeupFollowUp = default;
    }

    public ControlVerdict HandleCaptureDiscontinuity()
    {
        deps.SpeechIngress.ReleaseCaptureDiscontinuitySchedule();
        TurnState state = engine.CurrentState;
        if (state.IsPlaybackBargeIn || deps.NearEnd?.HasActiveCapture == true)
            return ControlVerdict.Rejected;

        if (state.TurnId > 0 &&
            state.ConversationState is (AssistantState.Listening or AssistantState.Recognizing) &&
            (_parkedSingleTalk?.TurnId == state.TurnId || deps.Recognition.GetActiveSession(state.TurnId) is not { IsClosing: false }))
        {
            // Speech already ended before the discontinuity; let finishing ASR or parked speaker verdict settle.
            deps.Candidates.Clear();
            return ControlVerdict.Rejected;
        }

        bool hadCandidate = deps.Candidates.IsCandidateActive;
        deps.Candidates.Clear();
        deps.SpeakerGate.Reset();
        ClearCandidateAuthorizationState();

        if (state.TurnId <= 0 || state.ConversationState is not (AssistantState.Listening or AssistantState.Recognizing))
        {
            // If discontinuity cancelled a pending wakeup follow-up while Idle in active session, drain held EO-25 inbox.
            if (state.ConversationState == AssistantState.Idle
                && state.WakeMode == AssistantWakeMode.ContinuousConversation
                && state.SessionFocusUserId is { } focusedUserId)
            {
                deps.UserSlots.NotifyUserFocused(focusedUserId);
            }
            return new ControlVerdict(Accepted: hadCandidate, StateChanged: false);
        }

        deps.SpeechIngress.ClearDirectSession(state.TurnId);
        string? abandonedAsr = deps.Recognition.AbandonTurn(state.TurnId);
        ClearActiveTurnWakeupMetadata(state.TurnId);
        if (_parkedSingleTalk is { } parked && parked.TurnId == state.TurnId)
            _parkedSingleTalk = null;

        AssistantState previousState = state.ConversationState;
        bool stateChanged = false;
        if (TurnStateMachine.TryReturnToIdle(state, state.TurnId, out TurnState idle))
        {
            stateChanged = previousState != AssistantState.Idle;
            engine.CommitStateOnly(idle);
            engine.CompleteTurnAndPublishIdle(state.TurnId, previousState, endConversationRequested: false, wasActiveTurn: true);
            if (engine.CurrentState.WakeMode == AssistantWakeMode.WaitingForWakeWord)
            {
                // Returning to wake-word mode invalidates any post-discontinuity speech queued before the mode switch.
                deps.SpeechIngress.ResetAfterWakeupInterrupt();
                deps.CapturePipeline.ResetVad();
            }
        }

        if (abandonedAsr is not null)
            _ = deps.Tasks.Track(deps.Recognition.CancelSessionAsync(abandonedAsr), "recognition.cleanup-abandoned-session", state.TurnId);

        return new ControlVerdict(Accepted: true, StateChanged: stateChanged);
    }

    public ControlVerdict HandleSpeakerGateResolved(VadSpeakerGateVerdict verdict)
    {
        if (!deps.SpeakerGate.TryConsumeVerdict(verdict.Generation))
            return ControlVerdict.Rejected;

        if (verdict.Purpose == SpeakerVerificationPurpose.SingleTalk)
        {
            bool stateChanged = ApplySingleTalkVerdict(verdict.Status, verdict.VerificationStatus, verdict.MatchedUserId, verdict.Reason, resetGate: false);
            return new ControlVerdict(Accepted: true, StateChanged: stateChanged);
        }

        SpeakingDecision decision = deps.Candidates.ResolveSpeakerGate(verdict.Status, engine.CurrentState.NextTurnOrdinal);
        if (decision.Kind == SpeakingDecisionKind.RejectedBySpeaker)
        {
            deps.Logger.LogDebug("barge-in 候选未通过说话人验证，保持当前回复: state={State}, samples={Samples}.", decision.OldState, decision.CandidateSamples);
            engine.PublishSpeakerRejected(SpeakerRejectionStage.BargeIn, verdict.VerificationStatus, verdict.Reason);
            return ControlVerdict.Rejected;
        }

        if (decision.Kind == SpeakingDecisionKind.ConfirmedBargeIn && decision.OldState == AssistantState.Thinking)
        {
            string? bargeInUserId = deps.IdentityRequired ? verdict.MatchedUserId : deps.UserSlots.DefaultUserId;
            if (deps.IdentityRequired && !deps.UserSlots.ContainsUser(bargeInUserId))
            {
                engine.PublishSpeakerRejected(SpeakerRejectionStage.BargeIn, SpeakerVerificationStatus.Unavailable, SpeakerVerificationReason.NotReady);
                return ControlVerdict.Rejected;
            }
            if (deps.IdentityRequired && !IsContinuousConversationUserAllowed(engine.CurrentState, bargeInUserId))
            {
                engine.PublishSpeakerRejected(SpeakerRejectionStage.BargeIn, SpeakerVerificationStatus.Mismatch, SpeakerVerificationReason.MajorityMismatch);
                return ControlVerdict.Rejected;
            }
            TurnUserAuthSource authSource = deps.IdentityRequired ? TurnUserAuthSource.BargeInVoiceprint : TurnUserAuthSource.DefaultSlot;
            RecognitionSession? session = bargeIn.HandleThinkingBargeIn(decision, bargeInUserId, authSource);
            if (session is not null)
            {
                if (verdict.PendingSpeechEnd is { } duration)
                    HandleSpeechEndedCore(duration);
                else
                    _ = deps.SpeechIngress.AttachDirectSession(session, _currentAdmissionEpoch, _currentUtteranceId);
            }
        }

        return ControlVerdict.Rejected;
    }

    public ControlVerdict HandleRecognitionStarted(long turnId, string sessionId)
    {
        TurnState state = engine.CurrentState;
        if (state.TurnId != turnId || state.ConversationState != AssistantState.Listening)
        {
            ReleaseUnattachedSession(turnId, sessionId);
            return ControlVerdict.Rejected;
        }

        bool accepted = deps.Recognition.TryAcceptStartedSession(turnId, sessionId, out bool speechAlreadyEnded, out TimeSpan speechDuration);
        if (!accepted)
        {
            ReleaseUnattachedSession(turnId, sessionId);
            return ControlVerdict.Rejected;
        }

        bool stateChanged = false;
        // Normal listening transitions eagerly to Recognizing when ASR opens; playback barge-in keeps
        // Listening until the utterance endpoint arrives so Speaking -> Listening stays accurate.
        if (!state.IsPlaybackBargeIn && TurnStateMachine.TryRecognitionReady(state, turnId, out TurnState recognizing))
            stateChanged = engine.CommitStateAndPublish(recognizing);

        if (deps.Logger.IsEnabled(LogLevel.Debug))
            deps.Logger.LogDebug("ASR 会话已启动: {SessionId}", sessionId);
        TurnState latestState = engine.CurrentState;
        if (speechAlreadyEnded)
        {
            BeginFinishRecognition(turnId, sessionId, speechDuration);
        }
        else if (latestState.AllowsSpeakingPreview(turnId))
        {
            // EO-21: For playback barge-in, Accepted was already enqueued to FIFO publisher in Step 4 of BargeInTurnFlow.
            deps.Recognition.OpenPreview(turnId, sessionId);
        }

        return new ControlVerdict(Accepted: true, StateChanged: stateChanged);
    }

    public ControlVerdict HandleRecognitionCompleted(long turnId, string text, TimeSpan speechDuration)
    {
        TurnState state = engine.CurrentState;
        if (state.TurnId != turnId || state.ConversationState is not (AssistantState.Listening or AssistantState.Recognizing))
            return ControlVerdict.Rejected;

        // Single-talk parallel speaker authorization check.
        if (state.Authorization == TurnAuthorizationStatus.PendingSpeaker)
        {
            _parkedSingleTalk = new ParkedRecognition(turnId, text, speechDuration);
            if (deps.Logger.IsEnabled(LogLevel.Debug))
                deps.Logger.LogDebug("单讲识别结果已暂存, 等待说话人裁决: turnId={TurnId}, text=\"{Text}\"。", turnId, text);
            return new ControlVerdict(Accepted: true, StateChanged: false);
        }

        if (state.IsAuthorizationDenied)
        {
            CompleteTurnWithoutResponse(turnId);
            return new ControlVerdict(Accepted: true, StateChanged: true);
        }

        // Playback barge-in utterance filter (5-line replacement for BargeInRecognitionOutcomeCoordinator).
        if (state.IsPlaybackBargeIn)
        {
            bool meaningful = AsrTextNormalizer.IsMeaningfulPlaybackBargeInText(text);
            PlaybackTextEchoMatch echoMatch = meaningful ? deps.EchoGuard.Match(text) : default;
            if (!meaningful || echoMatch.IsMatch)
            {
                if (deps.Logger.IsEnabled(LogLevel.Debug))
                {
                    string reason = echoMatch.IsMatch ? "playback-echo-text" : string.IsNullOrEmpty(text) ? "empty" : "filler";
                    deps.Logger.LogDebug("播放期打断整句文本无效, 不生成新回复: turnId={TurnId}, reason={Reason}.", turnId, reason);
                }
                CompleteTurnWithoutResponse(turnId);
                return new ControlVerdict(Accepted: true, StateChanged: true);
            }
        }

        return CommitRecognizedTurn(turnId, text, speechDuration);
    }

    /// <summary>
    /// Handles ASR start or finish failure, including the EO-14 migrated wake-word recovery path:
    /// transitions Listening/Recognizing -> Idle, stops near-end capture with cooldown on barge-in,
    /// reopens InputGate, and returns to WaitingForWakeWord when continuous conversation is disabled.
    /// </summary>
    public ControlVerdict HandleRecognitionFailed(long turnId)
    {
        TurnState current = engine.CurrentState;
        bool isCurrentListeningTurn = current.TurnId == turnId &&
            current.ConversationState is (AssistantState.Listening or AssistantState.Recognizing);

        deps.SpeechIngress.ClearDirectSession(turnId);
        deps.Recognition.ReleaseTurn(turnId);
        ClearActiveTurnWakeupMetadata(turnId);
        if (_parkedSingleTalk is { } parked && parked.TurnId == turnId)
            _parkedSingleTalk = null;

        if (!isCurrentListeningTurn)
            return ControlVerdict.Rejected;

        AssistantState previousState = current.ConversationState;
        bool wasPlaybackBargeIn = current.IsPlaybackBargeIn;
        bool wasActive = false;
        bool stateChanged = false;

        if (TurnStateMachine.TryReturnToIdle(current, turnId, out TurnState idle))
        {
            wasActive = true;
            stateChanged = previousState != AssistantState.Idle;
            engine.CommitStateOnly(idle);
        }

        if (wasPlaybackBargeIn)
            deps.NearEnd?.StopCapture(turnId, startCooldown: true);

        deps.Candidates.Clear();
        deps.SpeakerGate.Reset();
        ClearCandidateAuthorizationState();

        if (wasActive)
            engine.CompleteTurnAndPublishIdle(turnId, previousState, endConversationRequested: false, wasActiveTurn: true);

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
        if (endpointObservationApplied || deps.NearEnd?.HasActiveCapture == true)
            return;
        if (IgnoreDuringPlaybackStartupGuard("OnSpeechStarted"))
            return;

        TurnState state = engine.CurrentState;
        if (state.WakeMode == AssistantWakeMode.WaitingForWakeWord && !wakeupReplayAuthorized)
            return;

        ClearCandidateAuthorizationState();
        string? resolvedWakeupUser = wakeupReplayAuthorized
            ? (deps.IdentityRequired ? wakeupReplayUserId : deps.UserSlots.DefaultUserId)
            : null;
        bool effectiveWakeupReplayAuthorized = wakeupReplayAuthorized && (!deps.IdentityRequired || deps.UserSlots.ContainsUser(resolvedWakeupUser));
        WakeupFollowUp followUp = wakeupFollowUp is { IsValid: true } pendingFollowUp ? pendingFollowUp : default;

        SpeechStartedDecision decision = deps.Candidates.ObserveSpeechStarted(deps.NearEnd is not null, state.NextTurnOrdinal);
        switch (decision.Kind)
        {
            case SpeechStartedDecisionKind.ListeningCandidate:
                _candidateWakeupFollowUp = followUp;
                if (effectiveWakeupReplayAuthorized)
                {
                    _skipSingleTalkForWakeupReplay = true;
                    _wakeupReplayUserId = resolvedWakeupUser;
                    if (deps.Logger.IsEnabled(LogLevel.Debug))
                        deps.Logger.LogDebug("唤醒回放已通过 Wakeup 声纹认证，跳过 SingleTalk 身份复核: turnId={TurnId}, user={UserId}。", decision.TurnId, resolvedWakeupUser);
                }
                else
                {
                    EnsureSingleTalkCandidate(wakeupReplayAuthorized: false);
                }
                return;

            case SpeechStartedDecisionKind.BargeInCandidate:
                deps.SpeakerGate.BeginCandidate(SpeakerVerificationPurpose.BargeInCommand);
                return;

            case SpeechStartedDecisionKind.Ignored:
                return;

            case SpeechStartedDecisionKind.StartListening:
                TurnAuthorizationStatus startAuth = decision.OldState == AssistantState.Idle
                    ? EnsureSingleTalkCandidate(effectiveWakeupReplayAuthorized)
                    : TurnAuthorizationStatus.NotRequired;
                string? activeUserId;
                TurnUserAuthSource authSource;
                if (startAuth == TurnAuthorizationStatus.PendingSpeaker)
                {
                    activeUserId = null;
                    authSource = TurnUserAuthSource.None;
                }
                else if (effectiveWakeupReplayAuthorized)
                {
                    activeUserId = resolvedWakeupUser;
                    authSource = deps.IdentityRequired ? TurnUserAuthSource.WakeupVoiceprint : TurnUserAuthSource.DefaultSlot;
                }
                else
                {
                    activeUserId = ResolveNonSingleTalkUserId();
                    if (deps.IdentityRequired && !deps.UserSlots.ContainsUser(activeUserId))
                    {
                        if (followUp.IsValid)
                            ConsumeWakeupFollowUp(followUp.Id);
                        deps.Candidates.Clear();
                        deps.SpeakerGate.Reset();
                        engine.PublishSpeakerRejected(
                            SpeakerRejectionStage.SingleTalk,
                            SpeakerVerificationStatus.Unavailable,
                            SpeakerVerificationReason.NotReady);
                        return;
                    }
                    authSource = deps.IdentityRequired ? TurnUserAuthSource.SingleTalkVoiceprint : TurnUserAuthSource.DefaultSlot;
                }
                if (deps.Logger.IsEnabled(LogLevel.Debug))
                {
                    deps.Logger.LogDebug(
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

    private void DrainSpeechIngressAudio(long maxUtteranceId)
    {
        while (deps.SpeechIngress.TryReadAdmittedSegment(maxUtteranceId, out AudioSegment segment))
            HandleSpeakingSegment(in segment);
    }

    private void HandleSpeakingSegment(in AudioSegment segment)
    {
        if (!segment.IsNonEmpty || deps.NearEnd?.HasActiveCapture == true)
            return;
        if (IgnoreDuringPlaybackStartupGuard("OnSpeaking"))
            return;

        BargeInSpeakerGateStatus speakerStatus = deps.SpeakerGate.Evaluate(in segment);
        string? gateMatchedUserId = deps.SpeakerGate.LastMatchedUserId;
        SpeakerVerificationStatus gateDeniedStatus = deps.SpeakerGate.LastDeniedStatus;
        SpeakerVerificationReason gateDeniedReason = deps.SpeakerGate.LastDeniedReason;
        bool singleTalkVerdictReady = false;
        BargeInSpeakerGateStatus singleTalkStatus = BargeInSpeakerGateStatus.Pending;
        if (deps.SpeakerGate.ActivePurpose == SpeakerVerificationPurpose.SingleTalk)
        {
            if (speakerStatus != BargeInSpeakerGateStatus.Pending)
            {
                singleTalkVerdictReady = true;
                singleTalkStatus = speakerStatus;
            }
            speakerStatus = BargeInSpeakerGateStatus.Match;
        }

        TurnState state = engine.CurrentState;
        if (deps.Candidates.TryObserveCandidateSegment(in segment, speakerStatus, state.NextTurnOrdinal, out SpeakingDecision decision))
        {
            switch (decision.Kind)
            {
                case SpeakingDecisionKind.RejectedBySpeaker:
                    ClearCandidateAuthorizationState();
                    deps.SpeakerGate.Reset();
                    engine.PublishSpeakerRejected(SpeakerRejectionStage.BargeIn, gateDeniedStatus, gateDeniedReason);
                    return;

                case SpeakingDecisionKind.ConfirmedListening:
                    TurnAuthorizationStatus? preResolved = _candidateSingleTalkAuthorization;
                    string? preResolvedUserId = _candidateSingleTalkUserId;
                    SpeakerVerificationStatus deniedStatus = _candidateDeniedStatus;
                    SpeakerVerificationReason deniedReason = _candidateDeniedReason;
                    bool wakeupReplay = _skipSingleTalkForWakeupReplay;
                    string? wakeupUserId = _wakeupReplayUserId;
                    WakeupFollowUp followUp = _candidateWakeupFollowUp;
                    ClearCandidateAuthorizationState();

                    if (singleTalkVerdictReady)
                    {
                        preResolved = MapSingleTalkStatus(singleTalkStatus, gateDeniedStatus);
                        preResolvedUserId = singleTalkStatus == BargeInSpeakerGateStatus.Match ? gateMatchedUserId : null;
                        deniedStatus = gateDeniedStatus;
                        deniedReason = gateDeniedReason;
                        deps.SpeakerGate.Reset();
                    }

                    if (preResolved == TurnAuthorizationStatus.Authorized
                        && !IsContinuousConversationUserAllowed(state, preResolvedUserId))
                    {
                        preResolved = TurnAuthorizationStatus.DeniedMismatch;
                        preResolvedUserId = null;
                        deniedStatus = SpeakerVerificationStatus.Mismatch;
                        deniedReason = SpeakerVerificationReason.MajorityMismatch;
                    }

                    if (preResolved is TurnAuthorizationStatus.DeniedMismatch or TurnAuthorizationStatus.DeniedInsufficientEvidence or TurnAuthorizationStatus.DeniedUnavailable)
                    {
                        if (followUp.IsValid)
                            ConsumeWakeupFollowUp(followUp.Id);
                        deps.Candidates.Clear();
                        deps.SpeakerGate.Reset();
                        engine.PublishSpeakerRejected(SpeakerRejectionStage.SingleTalk, deniedStatus, deniedReason);
                        return;
                    }

                    AudioSegment initialSegment = deps.Candidates.TakePendingSegmentAndClear();
                    TurnAuthorizationStatus startAuth = preResolved ?? EnsureSingleTalkCandidate(wakeupReplay);
                    string? activeUserId;
                    TurnUserAuthSource authSource;
                    if (startAuth == TurnAuthorizationStatus.PendingSpeaker)
                    {
                        activeUserId = null;
                        authSource = TurnUserAuthSource.None;
                    }
                    else if (!deps.IdentityRequired)
                    {
                        activeUserId = deps.UserSlots.DefaultUserId;
                        authSource = TurnUserAuthSource.DefaultSlot;
                    }
                    else if (preResolved == TurnAuthorizationStatus.Authorized)
                    {
                        activeUserId = preResolvedUserId;
                        authSource = TurnUserAuthSource.SingleTalkVoiceprint;
                    }
                    else if (wakeupReplay && deps.UserSlots.ContainsUser(wakeupUserId))
                    {
                        activeUserId = wakeupUserId;
                        authSource = TurnUserAuthSource.WakeupVoiceprint;
                    }
                    else
                    {
                        activeUserId = ResolveNonSingleTalkUserId();
                        if (!deps.UserSlots.ContainsUser(activeUserId))
                        {
                            if (followUp.IsValid)
                                ConsumeWakeupFollowUp(followUp.Id);
                            deps.Candidates.Clear();
                            deps.SpeakerGate.Reset();
                            engine.PublishSpeakerRejected(
                                SpeakerRejectionStage.SingleTalk,
                                SpeakerVerificationStatus.Unavailable,
                                SpeakerVerificationReason.NotReady);
                            return;
                        }
                        authSource = TurnUserAuthSource.SingleTalkVoiceprint;
                    }

                    StartListeningTurn(
                        decision.TurnId,
                        startAuth,
                        activeUserId,
                        authSource,
                        clearCandidates: false,
                        initialSegment,
                        _currentAdmissionEpoch,
                        _currentUtteranceId,
                        followUp);
                    return;

                case SpeakingDecisionKind.ConfirmedBargeIn when decision.OldState == AssistantState.Thinking:
                    ClearCandidateAuthorizationState();
                    deps.SpeakerGate.Reset();
                    string? bargeInUserId = deps.IdentityRequired ? gateMatchedUserId : deps.UserSlots.DefaultUserId;
                    if (deps.IdentityRequired && !deps.UserSlots.ContainsUser(bargeInUserId))
                    {
                        engine.PublishSpeakerRejected(
                            SpeakerRejectionStage.BargeIn,
                            SpeakerVerificationStatus.Unavailable,
                            SpeakerVerificationReason.NotReady);
                        return;
                    }
                    if (deps.IdentityRequired && !IsContinuousConversationUserAllowed(state, bargeInUserId))
                    {
                        engine.PublishSpeakerRejected(SpeakerRejectionStage.BargeIn, SpeakerVerificationStatus.Mismatch, SpeakerVerificationReason.MajorityMismatch);
                        return;
                    }
                    TurnUserAuthSource bargeInAuth = deps.IdentityRequired ? TurnUserAuthSource.BargeInVoiceprint : TurnUserAuthSource.DefaultSlot;
                    if (bargeIn.HandleThinkingBargeIn(decision, bargeInUserId, bargeInAuth) is { } bargeInSession)
                        _ = deps.SpeechIngress.AttachDirectSession(bargeInSession, _currentAdmissionEpoch, _currentUtteranceId);
                    return;
            }
        }
        else if (state.TurnId > 0 && state.ConversationState is (AssistantState.Listening or AssistantState.Recognizing))
        {
            if (!(singleTalkVerdictReady && singleTalkStatus != BargeInSpeakerGateStatus.Match))
            {
                if (!deps.Recognition.TryAdvanceAudio(state.TurnId, in segment))
                    ReportRecognitionQueueOverflow(state.TurnId);
            }
        }

        if (singleTalkVerdictReady)
        {
            if (engine.CurrentState.ConversationState == AssistantState.Idle && deps.Candidates.IsCandidateActive)
            {
                _candidateSingleTalkAuthorization = MapSingleTalkStatus(singleTalkStatus, gateDeniedStatus);
                _candidateSingleTalkUserId = singleTalkStatus == BargeInSpeakerGateStatus.Match ? gateMatchedUserId : null;
                _candidateDeniedStatus = gateDeniedStatus;
                _candidateDeniedReason = gateDeniedReason;
                deps.SpeakerGate.Reset();
            }
            else
            {
                _ = ApplySingleTalkVerdict(singleTalkStatus, gateDeniedStatus, gateMatchedUserId, gateDeniedReason, resetGate: true);
            }
        }
    }

    private void HandleSpeechEndedEntry(TimeSpan duration, bool endpointObservationApplied)
    {
        ClearCandidateAuthorizationState();
        if (endpointObservationApplied)
        {
            deps.SpeakerGate.Reset();
            return;
        }

        if (deps.NearEnd?.HasActiveCapture == true)
        {
            deps.NearEnd.ObserveEndpointSpeechEnded(captureCommittedAfterEndpoint: true);
            deps.SpeakerGate.Reset();
            return;
        }

        deps.NearEnd?.ObserveEndpointSpeechEnded();
        if (IgnoreDuringPlaybackStartupGuard("OnSpeechEnded"))
        {
            deps.SpeakerGate.Reset();
            return;
        }

        if (deps.Candidates.IsAwaitingSpeaker && deps.SpeakerGate.IsIdentityRequired)
        {
            deps.SpeakerGate.CompleteInput(duration);
            return;
        }

        TurnState state = engine.CurrentState;
        if (deps.SpeakerGate.ActivePurpose == SpeakerVerificationPurpose.SingleTalk &&
            state.ConversationState is (AssistantState.Listening or AssistantState.Recognizing) &&
            state.Authorization == TurnAuthorizationStatus.PendingSpeaker &&
            !deps.Candidates.IsCandidateActive)
        {
            deps.SpeakerGate.CompleteInput(duration);
            HandleSpeechEndedCore(duration);
            return;
        }

        deps.SpeakerGate.Reset();
        HandleSpeechEndedCore(duration);
    }

    private void HandleSpeechEndedCore(TimeSpan duration)
    {
        TurnState state = engine.CurrentState;
        if (deps.Candidates.TryDiscardOnSpeechEnded(duration, out SpeechEndedDecision discarded))
        {
            if (discarded.TurnId != 0)
                deps.NearEnd?.StopCapture(discarded.TurnId, startCooldown: true);

            if (discarded.Kind == SpeechEndedDecisionKind.DiscardedListeningCandidate)
                deps.Journal.LogDiscardedListeningCandidate(discarded);
            else if (discarded.Kind == SpeechEndedDecisionKind.DiscardedBargeInCandidate)
                deps.Journal.RecordDiscardedPlaybackCandidate(discarded, state.ConversationState);
            return;
        }

        if (state.TurnId <= 0 || state.ConversationState is not (AssistantState.Listening or AssistantState.Recognizing))
            return;

        deps.SpeechIngress.ClearDirectSession(state.TurnId);
        deps.NearEnd?.StopCapture(state.TurnId, startCooldown: true);
        if (!deps.Recognition.TryMarkSpeechEnded(state.TurnId, duration, out string? readySessionId))
            return;

        if (readySessionId is null)
        {
            deps.Gate.Close();
            return;
        }

        BeginFinishRecognition(state.TurnId, readySessionId, duration);
    }

    private void BeginFinishRecognition(long turnId, string sessionId, TimeSpan speechDuration)
    {
        TurnState state = engine.CurrentState;
        deps.SpeechIngress.ClearDirectSession(turnId);

        if (!state.IsPlaybackBargeIn &&
            state.ConversationState == AssistantState.Listening &&
            TurnStateMachine.TryRecognitionReady(state, turnId, out TurnState recognizing))
        {
            _ = engine.CommitStateAndPublish(recognizing);
        }

        deps.Gate.Close();
        deps.Candidates.Clear();

        long operationId = deps.Mailbox.NextOperationId();
        CancellationToken runToken = deps.Lifecycle.Token;
        deps.Tasks.Schedule("recognition.finish", turnId, () => FinishRecognitionCoreAsync(turnId, operationId, sessionId, speechDuration, runToken));
    }

    private async Task FinishRecognitionCoreAsync(long turnId, long operationId, string sessionId, TimeSpan speechDuration, CancellationToken runToken)
    {
        try
        {
            RecognitionOutcome outcome = await deps.Recognition.FinishAsync(turnId, sessionId, speechDuration, runToken).ConfigureAwait(false);
            if (outcome.AlreadyPublished)
                return;

            ControlMessage message = outcome.Kind switch
            {
                RecognitionOutcomeKind.Completed or RecognitionOutcomeKind.Empty =>
                    ControlMessage.RecognitionCompleted(turnId, operationId, outcome.Text, outcome.SpeechDuration),
                RecognitionOutcomeKind.Cancelled =>
                    ControlMessage.RecognitionFailed(turnId, operationId, new AssistantFailure("VBX-ASR-CANCEL", "recognition", "recognition", "cancelled")),
                RecognitionOutcomeKind.Failed =>
                    ControlMessage.RecognitionFailed(turnId, operationId, outcome.Failure),
                _ => throw new ArgumentOutOfRangeException(nameof(outcome), outcome.Kind, null),
            };
            _ = await deps.Mailbox.EnqueueAsync(message, runToken).ConfigureAwait(false);
        }
        catch (OperationCanceledException) when (runToken.IsCancellationRequested)
        {
        }
        finally
        {
            deps.Recognition.ReleaseTurn(turnId);
        }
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
        TurnState previous = engine.CurrentState;
        if (!TurnStateMachine.TryStartListening(previous, turnId, authorization, out TurnState listening, activeUserId, authSource))
            return;

        if (wakeupFollowUp.IsValid)
        {
            ConsumeWakeupFollowUp(wakeupFollowUp.Id);
            _activeTurnWakeupTurnId = turnId;
            _activeTurnWakeupFollowUp = wakeupFollowUp;
        }
        else
        {
            _activeTurnWakeupTurnId = 0;
            _activeTurnWakeupFollowUp = default;
        }

        bool speakerResolved = authorization != TurnAuthorizationStatus.PendingSpeaker;
        deps.Slots.BeginTurn(turnId);
        if (activeUserId is not null)
        {
            ActiveUserChangeReason reason = authSource switch
            {
                TurnUserAuthSource.WakeupVoiceprint => ActiveUserChangeReason.Wakeup,
                TurnUserAuthSource.SingleTalkVoiceprint => ActiveUserChangeReason.SingleTalk,
                _ => ActiveUserChangeReason.Initialized,
            };
            _ = engine.CommitStateWithUserChangeAndPublish(listening, reason, notifyWakeupActivity: speakerResolved);
        }
        else
        {
            _ = engine.CommitStateAndPublish(listening, notifyWakeupActivity: speakerResolved);
        }
        if (clearCandidates)
        {
            deps.Gate.Open();
            deps.Candidates.Clear();
            ClearCandidateAuthorizationState();
        }

        RecognitionSession? session = engine.StartRecognitionTurn(turnId, initialSegment);
        if (session is not null && speakerResolved)
            _ = deps.SpeechIngress.AttachDirectSession(session, admissionEpoch, utteranceId);
    }

    private ControlVerdict CommitRecognizedTurn(long turnId, string text, TimeSpan speechDuration)
    {
        TurnState previous = engine.CurrentState;
        string? userId = deps.IdentityRequired ? previous.ActiveUserId : (previous.ActiveUserId ?? deps.UserSlots.DefaultUserId);
        if (deps.IdentityRequired && !deps.UserSlots.ContainsUser(userId))
        {
            engine.PublishSpeakerRejected(SpeakerRejectionStage.SingleTalk, SpeakerVerificationStatus.Unavailable, SpeakerVerificationReason.NotReady);
            CompleteTurnWithoutResponse(turnId);
            return new ControlVerdict(Accepted: true, StateChanged: true);
        }

        WakeupFollowUp activeWakeup = _activeTurnWakeupTurnId == turnId ? _activeTurnWakeupFollowUp : default;
        ClearActiveTurnWakeupMetadata(turnId);

        string effectiveUserId = userId ?? deps.UserSlots.DefaultUserId;
        // Only apply wake-word normalization & Wakeup trigger when this turn belongs to the same user who woke up;
        // a different user taking over after the seamless auth window must never inherit the original wake word.
        bool isOwnWakeupFollowUp = activeWakeup.IsValid
            && (!deps.IdentityRequired || string.Equals(effectiveUserId, activeWakeup.UserId, StringComparison.Ordinal));
        if (isOwnWakeupFollowUp && AsrTextNormalizer.ShouldNormalizeWakeupFollowUpText(text, activeWakeup.Keyword))
        {
            if (deps.Logger.IsEnabled(LogLevel.Debug))
            {
                deps.Logger.LogDebug(
                    "唤醒随访识别结果为空或仅含唤醒词尾音，已归一化为标准唤醒词: turnId={TurnId}, rawText=\"{RawText}\", keyword=\"{Keyword}\"。",
                    turnId,
                    text,
                    activeWakeup.Keyword);
            }
            text = activeWakeup.Keyword;
        }

        ConversationTurnTriggerKind triggerKind =
            previous.IsPlaybackBargeIn || previous.AuthSource is TurnUserAuthSource.BargeInFastDtd or TurnUserAuthSource.BargeInVoiceprint
                ? ConversationTurnTriggerKind.BargeIn
                : previous.AuthSource == TurnUserAuthSource.WakeupVoiceprint || isOwnWakeupFollowUp
                    ? ConversationTurnTriggerKind.Wakeup
                    : ConversationTurnTriggerKind.Normal;

        if (!TurnStateMachine.TryRecognitionCompleted(previous, turnId, out TurnState thinking))
            return ControlVerdict.Rejected;

        engine.CommitStateOnly(thinking);
        // EO-03 & EO-06: UserSpoke strictly precedes StateChanged(Recognizing/Listening -> Thinking).
        PublishUserSpoke(effectiveUserId, text, speechDuration);
        deps.Events.PublishStateChanged(previous.ConversationState, AssistantState.Thinking);
        response.StartResponse(turnId, effectiveUserId, text, triggerKind);
        return new ControlVerdict(Accepted: true, StateChanged: true);
    }

    private string? ResolveNonSingleTalkUserId()
    {
        if (!deps.IdentityRequired)
            return deps.UserSlots.DefaultUserId;
        // Benchmark speaker-purpose overrides may disable SingleTalk for synthetic bootstrap turns
        // when exactly one enrolled speaker exists; never fall back to the nonexistent "default" slot.
        if (!deps.SpeakerGate.IsSingleTalkEffective && deps.UserSlots.RegisteredUsers.Count == 1)
            return deps.UserSlots.RegisteredUsers[0].UserId;
        return null;
    }

    private void PublishUserSpoke(string userId, string text, TimeSpan speechDuration)
    {
        deps.Events.PublishUserSpoke(new UserSpokeEventArgs
        {
            Text = text,
            SpeechDuration = speechDuration,
            Speaker = deps.UserSlots.ResolveSpeakerInfo(userId),
        });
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

        TurnState current = engine.CurrentState;
        TurnAuthorizationStatus resolved = MapSingleTalkStatus(status, verificationStatus);
        if (resolved == TurnAuthorizationStatus.Authorized && !IsContinuousConversationUserAllowed(current, matchedUserId))
        {
            resolved = TurnAuthorizationStatus.DeniedMismatch;
            verificationStatus = SpeakerVerificationStatus.Mismatch;
            reason = SpeakerVerificationReason.MajorityMismatch;
            matchedUserId = null;
        }

        if (resetGate)
            deps.SpeakerGate.Reset();

        if (!TurnStateMachine.TryResolveSingleTalkAuthorization(current, current.TurnId, resolved, out TurnState next, matchedUserId))
            return false;

        engine.CommitStateOnly(next, notifyWakeupActivity: resolved == TurnAuthorizationStatus.Authorized);

        if (resolved == TurnAuthorizationStatus.Authorized)
        {
            // EO-23: ActiveUserChanged strictly precedes UserSpeaking / UserSpoke for the newly identified speaker.
            engine.PublishActiveUserChangedIfNeeded(current.SessionFocusUserId, next.SessionFocusUserId, ActiveUserChangeReason.SingleTalk);

            if (next.ConversationState is (AssistantState.Listening or AssistantState.Recognizing) &&
                deps.Recognition.GetActiveSession(current.TurnId) is { IsClosing: false } activeSession)
            {
                _ = deps.SpeechIngress.AttachDirectSession(activeSession, _currentAdmissionEpoch, _currentUtteranceId);
                if (activeSession.IsAcceptedByControl)
                    deps.Recognition.OpenPreview(current.TurnId, activeSession.ProviderSessionId);
            }

            if (_parkedSingleTalk is { } parked && parked.TurnId == current.TurnId)
            {
                _parkedSingleTalk = null;
                return CommitRecognizedTurn(parked.TurnId, parked.Text, parked.SpeechDuration).StateChanged;
            }

            return false;
        }

        if (_parkedSingleTalk is { } deniedParked && deniedParked.TurnId == current.TurnId)
            _parkedSingleTalk = null;

        engine.PublishSpeakerRejected(SpeakerRejectionStage.SingleTalk, verificationStatus, reason);

        deps.SpeechIngress.ClearDirectSession(current.TurnId);
        string? abandonedAsr = deps.Recognition.AbandonTurn(current.TurnId);
        if (abandonedAsr is not null)
            _ = deps.Tasks.Track(deps.Recognition.CancelSessionAsync(abandonedAsr), "recognition.cleanup-abandoned-session", current.TurnId);

        AssistantWakeMode previousWakeMode = next.WakeMode;
        bool stateChanged = CompleteTurnWithoutResponse(current.TurnId);
        if (previousWakeMode != AssistantWakeMode.WaitingForWakeWord && engine.CurrentState.WakeMode == AssistantWakeMode.WaitingForWakeWord)
        {
            deps.SpeechIngress.ResetAfterWakeupInterrupt();
            deps.CapturePipeline.ResetVad();
        }

        return stateChanged;
    }

    private bool IsContinuousConversationUserAllowed(TurnState state, string? candidateUserId)
    {
        if (!deps.IdentityRequired)
            return true;
        if (!deps.UserSlots.ContainsUser(candidateUserId))
            return false;
        if (deps.Options.Users.AllowContinuousConversationUserSwitch)
            return true;
        if (state.WakeMode == AssistantWakeMode.ContinuousConversation
            && !string.IsNullOrEmpty(state.SessionFocusUserId)
            && !string.Equals(state.SessionFocusUserId, candidateUserId, StringComparison.Ordinal))
        {
            return false;
        }
        return true;
    }

    private static TurnAuthorizationStatus MapSingleTalkStatus(BargeInSpeakerGateStatus status, SpeakerVerificationStatus verificationStatus)
        => status == BargeInSpeakerGateStatus.Match
            ? TurnAuthorizationStatus.Authorized
            : verificationStatus switch
            {
                SpeakerVerificationStatus.Mismatch => TurnAuthorizationStatus.DeniedMismatch,
                SpeakerVerificationStatus.InsufficientEvidence => TurnAuthorizationStatus.DeniedInsufficientEvidence,
                _ => TurnAuthorizationStatus.DeniedUnavailable,
            };

    private bool CompleteTurnWithoutResponse(long turnId)
    {
        ClearActiveTurnWakeupMetadata(turnId);
        TurnState current = engine.CurrentState;
        if (TurnStateMachine.TryReturnToIdle(current, turnId, out TurnState idle))
        {
            bool stateChanged = current.ConversationState != AssistantState.Idle;
            engine.CommitStateOnly(idle);
            engine.CompleteTurnAndPublishIdle(turnId, current.ConversationState, endConversationRequested: false, wasActiveTurn: true);
            return stateChanged;
        }

        engine.CompleteTurn(turnId, endConversationRequested: false, wasActiveTurn: false);
        return false;
    }

    private TurnAuthorizationStatus EnsureSingleTalkCandidate(bool wakeupReplayAuthorized)
    {
        if (!deps.SpeakerGate.IsSingleTalkEffective)
            return TurnAuthorizationStatus.NotRequired;
        if (wakeupReplayAuthorized || _skipSingleTalkForWakeupReplay)
        {
            _skipSingleTalkForWakeupReplay = false;
            return TurnAuthorizationStatus.NotRequired;
        }

        if (deps.SpeakerGate.ActivePurpose != SpeakerVerificationPurpose.SingleTalk)
            deps.SpeakerGate.BeginCandidate(SpeakerVerificationPurpose.SingleTalk);
        return TurnAuthorizationStatus.PendingSpeaker;
    }

    private void ReleaseUnattachedSession(long turnId, string sessionId)
    {
        deps.SpeechIngress.ClearDirectSession(turnId);
        deps.Recognition.ReleaseTurn(turnId);
        if (!string.IsNullOrWhiteSpace(sessionId))
            _ = deps.Tasks.Track(deps.Recognition.CancelSessionAsync(sessionId), "recognition.cleanup-unattached-session", turnId);
    }

    private void ReportRecognitionQueueOverflow(long turnId)
    {
        deps.Mailbox.TryTerminate(new AssistantFailure(
            "VBX-CTRL-020",
            "capacity",
            "recognition-audio-data-plane",
            deps.Recognition.HasAttachedSession(turnId) ? "asr-feed-queue-overflow" : "asr-pending-queue-overflow"));
    }

    private bool IgnoreDuringPlaybackStartupGuard(string eventName)
    {
        if (!deps.StartupGuard.IsActive)
            return false;

        if (deps.Logger.IsEnabled(LogLevel.Trace))
            deps.Logger.LogTrace("播放启动保护期忽略 {EventName}: remainingMs={RemainingMs}.", eventName, deps.StartupGuard.RemainingMilliseconds);
        return true;
    }

    private void ConsumeWakeupFollowUp(long followUpId)
    {
        if (followUpId <= 0)
            return;

        _lastHandledWakeupFollowUpId = Math.Max(_lastHandledWakeupFollowUpId, followUpId);
        deps.SpeechIngress.ClearWakeupFollowUp(followUpId);
    }

    private void ClearActiveTurnWakeupMetadata(long turnId)
    {
        if (turnId == 0 || _activeTurnWakeupTurnId == turnId)
        {
            _activeTurnWakeupTurnId = 0;
            _activeTurnWakeupFollowUp = default;
        }
    }

    private readonly record struct ParkedRecognition(long TurnId, string Text, TimeSpan SpeechDuration);
}
