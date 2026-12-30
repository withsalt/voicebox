using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Kernel;
using VoiceBox.Assistant.Kernel.Models;
using VoiceBox.Assistant.Kernel.Signals;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.Recognition.Controllers;
using VoiceBox.Assistant.Modules.Recognition.Formatting;
using VoiceBox.Assistant.Modules.Recognition.Models;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.TurnBoundary.Models;
using VoiceBox.Assistant.Runtime.Control.Models;
using VoiceBox.Core.Services.AudioService.Buffering;

namespace VoiceBox.Assistant.Runtime.Control.Engine;

/// <summary>
/// Owns speech boundary handling, single-talk speaker gating, ASR session lifecycle,
/// playback barge-in utterance filtering (5-line filler/echo filter), and EO-14 migrated
/// ASR-start-failure wake-word recovery.
/// </summary>
internal sealed class ListeningTurnFlow(TurnEngineDependencies deps, TurnEngine engine, BargeInTurnFlow bargeIn, ResponseTurnFlow response)
{
    private bool _skipSingleTalkForWakeupReplay;
    private TurnAuthorizationStatus? _candidateSingleTalkAuthorization;
    private ParkedRecognition? _parkedSingleTalk;
    private long _currentAdmissionEpoch;
    private long _currentUtteranceId;

    public void ResetSessionTracking()
    {
        _parkedSingleTalk = null;
        _skipSingleTalkForWakeupReplay = false;
        _candidateSingleTalkAuthorization = null;
        _currentAdmissionEpoch = 0;
        _currentUtteranceId = 0;
    }

    public ControlVerdict HandleSpeechStarted(bool endpointObservationApplied, long admissionEpoch, bool wakeupReplayAuthorized, long utteranceId)
    {
        if (!deps.SpeechIngress.IsCurrentAdmissionEpoch(admissionEpoch))
        {
            deps.SpeechIngress.SettlePendingSpeechStart(utteranceId);
            return ControlVerdict.Rejected;
        }

        _currentAdmissionEpoch = admissionEpoch;
        _currentUtteranceId = utteranceId;
        HandleSpeechStartedCore(endpointObservationApplied, wakeupReplayAuthorized, admissionEpoch, utteranceId);
        deps.SpeechIngress.SettlePendingSpeechStart(utteranceId);
        DrainSpeechIngressAudio(utteranceId);
        return new ControlVerdict(Accepted: true, StateChanged: false);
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
        _skipSingleTalkForWakeupReplay = false;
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
            return new ControlVerdict(Accepted: hadCandidate, StateChanged: false);

        deps.SpeechIngress.ClearDirectSession(state.TurnId);
        string? abandonedAsr = deps.Recognition.AbandonTurn(state.TurnId);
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
            bool stateChanged = ApplySingleTalkVerdict(verdict.Status, verdict.VerificationStatus, resetGate: false);
            return new ControlVerdict(Accepted: true, StateChanged: stateChanged);
        }

        SpeakingDecision decision = deps.Candidates.ResolveSpeakerGate(verdict.Status, engine.CurrentState.NextTurnOrdinal);
        if (decision.Kind == SpeakingDecisionKind.RejectedBySpeaker)
        {
            deps.Logger.LogDebug("barge-in 候选未通过本人说话人验证，保持当前回复: state={State}, samples={Samples}.", decision.OldState, decision.CandidateSamples);
            return ControlVerdict.Rejected;
        }

        if (decision.Kind == SpeakingDecisionKind.ConfirmedBargeIn && decision.OldState == AssistantState.Thinking)
        {
            RecognitionSession? session = bargeIn.HandleThinkingBargeIn(decision);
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
        _candidateSingleTalkAuthorization = null;
        _skipSingleTalkForWakeupReplay = false;

        if (wasActive)
            engine.CompleteTurnAndPublishIdle(turnId, previousState, endConversationRequested: false, wasActiveTurn: true);

        return new ControlVerdict(Accepted: true, StateChanged: stateChanged);
    }

    private void HandleSpeechStartedCore(bool endpointObservationApplied, bool wakeupReplayAuthorized, long admissionEpoch, long utteranceId)
    {
        if (endpointObservationApplied || deps.NearEnd?.HasActiveCapture == true)
            return;
        if (IgnoreDuringPlaybackStartupGuard("OnSpeechStarted"))
            return;

        TurnState state = engine.CurrentState;
        if (state.WakeMode == AssistantWakeMode.WaitingForWakeWord && !wakeupReplayAuthorized)
            return;

        ClearCandidateAuthorizationState();

        SpeechStartedDecision decision = deps.Candidates.ObserveSpeechStarted(deps.NearEnd is not null, state.NextTurnOrdinal);
        switch (decision.Kind)
        {
            case SpeechStartedDecisionKind.ListeningCandidate:
                if (wakeupReplayAuthorized)
                {
                    _skipSingleTalkForWakeupReplay = true;
                    if (deps.Logger.IsEnabled(LogLevel.Debug))
                        deps.Logger.LogDebug("初次唤醒回放已通过 Wakeup 声纹认证，跳过 SingleTalk 身份复核: turnId={TurnId}。", decision.TurnId);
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
                    ? EnsureSingleTalkCandidate(wakeupReplayAuthorized)
                    : TurnAuthorizationStatus.NotRequired;
                if (deps.Logger.IsEnabled(LogLevel.Debug))
                    deps.Logger.LogDebug("VAD 监听到用户说话: turnId={TurnId}, 直接进入 Listening 并启动 ASR。", decision.TurnId);
                StartListeningTurn(decision.TurnId, startAuth, clearCandidates: true, AudioSegment.Empty, admissionEpoch, utteranceId);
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
        bool singleTalkVerdictReady = false;
        BargeInSpeakerGateStatus singleTalkStatus = BargeInSpeakerGateStatus.Pending;
        SpeakerVerificationStatus singleTalkDeniedStatus = SpeakerVerificationStatus.Unavailable;
        if (deps.SpeakerGate.ActivePurpose == SpeakerVerificationPurpose.SingleTalk)
        {
            if (speakerStatus != BargeInSpeakerGateStatus.Pending)
            {
                singleTalkVerdictReady = true;
                singleTalkStatus = speakerStatus;
                singleTalkDeniedStatus = deps.SpeakerGate.LastDeniedStatus;
            }
            speakerStatus = BargeInSpeakerGateStatus.Match;
        }

        TurnState state = engine.CurrentState;
        if (deps.Candidates.TryObserveCandidateSegment(in segment, speakerStatus, state.NextTurnOrdinal, out SpeakingDecision decision))
        {
            switch (decision.Kind)
            {
                case SpeakingDecisionKind.RejectedBySpeaker:
                    _candidateSingleTalkAuthorization = null;
                    deps.SpeakerGate.Reset();
                    return;

                case SpeakingDecisionKind.ConfirmedListening:
                    TurnAuthorizationStatus? preResolved = _candidateSingleTalkAuthorization;
                    _candidateSingleTalkAuthorization = null;
                    if (singleTalkVerdictReady)
                    {
                        preResolved = MapSingleTalkStatus(singleTalkStatus, singleTalkDeniedStatus);
                        deps.SpeakerGate.Reset();
                    }

                    if (preResolved is TurnAuthorizationStatus.DeniedMismatch or TurnAuthorizationStatus.DeniedInsufficientEvidence or TurnAuthorizationStatus.DeniedUnavailable)
                    {
                        deps.Candidates.Clear();
                        deps.SpeakerGate.Reset();
                        return;
                    }

                    AudioSegment initialSegment = deps.Candidates.TakePendingSegmentAndClear();
                    TurnAuthorizationStatus startAuth = preResolved ?? EnsureSingleTalkCandidate(wakeupReplayAuthorized: false);
                    StartListeningTurn(decision.TurnId, startAuth, clearCandidates: false, initialSegment, _currentAdmissionEpoch, _currentUtteranceId);
                    return;

                case SpeakingDecisionKind.ConfirmedBargeIn when decision.OldState == AssistantState.Thinking:
                    _candidateSingleTalkAuthorization = null;
                    deps.SpeakerGate.Reset();
                    if (bargeIn.HandleThinkingBargeIn(decision) is { } bargeInSession)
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
                _candidateSingleTalkAuthorization = MapSingleTalkStatus(singleTalkStatus, singleTalkDeniedStatus);
                deps.SpeakerGate.Reset();
            }
            else
            {
                _ = ApplySingleTalkVerdict(singleTalkStatus, singleTalkDeniedStatus, resetGate: true);
            }
        }
    }

    private void HandleSpeechEndedEntry(TimeSpan duration, bool endpointObservationApplied)
    {
        _skipSingleTalkForWakeupReplay = false;
        _candidateSingleTalkAuthorization = null;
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
        bool clearCandidates,
        AudioSegment initialSegment,
        long admissionEpoch,
        long utteranceId)
    {
        if (!TurnStateMachine.TryStartListening(engine.CurrentState, turnId, authorization, out TurnState listening))
            return;

        bool speakerResolved = authorization != TurnAuthorizationStatus.PendingSpeaker;
        deps.Slots.BeginTurn(turnId);
        _ = engine.CommitStateAndPublish(listening, notifyWakeupActivity: speakerResolved);
        if (clearCandidates)
        {
            deps.Gate.Open();
            deps.Candidates.Clear();
            _skipSingleTalkForWakeupReplay = false;
        }

        RecognitionSession? session = engine.StartRecognitionTurn(turnId, initialSegment);
        if (session is not null && speakerResolved)
            _ = deps.SpeechIngress.AttachDirectSession(session, admissionEpoch, utteranceId);
    }

    private ControlVerdict CommitRecognizedTurn(long turnId, string text, TimeSpan speechDuration)
    {
        TurnState previous = engine.CurrentState;
        if (!TurnStateMachine.TryRecognitionCompleted(previous, turnId, out TurnState thinking))
            return ControlVerdict.Rejected;

        engine.CommitStateOnly(thinking);
        // EO-03 & EO-06: UserSpoke strictly precedes StateChanged(Recognizing/Listening -> Thinking).
        PublishUserSpoke(text, speechDuration);
        deps.Events.PublishStateChanged(previous.ConversationState, AssistantState.Thinking);
        response.StartResponse(turnId, text);
        return new ControlVerdict(Accepted: true, StateChanged: true);
    }

    private void PublishUserSpoke(string text, TimeSpan speechDuration)
    {
        deps.Events.PublishUserSpoke(new UserSpokeEventArgs
        {
            Text = text,
            SpeechDuration = speechDuration,
        });
    }

    private bool ApplySingleTalkVerdict(BargeInSpeakerGateStatus status, SpeakerVerificationStatus verificationStatus, bool resetGate)
    {
        if (status == BargeInSpeakerGateStatus.Pending)
            return false;

        TurnState current = engine.CurrentState;
        TurnAuthorizationStatus resolved = MapSingleTalkStatus(status, verificationStatus);

        if (resetGate)
            deps.SpeakerGate.Reset();

        if (!TurnStateMachine.TryResolveSingleTalkAuthorization(current, current.TurnId, resolved, out TurnState next))
            return false;

        engine.CommitStateOnly(next, notifyWakeupActivity: resolved == TurnAuthorizationStatus.Authorized);

        if (resolved == TurnAuthorizationStatus.Authorized)
        {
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

    private readonly record struct ParkedRecognition(long TurnId, string Text, TimeSpan SpeechDuration);
}
