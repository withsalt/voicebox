using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Kernel;
using VoiceBox.Assistant.Kernel.Extensions;
using VoiceBox.Assistant.Kernel.Models;
using VoiceBox.Assistant.Kernel.Signals;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.Recognition.Formatting;
using VoiceBox.Assistant.Modules.Recognition.Models;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.TurnBoundary.Models;
using VoiceBox.Assistant.Runtime.Control.Models;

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

    public void ResetSessionTracking()
    {
        _parkedSingleTalk = null;
        _skipSingleTalkForWakeupReplay = false;
        _candidateSingleTalkAuthorization = null;
    }

    public ControlVerdict HandleSpeechStarted(bool endpointObservationApplied, long admissionEpoch, bool wakeupReplayAuthorized)
    {
        if (!deps.SpeechIngress.IsCurrentAdmissionEpoch(admissionEpoch))
        {
            deps.SpeechIngress.SettlePendingSpeechStart(admissionEpoch);
            return ControlVerdict.Rejected;
        }

        HandleSpeechStartedCore(endpointObservationApplied, wakeupReplayAuthorized);
        deps.SpeechIngress.SettlePendingSpeechStart(admissionEpoch);
        DrainSpeechIngressAudio();
        return new ControlVerdict(Accepted: true, StateChanged: false, PublicationSequence: 0);
    }

    public ControlVerdict HandleSpeechAudioAvailable()
    {
        deps.SpeechIngress.ReleaseAudioDrainSchedule();
        DrainSpeechIngressAudio();
        if (deps.SpeechIngress.HasDeferredSpeakingAudio)
            deps.SpeechIngress.ScheduleDeferredSpeakingDrain();
        return ControlVerdict.Rejected;
    }

    public ControlVerdict HandleSpeechEnded(TimeSpan duration, bool endpointObservationApplied, long admissionEpoch)
    {
        if (!deps.SpeechIngress.IsCurrentAdmissionEpoch(admissionEpoch))
            return ControlVerdict.Rejected;

        if (!endpointObservationApplied)
            DrainSpeechIngressAudio();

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

    public ControlVerdict HandleSpeakerGateResolved(long operationId)
    {
        if (!deps.SpeakerGateHost.TryTakeObservation(
            operationId,
            out SpeakerVerificationPurpose purpose,
            out BargeInSpeakerGateStatus status,
            out SpeakerVerificationStatus verificationStatus,
            out TimeSpan? pendingSpeechEnd))
        {
            return ControlVerdict.Rejected;
        }

        if (purpose == SpeakerVerificationPurpose.SingleTalk)
        {
            ApplySingleTalkVerdict(status, verificationStatus, resetGate: false);
            return new ControlVerdict(Accepted: true, StateChanged: false, PublicationSequence: 0);
        }

        SpeakingDecision decision = deps.Candidates.ResolveSpeakerGate(status, engine.CurrentState.NextTurnOrdinal);
        if (decision.Kind == SpeakingDecisionKind.RejectedBySpeaker)
        {
            deps.Logger.LogDebug("barge-in 候选未通过本人说话人验证，保持当前回复: state={State}, samples={Samples}.", decision.OldState, decision.ConfirmedCandidateSamples);
            return ControlVerdict.Rejected;
        }

        if (decision.Kind == SpeakingDecisionKind.ConfirmedBargeIn && decision.OldState == AssistantState.Thinking)
        {
            bargeIn.HandleThinkingBargeIn(decision, BargeInTriggerSource.Vad);
            if (pendingSpeechEnd is { } duration)
                HandleSpeechEndedCore(duration);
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

        List<float[]> bootstrapAudio = [];
        if (deps.Slots.TryTakeInitialPreRoll(turnId, out List<float[]> preRoll))
            bootstrapAudio.AddRange(preRoll);
        deps.Candidates.DrainPendingAudioInto(bootstrapAudio);

        bool attached = deps.Recognition.TryAttachCaptureSession(
            turnId,
            sessionId,
            bootstrapAudio,
            out bool speechAlreadyEnded,
            out TimeSpan speechDuration,
            out bool capacityOverflow);
        if (!attached)
        {
            ReleaseUnattachedSession(turnId, sessionId);
            if (capacityOverflow)
                ReportRecognitionQueueOverflow(turnId);
            return ControlVerdict.Rejected;
        }

        long pubSeq = 0;
        // Normal listening transitions eagerly to Recognizing when ASR opens; playback barge-in keeps
        // Listening until the utterance endpoint arrives so Speaking -> Listening stays accurate.
        if (!state.IsPlaybackBargeIn && TurnStateMachine.TryRecognitionReady(state, turnId, out TurnState recognizing))
            pubSeq = engine.CommitStateAndPublish(recognizing);

        deps.Logger.LogDebug("ASR 会话已启动: {SessionId}", sessionId);
        // EO-21: For playback barge-in, Accepted was already enqueued to FIFO publisher in Step 4 of BargeInTurnFlow.
        deps.Recognition.OpenPreview(turnId, sessionId);

        if (speechAlreadyEnded)
            BeginFinishRecognition(turnId, sessionId, speechDuration);

        return new ControlVerdict(Accepted: true, StateChanged: pubSeq != 0, PublicationSequence: pubSeq);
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
            deps.Logger.LogDebug("单讲识别结果已暂存, 等待说话人裁决: turnId={TurnId}, text=\"{Text}\"。", turnId, text);
            return new ControlVerdict(Accepted: true, StateChanged: false, PublicationSequence: 0);
        }

        if (state.Authorization.IsDenied())
        {
            CompleteTurnWithoutResponse(turnId);
            return new ControlVerdict(Accepted: true, StateChanged: true, PublicationSequence: 0);
        }

        // Playback barge-in utterance filter (5-line replacement for BargeInRecognitionOutcomeCoordinator).
        if (state.IsPlaybackBargeIn)
        {
            bool meaningful = AsrTextNormalizer.IsMeaningfulPlaybackBargeInText(text);
            PlaybackTextEchoMatch echoMatch = meaningful ? deps.EchoGuard.Match(text) : default;
            if (!meaningful || echoMatch.IsMatch)
            {
                string reason = echoMatch.IsMatch ? "playback-echo-text" : string.IsNullOrEmpty(text) ? "empty" : "filler";
                deps.Logger.LogDebug("播放期打断整句文本无效, 不生成新回复: turnId={TurnId}, reason={Reason}.", turnId, reason);
                CompleteTurnWithoutResponse(turnId);
                return new ControlVerdict(Accepted: true, StateChanged: true, PublicationSequence: 0);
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

        _ = deps.Recognition.CommitCaptureStartFailure(turnId);
        deps.Recognition.ReleaseCaptureTurn(turnId);
        if (_parkedSingleTalk is { } parked && parked.TurnId == turnId)
            _parkedSingleTalk = null;

        if (!isCurrentListeningTurn)
            return ControlVerdict.Rejected;

        bool wasPlaybackBargeIn = current.IsPlaybackBargeIn;
        bool wasActive = false;
        long pubSeq = 0;

        if (TurnStateMachine.TryReturnToIdle(current, turnId, out TurnState idle))
        {
            wasActive = true;
            pubSeq = engine.CommitStateAndPublish(idle);
        }

        if (wasPlaybackBargeIn)
            deps.NearEnd?.StopCapture(turnId, startCooldown: true);

        deps.Candidates.Clear();
        deps.SpeakerGate.Reset();
        _candidateSingleTalkAuthorization = null;
        _skipSingleTalkForWakeupReplay = false;

        if (wasActive)
            engine.CompleteTurn(turnId, endConversationRequested: false, wasActiveTurn: true);

        return new ControlVerdict(Accepted: true, StateChanged: pubSeq != 0, PublicationSequence: pubSeq);
    }

    private void HandleSpeechStartedCore(bool endpointObservationApplied, bool wakeupReplayAuthorized)
    {
        if (endpointObservationApplied || deps.NearEnd?.GetProcessingState().HasActiveCapture == true)
            return;
        if (IgnoreDuringPlaybackStartupGuard("OnSpeechStarted"))
            return;

        TurnState state = engine.CurrentState;
        _candidateSingleTalkAuthorization = null;
        // Bug #7 fix: fast path (MinDurationMs==0 && MinRms==0) now forwards wakeupReplayAuthorized.
        if (state.ConversationState == AssistantState.Idle && deps.Options.Listening.MinDurationMs == 0 && deps.Options.Listening.MinRms == 0)
        {
            long turnId = state.NextTurnOrdinal;
            TurnAuthorizationStatus auth = EnsureSingleTalkCandidate(wakeupReplayAuthorized);
            deps.Logger.LogDebug("VAD 监听到用户说话: turnId={TurnId}, 直接进入 Listening 并启动 ASR。", turnId);
            StartListeningTurn(turnId, auth, clearCandidates: true);
            return;
        }

        SpeechStartedDecision decision = deps.Candidates.ObserveSpeechStarted(deps.NearEnd is not null, state.NextTurnOrdinal);
        switch (decision.Kind)
        {
            case SpeechStartedDecisionKind.ListeningCandidate:
                if (wakeupReplayAuthorized)
                {
                    _skipSingleTalkForWakeupReplay = true;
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
                StartListeningTurn(decision.TurnId, startAuth, clearCandidates: true);
                return;
        }
    }

    private void DrainSpeechIngressAudio()
    {
        while (deps.SpeechIngress.TryReadAdmittedAudio(out float[] audio))
            HandleSpeakingChunk(audio);
    }

    private void HandleSpeakingChunk(float[] audio)
    {
        if (audio.Length == 0 || deps.NearEnd?.GetProcessingState().HasActiveCapture == true)
            return;
        if (IgnoreDuringPlaybackStartupGuard("OnSpeaking"))
            return;

        BargeInSpeakerGateStatus speakerStatus = deps.SpeakerGate.Evaluate(audio);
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
        SpeakingDecision decision = deps.Candidates.TryObserveCandidateAudio(audio, speakerStatus, state.NextTurnOrdinal, out SpeakingDecision candidateDecision)
            ? candidateDecision
            : deps.Recognition.ObserveCaptureAudio(state.TurnId, state.ConversationState, audio);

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

                if (preResolved is { } preAuth && preAuth.IsDenied())
                {
                    deps.Candidates.Clear();
                    deps.SpeakerGate.Reset();
                    return;
                }

                TurnAuthorizationStatus startAuth = preResolved ?? EnsureSingleTalkCandidate(wakeupReplayAuthorized: false);
                StartListeningTurn(decision.TurnId, startAuth, clearCandidates: false);
                deps.Candidates.TryMarkConfirmed(SpeechCandidateKind.Listening);
                return;

            case SpeakingDecisionKind.ConfirmedBargeIn when decision.OldState == AssistantState.Thinking:
                _candidateSingleTalkAuthorization = null;
                deps.SpeakerGate.Reset();
                bargeIn.HandleThinkingBargeIn(decision, BargeInTriggerSource.Vad);
                return;

            case SpeakingDecisionKind.FeedAsr when decision.AsrSessionId is not null:
                if (!deps.Recognition.TryFeedAudio(decision.TurnId, audio))
                    ReportRecognitionQueueOverflow(decision.TurnId);
                break;

            case SpeakingDecisionKind.RecognitionQueueOverflow:
                ReportRecognitionQueueOverflow(decision.TurnId);
                break;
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
                ApplySingleTalkVerdict(singleTalkStatus, singleTalkDeniedStatus, resetGate: true);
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

        if (deps.NearEnd?.GetProcessingState().HasActiveCapture == true)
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
        SpeechEndedDecision decision = deps.Candidates.TryDiscardOnSpeechEnded(duration, out SpeechEndedDecision discarded)
            ? discarded
            : deps.Recognition.ObserveCaptureSpeechEnded(state.TurnId, state.ConversationState, duration);

        if (decision.TurnId != 0)
            deps.NearEnd?.StopCapture(decision.TurnId, startCooldown: true);

        switch (decision.Kind)
        {
            case SpeechEndedDecisionKind.DiscardedListeningCandidate:
                deps.Journal.LogDiscardedListeningCandidate(decision);
                return;
            case SpeechEndedDecisionKind.DiscardedBargeInCandidate:
                deps.Journal.RecordDiscardedPlaybackCandidate(decision, state.ConversationState);
                return;
            case SpeechEndedDecisionKind.None:
                return;
            case SpeechEndedDecisionKind.WaitingForAsrStart:
                deps.Gate.Close();
                return;
            case SpeechEndedDecisionKind.ReadyForRecognition when decision.AsrSessionId is not null:
                BeginFinishRecognition(decision.TurnId, decision.AsrSessionId, decision.SpeechDuration);
                return;
        }
    }

    private void BeginFinishRecognition(long turnId, string sessionId, TimeSpan speechDuration)
    {
        TurnState state = engine.CurrentState;
        if (state.TurnId != turnId || !deps.Recognition.CanEnterCaptureRecognizing(turnId, sessionId, state.ConversationState))
        {
            if (deps.StateStore.IsCurrentTurn(turnId) && deps.Lifecycle.CanOpenInput)
                deps.Gate.Open();
            _ = deps.Tasks.Track(deps.Recognition.CancelSessionAsync(sessionId), "recognition.cleanup-abandoned-session", turnId);
            return;
        }

        if (!state.IsPlaybackBargeIn && state.ConversationState == AssistantState.Listening && TurnStateMachine.TryRecognitionReady(state, turnId, out TurnState recognizing))
            _ = engine.CommitStateAndPublish(recognizing);

        deps.Gate.Close();
        _ = deps.Recognition.CommitEnterCaptureRecognizing(turnId, sessionId);
        deps.Candidates.Clear();
        deps.Slots.SetSpeechDuration(turnId, speechDuration);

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
            deps.Recognition.ReleaseCaptureTurn(turnId);
        }
    }

    private void StartListeningTurn(long turnId, TurnAuthorizationStatus authorization, bool clearCandidates)
    {
        if (!TurnStateMachine.TryStartListening(engine.CurrentState, turnId, authorization, out TurnState listening))
            return;

        deps.Slots.BeginTurn(turnId, isPlaybackBargeIn: false);
        _ = engine.CommitStateAndPublish(listening, notifyWakeupActivity: authorization == TurnAuthorizationStatus.NotRequired);
        if (clearCandidates)
        {
            deps.Gate.Open();
            deps.Candidates.Clear();
            _skipSingleTalkForWakeupReplay = false;
        }

        engine.PrepareRecognitionTurn(turnId);
    }

    private ControlVerdict CommitRecognizedTurn(long turnId, string text, TimeSpan speechDuration)
    {
        TurnState previous = engine.CurrentState;
        if (!TurnStateMachine.TryRecognitionCompleted(previous, turnId, out TurnState thinking))
            return ControlVerdict.Rejected;

        engine.CommitStateOnly(thinking);
        // EO-03 & EO-06: UserSpoke strictly precedes StateChanged(Recognizing/Listening -> Thinking).
        PublishUserSpoke(text, speechDuration);
        long pubSeq = deps.Events.PublishStateChanged(previous.ConversationState, AssistantState.Thinking);
        response.StartResponse(turnId, text);
        return new ControlVerdict(Accepted: true, StateChanged: true, PublicationSequence: pubSeq);
    }

    private void PublishUserSpoke(string text, TimeSpan speechDuration)
    {
        deps.Events.PublishUserSpoke(new UserSpokeEventArgs
        {
            Text = text,
            SpeechDuration = speechDuration,
        });
    }

    private void ApplySingleTalkVerdict(BargeInSpeakerGateStatus status, SpeakerVerificationStatus verificationStatus, bool resetGate)
    {
        if (status == BargeInSpeakerGateStatus.Pending)
            return;

        TurnState current = engine.CurrentState;
        TurnAuthorizationStatus resolved = MapSingleTalkStatus(status, verificationStatus);

        if (resetGate)
            deps.SpeakerGate.Reset();

        if (!TurnStateMachine.TryResolveSingleTalkAuthorization(current, current.TurnId, resolved, out TurnState next))
            return;

        engine.CommitStateOnly(next, notifyWakeupActivity: resolved == TurnAuthorizationStatus.Authorized);

        if (_parkedSingleTalk is { } parked && parked.TurnId == current.TurnId)
        {
            _parkedSingleTalk = null;
            if (resolved == TurnAuthorizationStatus.Authorized)
                _ = CommitRecognizedTurn(parked.TurnId, parked.Text, parked.SpeechDuration);
            else
                CompleteTurnWithoutResponse(parked.TurnId);
        }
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

    private void CompleteTurnWithoutResponse(long turnId)
    {
        if (TurnStateMachine.TryReturnToIdle(engine.CurrentState, turnId, out TurnState idle))
        {
            _ = engine.CommitStateAndPublish(idle);
            engine.CompleteTurn(turnId, endConversationRequested: false, wasActiveTurn: true);
        }
        else
        {
            engine.CompleteTurn(turnId, endConversationRequested: false, wasActiveTurn: false);
        }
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
        deps.Recognition.ReleaseCaptureTurn(turnId);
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
        int remainingMs = deps.StartupGuard.RemainingMilliseconds;
        if (remainingMs <= 0)
            return false;

        if (deps.Logger.IsEnabled(LogLevel.Trace))
            deps.Logger.LogTrace("播放启动保护期忽略 {EventName}: remainingMs={RemainingMs}.", eventName, remainingMs);
        return true;
    }

    private readonly record struct ParkedRecognition(long TurnId, string Text, TimeSpan SpeechDuration);
}
