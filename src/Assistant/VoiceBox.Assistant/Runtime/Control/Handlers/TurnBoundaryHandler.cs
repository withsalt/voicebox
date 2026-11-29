using Microsoft.Extensions.Logging;
using System.Diagnostics;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Kernel.Models;
using VoiceBox.Assistant.Kernel.Signals;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.BargeIn.Controllers;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.Recognition.Contracts;
using VoiceBox.Assistant.Modules.Recognition.Controllers;
using VoiceBox.Assistant.Modules.Speaker.Controllers;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.TurnBoundary.Models;
using VoiceBox.Assistant.Runtime.Contracts;
using VoiceBox.Assistant.Runtime.Control.Contracts;
using VoiceBox.Assistant.Runtime.Control.Controllers;
using VoiceBox.Assistant.Runtime.Control.Models;
using VoiceBox.Assistant.Runtime.Control.State;
using VoiceBox.Assistant.Runtime.Gates;

namespace VoiceBox.Assistant.Runtime.Control.Handlers;

/// <summary>
/// Control-plane handler for speech boundary facts (SpeechStarted, Speaking audio, SpeechEnded,
/// SpeakerGateResolved, and active near-end drain completion). Commits listening transitions
/// linearly via <see cref="TurnCommitter"/> and delegates confirmed barge-in, recognition start
/// and single-talk authorization directly along the acyclic control-plane DAG.
/// </summary>
internal sealed class TurnBoundaryHandler
{
    private readonly ITurnStateView _turnState;
    private readonly TurnStateProjection _projection;
    private readonly TurnCommitter _commit;
    private readonly SpeechCandidateOwner _candidates;
    private readonly RecognitionTurnOwner _recognitionTurn;
    private readonly BargeInValidationTurnOwner _validation;
    private readonly IRecognitionAudioFeeder _recognitionAudio;
    private readonly VadSpeakerGateCoordinator _speakerGate;
    private readonly BargeInDiagnosticsCoordinator _diagnostics;
    private readonly IPlaybackStartupGuardView _startupGuard;
    private readonly InputGate _gate;
    private readonly AssistantAudioFormat _audioFormat;
    private readonly VoiceAssistantListeningOptions _listeningOptions;
    private readonly AssistantControlIngress _terminalFaults;
    private readonly NearEndDataPlane? _nearEnd;
    private readonly BargeInHandler _bargeIn;
    private readonly RecognitionHandler _recognition;
    private readonly SingleTalkAuthorizationHandler _singleTalk;
    private readonly ILogger _logger;

    public TurnBoundaryHandler(
        ITurnStateView turnState,
        TurnStateProjection projection,
        TurnCommitter commit,
        SpeechCandidateOwner candidates,
        RecognitionTurnOwner recognitionTurn,
        BargeInValidationTurnOwner validation,
        IRecognitionAudioFeeder recognitionAudio,
        VadSpeakerGateCoordinator speakerGate,
        BargeInDiagnosticsCoordinator diagnostics,
        IPlaybackStartupGuardView startupGuard,
        InputGate gate,
        AssistantAudioFormat audioFormat,
        VoiceAssistantListeningOptions listeningOptions,
        AssistantControlIngress terminalFaults,
        NearEndDataPlane? nearEnd,
        BargeInHandler bargeIn,
        RecognitionHandler recognition,
        SingleTalkAuthorizationHandler singleTalk,
        ILogger logger)
    {
        _turnState = turnState ?? throw new ArgumentNullException(nameof(turnState));
        _projection = projection ?? throw new ArgumentNullException(nameof(projection));
        _commit = commit ?? throw new ArgumentNullException(nameof(commit));
        _candidates = candidates ?? throw new ArgumentNullException(nameof(candidates));
        _recognitionTurn = recognitionTurn ?? throw new ArgumentNullException(nameof(recognitionTurn));
        _validation = validation ?? throw new ArgumentNullException(nameof(validation));
        _recognitionAudio = recognitionAudio ?? throw new ArgumentNullException(nameof(recognitionAudio));
        _speakerGate = speakerGate ?? throw new ArgumentNullException(nameof(speakerGate));
        _diagnostics = diagnostics ?? throw new ArgumentNullException(nameof(diagnostics));
        _startupGuard = startupGuard ?? throw new ArgumentNullException(nameof(startupGuard));
        _gate = gate ?? throw new ArgumentNullException(nameof(gate));
        _audioFormat = audioFormat ?? throw new ArgumentNullException(nameof(audioFormat));
        _listeningOptions = listeningOptions ?? throw new ArgumentNullException(nameof(listeningOptions));
        _terminalFaults = terminalFaults ?? throw new ArgumentNullException(nameof(terminalFaults));
        _nearEnd = nearEnd;
        _bargeIn = bargeIn ?? throw new ArgumentNullException(nameof(bargeIn));
        _recognition = recognition ?? throw new ArgumentNullException(nameof(recognition));
        _singleTalk = singleTalk ?? throw new ArgumentNullException(nameof(singleTalk));
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
    }

    private ActiveNearEndProcessingState NearEndState => _nearEnd?.GetProcessingState() ?? default;

    public void HandleSpeechStarted(bool endpointObservationApplied, long operationId, bool wakeupReplayAuthorized = false)
    {
        if (endpointObservationApplied || NearEndState.HasActiveCapture)
            return;
        if (IgnoreDuringPlaybackStartupGuard("OnSpeechStarted"))
            return;

        if (_projection.Current == AssistantState.Idle && _listeningOptions.MinDurationMs == 0 && _listeningOptions.MinRms == 0)
        {
            long turnId = _turnState.NextTurnOrdinal;
            TurnAuthorizationStatus authorization = _singleTalk.EnsureCandidate();
            _logger.LogDebug(
                "VAD 监听到用户说话: turnId={TurnId}, 直接进入 Listening 并启动 ASR (identity={IdentityMode})。",
                turnId,
                DescribeSingleTalkMode(authorization));
            CommitAndApplyStartListening(TurnSignal.SpeechStarted(turnId, operationId, authorization: authorization), turnId);
            return;
        }

        SpeechStartedDecision decision = ObserveSpeechStarted();
        switch (decision.Kind)
        {
            case SpeechStartedDecisionKind.ListeningCandidate:
                // The single-talk identity query starts at the utterance onset so the located range
                // covers the candidate audio as well; the Kernel turn opens only on confirmation.
                if (wakeupReplayAuthorized)
                {
                    _singleTalk.MarkReplayCandidateSkipped();
                    _logger.LogDebug("初次唤醒回放已通过 Wakeup 声纹认证，本次回放候选跳过 SingleTalk 身份复核: turnId={TurnId}。", decision.TurnId);
                }
                else
                {
                    _singleTalk.EnsureCandidate();
                }

                _logger.LogDebug(
                    "VAD 监听到候选语音: turnId={TurnId}, state={State}, 等待音频门槛确认 (minDurationMs={MinDurationMs}, minRms={MinRms:F4}).",
                    decision.TurnId,
                    decision.CurrentState,
                    _listeningOptions.MinDurationMs,
                    _listeningOptions.MinRms);
                return;

            case SpeechStartedDecisionKind.BargeInCandidate:
                // KWS enabled: the candidate's own speaker Match is required before it may
                // interrupt; KWS disabled: the gate is a pass-through (NotRequired).
                _speakerGate.BeginCandidate(SpeakerVerificationPurpose.BargeInCommand);
                _logger.LogDebug(
                    "收到 barge-in 候选语音, 等待音频门槛确认 (identity={IdentityMode}).",
                    _speakerGate.IsIdentityRequired ? "pending-speaker" : "not-required:kws-disabled");
                return;

            case SpeechStartedDecisionKind.Ignored:
                _logger.LogDebug("忽略 OnSpeechStarted: 当前状态 {State} 不接受新语音。", decision.CurrentState);
                return;
        }

        TurnAuthorizationStatus startAuthorization = decision.OldState == AssistantState.Idle
            ? _singleTalk.EnsureCandidate(wakeupReplayAuthorized)
            : TurnAuthorizationStatus.NotRequired;
        _logger.LogDebug(
            "VAD 监听到用户说话: turnId={TurnId}, state={OldState}->{NewState}, 直接进入 Listening 并启动 ASR (identity={IdentityMode})。",
            decision.TurnId,
            decision.OldState,
            AssistantState.Listening,
            DescribeSingleTalkMode(startAuthorization));
        CommitAndApplyStartListening(TurnSignal.SpeechStarted(decision.TurnId, operationId, authorization: startAuthorization), decision.TurnId);
    }

    public void HandleSpeaking(float[] audio, long operationId)
    {
        if (audio.Length == 0)
            return;
        if (NearEndState.HasActiveCapture)
        {
            // Endpoint VAD facts are captured synchronously in the ingress. This queued
            // control-plane replay can lag behind OnSpeechEnded; reapplying it here would
            // incorrectly reopen an endpoint that has already completed.
            return;
        }

        if (IgnoreDuringPlaybackStartupGuard("OnSpeaking"))
            return;

        BargeInSpeakerGateStatus speakerGateStatus = _speakerGate.Evaluate(audio);
        bool hasSingleTalkVerdict = false;
        TurnSignal singleTalkSignal = default;
        if (_speakerGate.ActivePurpose == SpeakerVerificationPurpose.SingleTalk)
        {
            // Single talk verifies in parallel with the ASR feed: the verdict is recorded on the
            // pending turn, and the audio still reaches the recognition session unconditionally.
            hasSingleTalkVerdict = _singleTalk.TryPrepareVerdict(speakerGateStatus, operationId, resetGate: true, out singleTalkSignal);
            speakerGateStatus = BargeInSpeakerGateStatus.Match;
        }

        SpeakingDecision decision = ObserveAudio(audio, speakerGateStatus);
        switch (decision.Kind)
        {
            case SpeakingDecisionKind.RejectedBySpeaker:
                _logger.LogDebug(
                    "command-denied-{Status}: VAD barge-in 候选未通过当前窗口说话人验证，保持当前回复: state={State}, samples={Samples}.",
                    _speakerGate.LastDeniedStatus,
                    decision.OldState,
                    decision.ConfirmedCandidateSamples);
                _speakerGate.Reset();
                return;

            case SpeakingDecisionKind.ConfirmedListening:
                CommitAndApplyConfirmedListening(TurnSignal.SpeechStarted(decision.TurnId, operationId, authorization: _singleTalk.EnsureCandidate()), decision);
                return;

            case SpeakingDecisionKind.ConfirmedBargeIn:
                {
                    BargeInIdentityContext identity = CreateIdentityContext();
                    _speakerGate.Reset();
                    _bargeIn.HandleConfirmedBargeIn(decision, BargeInTriggerSource.Vad, initialAudio: null, identity);
                    return;
                }

            case SpeakingDecisionKind.FeedAsr when decision.AsrSessionId is not null:
                if (!_recognitionAudio.TryFeedAudio(decision.TurnId, audio))
                    ReportRecognitionQueueOverflow(decision.TurnId);
                break;

            case SpeakingDecisionKind.RecognitionQueueOverflow:
                ReportRecognitionQueueOverflow(decision.TurnId);
                break;
        }

        if (hasSingleTalkVerdict)
            _singleTalk.CommitPreparedVerdict(in singleTalkSignal);
    }

    public void HandleSpeakerGateResolved(SpeakerVerificationPurpose purpose, BargeInSpeakerGateStatus status, TimeSpan? pendingSpeechEnd, long operationId)
    {
        if (purpose == SpeakerVerificationPurpose.SingleTalk)
        {
            // The endpoint verdict of the single-talk candidate: the gate already retired the
            // candidate when it submitted the verdict, so nothing is reset here.
            _singleTalk.ResolveVerdict(status, operationId, resetGate: false);
            return;
        }

        SpeakingDecision decision = _candidates.ResolveSpeakerGate(status, _turnState.NextTurnOrdinal);
        if (decision.Kind == SpeakingDecisionKind.None)
            return;
        if (decision.Kind == SpeakingDecisionKind.RejectedBySpeaker)
        {
            _logger.LogDebug("barge-in 候选未通过本人说话人验证，保持当前回复: state={State}, samples={Samples}.", decision.OldState, decision.ConfirmedCandidateSamples);
            return;
        }

        if (decision.Kind != SpeakingDecisionKind.ConfirmedBargeIn)
            return;

        _bargeIn.HandleConfirmedBargeIn(decision, BargeInTriggerSource.Vad, initialAudio: null, CreateIdentityContext());
        if (pendingSpeechEnd is { } duration)
            HandleSpeechEndedCore(duration);
    }

    public void HandleSpeechEnded(TimeSpan duration, bool endpointObservationApplied)
    {
        _singleTalk.ClearReplayCandidateSkip();
        if (endpointObservationApplied)
        {
            _speakerGate.Reset();
            return;
        }

        if (NearEndState.HasActiveCapture)
        {
            _nearEnd!.ObserveEndpointSpeechEnded(captureCommittedAfterEndpoint: true);
            _speakerGate.Reset();
            return;
        }

        _nearEnd?.ObserveEndpointSpeechEnded();
        if (IgnoreDuringPlaybackStartupGuard("OnSpeechEnded"))
        {
            _speakerGate.Reset();
            return;
        }

        if (_candidates.IsAwaitingSpeaker && _speakerGate.IsIdentityRequired)
        {
            // SpeechEnded arrived first: keep the endpoint and wait the bounded speaker deadline.
            // ASR text never substitutes for the verdict.
            _speakerGate.CompleteInput(duration);
            return;
        }

        if (_speakerGate.ActivePurpose == SpeakerVerificationPurpose.SingleTalk &&
            _singleTalk.IsSingleTalkTurnPending() &&
            !_candidates.IsCandidateActive)
        {
            // The utterance ended while its owner verdict is still pending: the whole-utterance ASR
            // finish and the bounded speaker wait now run in parallel; the recognition result is
            // parked until the verdict arrives through the gate observation.
            _speakerGate.CompleteInput(duration);
            HandleSpeechEndedCore(duration);
            return;
        }

        _speakerGate.Reset();
        HandleSpeechEndedCore(duration);
    }

    public void HandleActiveNearEndSpeechDrainCompleted(long turnId, TimeSpan duration)
    {
        // The interruption is accepted at authorization time while the data-plane drain may still
        // be completing. Only a turn that still owns its interruption context may be closed by the
        // capture-end fact.
        if (_bargeIn.IsValidating(turnId))
            HandleSpeechEndedCore(duration);
    }

    private void HandleSpeechEndedCore(TimeSpan duration)
    {
        SpeechEndedDecision decision = ObserveSpeechEnded(duration);
        if (decision.TurnId != 0)
            _nearEnd?.StopCapture(decision.TurnId, startCooldown: true);

        switch (decision.Kind)
        {
            case SpeechEndedDecisionKind.DiscardedListeningCandidate:
                // 未达监听门槛: 视为回声残差/环境噪声, 静默丢弃, 不刷新连续对话活跃时间。
                _diagnostics.LogDiscardedListeningCandidate(decision);
                return;

            case SpeechEndedDecisionKind.DiscardedBargeInCandidate:
                _diagnostics.RecordDiscardedPlaybackCandidate(decision, _turnState.ConversationState);
                return;

            // None (迟到/孤立的结束事件) 不算用户活动。
            case SpeechEndedDecisionKind.None:
                return;
        }

        if (decision.Kind == SpeechEndedDecisionKind.WaitingForAsrStart)
        {
            _gate.Close();
            _logger.LogDebug("用户语音结束, 等待 ASR 会话启动: turnId={TurnId}, durationMs={DurationMs:F0}.", decision.TurnId, decision.SpeechDuration.TotalMilliseconds);
            return;
        }

        if (decision.Kind != SpeechEndedDecisionKind.ReadyForRecognition || decision.AsrSessionId is null)
            return;

        _logger.LogDebug(
            "用户语音结束, 准备开始识别: turnId={TurnId}, sessionId={SessionId}, durationMs={DurationMs:F0}.",
            decision.TurnId,
            decision.AsrSessionId,
            decision.SpeechDuration.TotalMilliseconds);
        _recognition.BeginRecognition(decision.TurnId, decision.AsrSessionId, decision.SpeechDuration);
    }

    private void CommitAndApplyStartListening(TurnSignal signal, long turnId)
    {
        KernelCommitResult kernel = _commit.CommitRequired(signal, "speech-started");
        if (!kernel.Accepted)
            return;

        _gate.Open();
        if (!_turnState.IsCurrentTurn(turnId) || _turnState.ConversationState != AssistantState.Listening)
            throw new InvalidOperationException("Kernel listening turn projection is not current.");

        _recognitionTurn.PrepareTurn();
        _validation.ClearOwnership();
        _candidates.Clear();
        _singleTalk.ClearReplayCandidateSkip();
    }

    private void CommitAndApplyConfirmedListening(TurnSignal signal, SpeakingDecision decision)
    {
        KernelCommitResult kernel = _commit.CommitRequired(signal, "confirmed-listening");
        if (!kernel.Accepted)
            return;

        // Idle 态监听候选通过门槛: 此刻才算真实用户语音, 进入 Listening 并启动 ASR。
        // 候选期间累积的音频已由候选所有者保留, ASR session 就绪后补喂。
        if (decision.TurnId <= 0 || !_candidates.CanMarkConfirmed(SpeechCandidateKind.Listening))
            throw new InvalidOperationException("Confirmed listening observation could not be committed after Kernel acceptance.");

        _recognitionTurn.PrepareTurn();
        _validation.ClearOwnership();
        _candidates.TryMarkConfirmed(SpeechCandidateKind.Listening);

        _logger.LogDebug(
            "确认监听到用户说话: turnId={TurnId}, total={Samples} samples ({DurationMs:F0}ms), rms={Rms:F4}; confirm={ConfirmSamples} samples ({ConfirmDurationMs:F0}ms), rms={ConfirmRms:F4}; threshold=minDurationMs={MinDurationMs}, minRms={MinRms:F4}.",
            decision.TurnId,
            decision.ConfirmedCandidateSamples,
            _audioFormat.SamplesToMilliseconds(decision.ConfirmedCandidateSamples),
            decision.ConfirmedCandidateRms,
            decision.ConfirmedConfirmationSamples,
            _audioFormat.SamplesToMilliseconds(decision.ConfirmedConfirmationSamples),
            decision.ConfirmedConfirmationRms,
            decision.ConfirmationMinDurationMs,
            decision.ConfirmationMinRms);
    }

    private SpeechStartedDecision ObserveSpeechStarted()
    {
        if (_validation.HasValidation)
        {
            AssistantState state = _turnState.ConversationState;
            return new SpeechStartedDecision(SpeechStartedDecisionKind.Ignored, state, state, _validation.ValidationTurnId);
        }

        return _candidates.ObserveSpeechStarted(_nearEnd is not null, _turnState.NextTurnOrdinal);
    }

    private SpeakingDecision ObserveAudio(float[] audio, BargeInSpeakerGateStatus speakerGateStatus)
        => _candidates.TryObserveCandidateAudio(audio, speakerGateStatus, _turnState.NextTurnOrdinal, out SpeakingDecision candidateDecision)
            ? candidateDecision
            : _recognitionTurn.ObserveAudio(audio);

    private SpeechEndedDecision ObserveSpeechEnded(TimeSpan duration)
        => _candidates.TryDiscardOnSpeechEnded(duration, out SpeechEndedDecision discarded)
            ? discarded
            : _recognitionTurn.ObserveSpeechEnded(duration);

    private BargeInIdentityContext CreateIdentityContext()
        => _speakerGate.IsIdentityRequired ? BargeInIdentityContext.AuthorizedSpeaker(candidateId: 0) : BargeInIdentityContext.NotRequired;

    private static string DescribeSingleTalkMode(TurnAuthorizationStatus authorization)
        => authorization == TurnAuthorizationStatus.PendingSpeaker ? "pending-speaker:single-talk" : "not-required";

    private void ReportRecognitionQueueOverflow(long turnId)
    {
        _terminalFaults.TryTerminate(
            new AssistantFailure(
                "VBX-CTRL-020",
                "capacity",
                "recognition-audio-data-plane",
                _recognitionAudio.HasAttachedSession(turnId) ? "asr-feed-queue-overflow" : "asr-pending-queue-overflow"),
            Stopwatch.GetTimestamp(),
            out _);
    }

    private bool IgnoreDuringPlaybackStartupGuard(string eventName)
    {
        int remainingMs = _startupGuard.RemainingMilliseconds;
        if (remainingMs <= 0)
            return false;

        if (_logger.IsEnabled(LogLevel.Trace))
            _logger.LogTrace("播放启动保护期忽略 {EventName}: remainingMs={RemainingMs}.", eventName, remainingMs);
        return true;
    }
}
