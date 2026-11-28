using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Kernel.Signals;
using VoiceBox.Assistant.Modules.BargeIn.Controllers;
using VoiceBox.Assistant.Modules.Recognition.Contracts;
using VoiceBox.Assistant.Modules.Recognition.Controllers;
using VoiceBox.Assistant.Modules.Recognition.Models;
using VoiceBox.Assistant.Runtime.Control.Contracts;
using VoiceBox.Assistant.Runtime.Control.Models;
using VoiceBox.Assistant.Runtime.Control.State;
using VoiceBox.Assistant.Runtime.Gates;
using VoiceBox.Assistant.Runtime.Lifecycle.Controllers;
using VoiceBox.Assistant.Runtime.Lifecycle.Models;
using VoiceBox.Assistant.Runtime.TurnContext;

namespace VoiceBox.Assistant.Runtime.Control.Handlers;

/// <summary>
/// Control-plane handler for recognition session startup, recognizing transition, completion
/// gating, and ASR start-failure unwind. Reaches the recognition capability module strictly
/// through <see cref="IRecognitionSessionControl"/>.
/// </summary>
internal sealed class RecognitionHandler
{
    private readonly IRecognitionSessionControl _recognition;
    private readonly RecognitionTurnOwner _recognitionTurn;
    private readonly ITurnStateView _turnState;
    private readonly TurnContextStore _turnContexts;
    private readonly ControlOperationRegistry _operations;
    private readonly TurnCommitter _commit;
    private readonly DeferredRecognitionLedger _deferred;
    private readonly BargeInHandler _bargeIn;
    private readonly SingleTalkAuthorizationHandler _singleTalk;
    private readonly NearEndDataPlane? _nearEnd;
    private readonly AssistantTaskSupervisor _tasks;
    private readonly RuntimeRunScope _runScope;
    private readonly InputGate _gate;
    private readonly ILogger _logger;
    // Null exactly when barge-in is not installed; a validation turn is then unreachable.
    private readonly BargeInRecognitionOutcomeCoordinator? _recognitionOutcome;

    public RecognitionHandler(
        IRecognitionSessionControl recognition,
        RecognitionTurnOwner recognitionTurn,
        ITurnStateView turnState,
        TurnContextStore turnContexts,
        ControlOperationRegistry operations,
        TurnCommitter commit,
        DeferredRecognitionLedger deferred,
        BargeInHandler bargeIn,
        SingleTalkAuthorizationHandler singleTalk,
        NearEndDataPlane? nearEnd,
        AssistantTaskSupervisor tasks,
        RuntimeRunScope runScope,
        InputGate gate,
        ILogger logger,
        BargeInRecognitionOutcomeCoordinator? recognitionOutcome = null)
    {
        _recognition = recognition ?? throw new ArgumentNullException(nameof(recognition));
        _recognitionTurn = recognitionTurn ?? throw new ArgumentNullException(nameof(recognitionTurn));
        _turnState = turnState ?? throw new ArgumentNullException(nameof(turnState));
        _turnContexts = turnContexts ?? throw new ArgumentNullException(nameof(turnContexts));
        _operations = operations ?? throw new ArgumentNullException(nameof(operations));
        _commit = commit ?? throw new ArgumentNullException(nameof(commit));
        _deferred = deferred ?? throw new ArgumentNullException(nameof(deferred));
        _bargeIn = bargeIn ?? throw new ArgumentNullException(nameof(bargeIn));
        _singleTalk = singleTalk ?? throw new ArgumentNullException(nameof(singleTalk));
        _nearEnd = nearEnd;
        _tasks = tasks ?? throw new ArgumentNullException(nameof(tasks));
        _runScope = runScope ?? throw new ArgumentNullException(nameof(runScope));
        _gate = gate ?? throw new ArgumentNullException(nameof(gate));
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
        _recognitionOutcome = recognitionOutcome;
    }

    public Task StartAudioPump(CancellationToken cancellationToken)
        => Track(_recognition.StartAudioPump(cancellationToken), "recognition.audio-feed-pump", ownerTurnId: null);

    public ValueTask DrainAudioAsync() => _recognition.DrainAudioAsync();

    public Task CleanupAbandonedSessionAsync(string sessionId) => _recognition.CancelSessionAsync(sessionId);

    public string? TakeAbandonedSession() => _recognitionTurn.TakeActiveSessionAndClearPending();

    public void ResetSessionTracking()
    {
        _deferred.Clear();
        _singleTalk.ClearParked();
    }

    /// <summary>
    /// Attaches a started provider session, commits RecognitionSessionReady when not suppressed
    /// by validation/deferred readiness, attaches TurnContext, and immediately finishes recognition
    /// if SpeechEnded already raced session startup.
    /// </summary>
    public ControlSignalOutcome HandleSessionStarted(AssistantSignal signal, ControlEnvelope envelope)
    {
        string sessionId = signal.Text ?? string.Empty;
        bool recognitionReadyWasDeferred = _deferred.IsDeferred(signal.TurnId);
        bool attached = _recognitionTurn.TryAttachStartedSession(signal.TurnId, sessionId, out bool speechAlreadyEnded, out TimeSpan speechDuration);
        bool isValidationTurn = _bargeIn.IsValidating(signal.TurnId);

        if (!attached)
        {
            _deferred.TakeDeferred(signal.TurnId);
            _recognition.ReleaseCaptureTurn(signal.TurnId);
            if (!string.IsNullOrWhiteSpace(sessionId))
            {
                Track(_recognition.CancelSessionAsync(sessionId), "recognition.cleanup-unattached-session", signal.TurnId);
            }

            return ControlSignalOutcome.Rejected;
        }

        KernelCommitResult kernel = default;
        if (!isValidationTurn && !recognitionReadyWasDeferred)
        {
            TurnSignal readySignal = TurnSignal.RecognitionSessionReady(signal.TurnId, signal.OperationId)
                .WithSourceMetadata(
                    signal.SourceSequence != 0 ? signal.SourceSequence : envelope.IngressSequence,
                    signal.SourceTimestamp != 0 ? signal.SourceTimestamp : envelope.SourceTimestamp);
            kernel = _commit.TryCommit(readySignal);
        }

        _deferred.TakeDeferred(signal.TurnId);

        bool sessionAccepted = isValidationTurn || recognitionReadyWasDeferred || kernel.Accepted;
        if (!sessionAccepted)
        {
            _recognition.ReleaseCaptureTurn(signal.TurnId);
            return ControlSignalOutcome.Rejected;
        }

        if (!_turnContexts.TryAttachAsrSession(signal.TurnId, signal.OperationId, sessionId))
        {
            _recognition.ReleaseCaptureTurn(signal.TurnId);
            Track(_recognition.CancelSessionAsync(sessionId), "recognition.cleanup-untracked-session", signal.TurnId);
            return new ControlSignalOutcome(sessionAccepted, false, kernel.PublicationSequence);
        }

        _logger.LogDebug("ASR 会话已启动: {SessionId}", sessionId);
        // Open streaming preview strictly in Stage 3 Apply after Kernel acceptance and TurnContext
        // attachment. Validation turns defer opening until ApplyValidationAccepted (EO-21) unless
        // validation was already accepted before ASR startup completed.
        if (!isValidationTurn || _turnState.IsCurrentTurn(signal.TurnId))
            _recognition.OpenPreview(signal.TurnId, sessionId);
        if (speechAlreadyEnded)
            BeginRecognition(signal.TurnId, sessionId, speechDuration);

        return new ControlSignalOutcome(sessionAccepted, false, kernel.PublicationSequence);
    }

    public ControlSignalOutcome HandleRecognitionCompleted(AssistantSignal signal, ControlEnvelope envelope)
    {
        RecognitionCompletionGate gate = _singleTalk.ObserveCompletionGate(signal.TurnId);
        _deferred.TakeDeferred(signal.TurnId);
        if (gate != RecognitionCompletionGate.Proceed)
        {
            _singleTalk.HandleGatedCompletion(signal, gate);
            return ControlSignalOutcome.AcceptedOnly;
        }

        TurnSignal completed = TurnSignal.RecognitionCompleted(
                signal.TurnId,
                signal.OperationId,
                signal.Text ?? string.Empty,
                TimeSpan.FromTicks(signal.DurationTicks))
            .WithSourceMetadata(
                signal.SourceSequence != 0 ? signal.SourceSequence : envelope.IngressSequence,
                signal.SourceTimestamp != 0 ? signal.SourceTimestamp : envelope.SourceTimestamp);
        return ControlSignalOutcome.FromKernel(_commit.TryCommit(completed));
    }

    public ControlSignalOutcome HandleRecognitionFailed(AssistantSignal signal, ControlEnvelope envelope)
    {
        TurnSignal failed = TurnSignal.RecognitionFailed(signal.TurnId, signal.OperationId, signal.Failure)
            .WithSourceMetadata(
                signal.SourceSequence != 0 ? signal.SourceSequence : envelope.IngressSequence,
                signal.SourceTimestamp != 0 ? signal.SourceTimestamp : envelope.SourceTimestamp);
        _ = _commit.TryCommit(failed);

        UnwindAsrStartFailure(signal.TurnId, _runScope.Token);
        return ControlSignalOutcome.AcceptedOnly;
    }

    public void BeginRecognition(long turnId, string asrSessionId, TimeSpan speechDuration)
    {
        AssistantState conversationState = _turnState.ConversationState;
        if (!_recognitionTurn.CanEnterRecognizing(turnId, asrSessionId, out bool isValidationTurn))
        {
            _logger.LogDebug("忽略 OnSpeechEnded: 当前状态非 Listening。");
            _bargeIn.ForgetDecisionContext(turnId);
            if ((_turnState.IsCurrentTurn(turnId) || _bargeIn.IsValidating(turnId)) && _runScope.CanOpenInput)
                _gate.Open();
            Track(_recognition.CancelSessionAsync(asrSessionId), "recognition.cleanup-abandoned-session", turnId);
            return;
        }

        if (isValidationTurn)
        {
            // An interruption turn can only exist when barge-in is installed. Fail deterministically
            // rather than dereferencing an unbound runner.
            BargeInRecognitionOutcomeCoordinator recognitionOutcome = _recognitionOutcome
                ?? throw new InvalidOperationException("A playback interruption turn was observed without an installed barge-in recognition outcome runner.");
            _gate.Close();
            if (!_recognitionTurn.CommitEnterRecognizing(turnId, asrSessionId, isValidationTurn: true))
                throw new InvalidOperationException("Interruption recognition observation could not be committed.");

            _bargeIn.ClearValidationPendingAudio();
            _bargeIn.ClearCandidates();
            Track(
                Task.Run(() => recognitionOutcome.RunRecognitionOutcomeAsync(turnId, asrSessionId, speechDuration, _runScope.Token), _runScope.Token),
                "recognition.barge-in-outcome",
                turnId);
            return;
        }

        if (conversationState == AssistantState.Listening)
        {
            KernelCommitResult readyKernel = _commit.CommitRequired(
                TurnSignal.RecognitionSessionReady(turnId, _operations.NextOperationId()),
                "recognition-SessionReady");
            if (!readyKernel.Accepted)
            {
                ReleaseAbandonedRecognition(turnId, asrSessionId);
                return;
            }
        }

        _gate.Close();
        if (!_recognitionTurn.CommitEnterRecognizing(turnId, asrSessionId, isValidationTurn: false))
        {
            throw new InvalidOperationException("Recognition observation could not be committed after session-ready acceptance.");
        }

        _bargeIn.ClearCandidates();
        CommitSpeechEnded(turnId, asrSessionId, speechDuration);
    }

    private void CommitSpeechEnded(long turnId, string asrSessionId, TimeSpan speechDuration)
    {
        if (!_recognition.TryGetProviderSession(turnId, out _, out string? attachedSessionId) ||
            !StringComparer.Ordinal.Equals(attachedSessionId, asrSessionId))
        {
            _bargeIn.ForgetDecisionContext(turnId);
            Track(_recognition.CancelSessionAsync(asrSessionId), "recognition.cleanup-abandoned-session", turnId);
            return;
        }

        KernelCommitResult endedKernel = _commit.CommitRequired(
            TurnSignal.SpeechEnded(turnId, _operations.NextOperationId(), speechDuration, asrSessionId),
            "recognition-SpeechEnded");
        if (!endedKernel.Accepted)
        {
            ReleaseAbandonedRecognition(turnId, asrSessionId);
            return;
        }

        _turnContexts.TrySetRecognitionMetadata(turnId, rawText: null, speechDuration);
    }

    private void UnwindAsrStartFailure(long turnId, CancellationToken cancellationToken)
    {
        bool isValidationTurn = _bargeIn.IsValidating(turnId);
        AssistantState restored;
        if (isValidationTurn)
        {
            if (!_bargeIn.TryGetAsrStartFailure(turnId, out restored))
                return;
        }
        else
        {
            if (!_recognitionTurn.CanObserveActiveAsrStartFailure(turnId))
                return;
            restored = AssistantState.Idle;
        }

        bool alreadyAccepted = isValidationTurn && _turnState.IsCurrentTurn(turnId);
        bool needsRejectionSignal = isValidationTurn && !alreadyAccepted;
        if (needsRejectionSignal)
        {
            KernelCommitResult rejectKernel = _commit.TryCommit(TurnSignal.InterruptionResolved(
                turnId,
                _operations.NextOperationId(),
                accepted: false,
                reason: "asr-start-failed",
                restoreState: restored));
            if (!rejectKernel.Accepted)
                return;
        }

        _deferred.TakeDeferred(turnId);
        if (isValidationTurn)
            _nearEnd?.StopCapture(turnId, startCooldown: true);

        if (isValidationTurn && needsRejectionSignal)
        {
            if (!_bargeIn.CommitAsrStartFailure(turnId))
                throw new InvalidOperationException("ASR-start failure observation could not be committed after Kernel acceptance.");
            _bargeIn.CompleteDecisionContext(turnId);
        }
        else if (isValidationTurn)
        {
            if (!_bargeIn.CommitAsrStartFailure(turnId))
                return;
        }
        else
        {
            // FinishAsync already retired capture on the session-failed path. Commit is then a
            // no-op, but deferred ready, journal, input gate and turn context still need the
            // same unwind as a true ASR-start failure.
            _ = _recognitionTurn.CommitAsrStartFailure(turnId);
            _bargeIn.ClearCandidates();
        }

        _bargeIn.ForgetDecisionContext(turnId);
        if (isValidationTurn && !alreadyAccepted)
            _bargeIn.HandleRejectedStateRestored(restored);
        if (!cancellationToken.IsCancellationRequested && _runScope.CanOpenInput)
            _gate.Open();
        _recognition.ReleaseCaptureTurn(turnId);
        _turnContexts.Release(turnId);
    }

    private void ReleaseAbandonedRecognition(long turnId, string asrSessionId)
    {
        _recognition.ReleaseCaptureTurn(turnId);
        Track(_recognition.CancelSessionAsync(asrSessionId), "recognition.cleanup-abandoned-session", turnId);
        _bargeIn.ForgetDecisionContext(turnId);
    }

    private Task Track(Task task, string taskName, long? ownerTurnId) => _tasks.Track(task, taskName, ownerTurnId, AssistantTaskFaultPolicy.ObserveAndLog);
}
