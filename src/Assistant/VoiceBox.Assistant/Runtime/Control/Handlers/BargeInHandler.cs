using Microsoft.Extensions.Logging;
using System.Diagnostics;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Diagnostics.Benchmarking;
using VoiceBox.Assistant.Kernel.Models;
using VoiceBox.Assistant.Kernel.Signals;
using VoiceBox.Assistant.Modules.BargeIn.Contracts;
using VoiceBox.Assistant.Modules.BargeIn.Controllers;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.Playback.Controllers;
using VoiceBox.Assistant.Modules.Recognition.Contracts;
using VoiceBox.Assistant.Modules.Recognition.Controllers;
using VoiceBox.Assistant.Modules.TurnBoundary.Contracts;
using VoiceBox.Assistant.Modules.TurnBoundary.Models;
using VoiceBox.Assistant.Modules.Wakeup.Contracts;
using VoiceBox.Assistant.Modules.Wakeup.Models;
using VoiceBox.Assistant.Runtime.Control.Contracts;
using VoiceBox.Assistant.Runtime.Control.Controllers;
using VoiceBox.Assistant.Runtime.Control.Models;
using VoiceBox.Assistant.Runtime.Control.State;
using VoiceBox.Assistant.Runtime.Gates;
using VoiceBox.Assistant.Runtime.Lifecycle.Controllers;
using VoiceBox.Assistant.Runtime.TurnContext;

namespace VoiceBox.Assistant.Runtime.Control.Handlers;

/// <summary>
/// Control-plane handler for confirmed interruptions, active near-end confirmation admission,
/// playback-transport start resets, and validation turn resolution/completion. Follows the
/// four-stage commit contract (Observe -> Commit -> Revalidate+Apply/Compensate -> CompleteSignal)
/// via <see cref="TurnCommitter"/>.
/// </summary>
internal sealed class BargeInHandler
{
    public const string SpeakerMatchReason = "speaker-match";
    public const string AudioConfirmedReason = "audio-confirmed";

    private readonly TurnCommitter _commit;
    private readonly ITurnStateView _turnState;
    private readonly SpeechCandidateOwner _candidates;
    private readonly ConfirmedBargeInApplier _applier;
    private readonly BargeInValidationTurnOwner _validation;
    private readonly RecognitionTurnOwner _recognitionTurn;
    private readonly BargeInDiagnosticsCoordinator _diagnostics;
    private readonly BargeInDecisionJournal _journal;
    private readonly PlaybackInterruptionController _playbackInterruption;
    private readonly BargeInDataPlaneController _bargeInDataPlane;
    private readonly ITurnBoundarySource _turnBoundary;
    private readonly PlaybackStartupGuard _startupGuard;
    private readonly TurnContextStore _turnContexts;
    private readonly AssistantControlSignalGateway _controlSignals;
    private readonly DeferredRecognitionLedger _deferredRecognition;
    private readonly AssistantControlIngress _ingress;
    private readonly IRecognitionSessionControl _recognition;
    private readonly NearEndDataPlane? _nearEnd;
    private readonly RuntimeRunScope _runScope;
    private readonly InputGate _gate;
    private readonly IWakeupModule? _wakeup;
    private readonly VoiceAssistantOptions _options;
    private readonly VoiceAssistantConversationOptions _conversationOptions;
    private readonly bool _identityRequired;
    private readonly bool _wakeupInstalled;
    private readonly TurnCompletionCoordinator _turnCompletion;
    private readonly VoiceAssistantBenchmarkProbe? _benchmarkProbe;
    private readonly ILogger _logger;

    public BargeInHandler(
        TurnCommitter commit,
        ITurnStateView turnState,
        SpeechCandidateOwner candidates,
        ConfirmedBargeInApplier applier,
        BargeInValidationTurnOwner validation,
        RecognitionTurnOwner recognitionTurn,
        BargeInDiagnosticsCoordinator diagnostics,
        BargeInDecisionJournal journal,
        PlaybackInterruptionController playbackInterruption,
        BargeInDataPlaneController bargeInDataPlane,
        ITurnBoundarySource turnBoundary,
        PlaybackStartupGuard startupGuard,
        TurnContextStore turnContexts,
        AssistantControlSignalGateway controlSignals,
        DeferredRecognitionLedger deferredRecognition,
        AssistantControlIngress ingress,
        IRecognitionSessionControl recognition,
        NearEndDataPlane? nearEnd,
        RuntimeRunScope runScope,
        InputGate gate,
        IWakeupModule? wakeup,
        VoiceAssistantOptions options,
        bool identityRequired,
        TurnCompletionCoordinator turnCompletion,
        VoiceAssistantBenchmarkProbe? benchmarkProbe,
        ILogger logger)
    {
        _commit = commit ?? throw new ArgumentNullException(nameof(commit));
        _turnState = turnState ?? throw new ArgumentNullException(nameof(turnState));
        _candidates = candidates ?? throw new ArgumentNullException(nameof(candidates));
        _applier = applier ?? throw new ArgumentNullException(nameof(applier));
        _validation = validation ?? throw new ArgumentNullException(nameof(validation));
        _recognitionTurn = recognitionTurn ?? throw new ArgumentNullException(nameof(recognitionTurn));
        _diagnostics = diagnostics ?? throw new ArgumentNullException(nameof(diagnostics));
        _journal = journal ?? throw new ArgumentNullException(nameof(journal));
        _playbackInterruption = playbackInterruption ?? throw new ArgumentNullException(nameof(playbackInterruption));
        _bargeInDataPlane = bargeInDataPlane ?? throw new ArgumentNullException(nameof(bargeInDataPlane));
        _turnBoundary = turnBoundary ?? throw new ArgumentNullException(nameof(turnBoundary));
        _startupGuard = startupGuard ?? throw new ArgumentNullException(nameof(startupGuard));
        _turnContexts = turnContexts ?? throw new ArgumentNullException(nameof(turnContexts));
        _controlSignals = controlSignals ?? throw new ArgumentNullException(nameof(controlSignals));
        _deferredRecognition = deferredRecognition ?? throw new ArgumentNullException(nameof(deferredRecognition));
        _ingress = ingress ?? throw new ArgumentNullException(nameof(ingress));
        _recognition = recognition ?? throw new ArgumentNullException(nameof(recognition));
        _nearEnd = nearEnd;
        _runScope = runScope ?? throw new ArgumentNullException(nameof(runScope));
        _gate = gate ?? throw new ArgumentNullException(nameof(gate));
        _wakeup = wakeup;
        _options = options ?? throw new ArgumentNullException(nameof(options));
        _conversationOptions = _options.Conversation;
        _identityRequired = identityRequired;
        _wakeupInstalled = wakeup is not null;
        _turnCompletion = turnCompletion ?? throw new ArgumentNullException(nameof(turnCompletion));
        _benchmarkProbe = benchmarkProbe;
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
    }

    public AssistantState ConversationState => _turnState.ConversationState;

    public long CurrentTurnId => _turnState.TurnId;

    public bool IsIdleWithoutCandidate
        => _turnState.ConversationState == AssistantState.Idle && !_candidates.IsCandidateActive && !_validation.HasValidation;

    public bool IsSpeakingWithoutPendingCandidate
        => _turnState.ConversationState == AssistantState.Speaking && !_candidates.IsCandidateActive && !_validation.HasValidation;

    public bool IsValidating(long turnId) => _validation.IsValidating(turnId);

    public bool TryGetAsrStartFailure(long turnId, out AssistantState restoredState) => _validation.TryGetAsrStartFailure(turnId, out restoredState);

    public bool CommitAsrStartFailure(long turnId)
    {
        if (!_validation.CommitAsrStartFailure(turnId))
            return false;

        _candidates.Clear();
        return true;
    }

    public void ClearValidationPendingAudio() => _validation.ClearPendingAudio();

    public void ClearCandidates() => _candidates.Clear();

    public void CompleteDecisionContext(long turnId)
    {
        _journal.CompleteContext(turnId);
        _journal.ForgetTriggerSource(turnId);
    }

    public void ForgetDecisionContext(long turnId) => CompleteDecisionContext(turnId);

    /// <summary>Applies playback-start reset semantics in control-loop order.</summary>
    public void HandlePlaybackTransportStarted(long turnId)
    {
        if (!_turnState.IsCurrentTurn(turnId))
            return;

        _bargeInDataPlane.ResetDecisionState();
        _turnBoundary.Reset();
        _nearEnd?.ClearAudioReservoirs(turnId);
        if (_options.BargeIn.PlaybackStartupGuardMs > 0)
            _startupGuard.Start(_options.BargeIn.PlaybackStartupGuardMs);
    }

    /// <summary>
    /// Resolves a near-end confirmation on the control consumer: acquires and commits the lease
    /// against the current owner snapshot, then linearly drives the Kernel interruption sequence.
    /// </summary>
    public void HandleActiveNearEndInterruptionRequested(long operationId)
    {
        _benchmarkProbe?.ObserveControlTrace("near-end.confirmation.reduce.begin", operationId: operationId);
        bool confirmedNearEnd = TryAcquireAndCommitNearEndLease(operationId, _nearEnd, out SpeakingDecision confirmed, out NearEndConfirmationLease lease);
        if (_benchmarkProbe is not null)
        {
            if (confirmedNearEnd)
                _benchmarkProbe.ObserveControlTrace("near-end.confirmation.reduced", confirmed.TurnId, operationId);
            _benchmarkProbe.ObserveControlPlaneProgress(_nearEnd?.GetDiagnosticSnapshot() ?? default, _turnState.ConversationState, IsSpeakingWithoutPendingCandidate);
        }

        if (!confirmedNearEnd)
            return;

        BargeInIdentityContext identity = lease.IdentityRequired
            ? BargeInIdentityContext.AuthorizedSpeaker(lease.CandidateId.Value)
            : BargeInIdentityContext.NotRequired;
        HandleConfirmedBargeIn(confirmed, BargeInTriggerSource.NearEndWindow, lease.InitialAudio, identity, abortNearEndOnReject: true);
    }

    internal bool TryAcquireAndCommitNearEndLease(
        long operationId,
        INearEndConfirmationStore? confirmations,
        out SpeakingDecision confirmed,
        out NearEndConfirmationLease lease)
    {
        lease = default;
        confirmed = default;
        bool tookConfirmation = confirmations is not null && confirmations.TryAcquire(operationId, out lease);
        // A KWS-enabled candidate reaches the control plane only after its own speaker Match; a
        // KWS-disabled one only after an acoustic Interrupt. Both are re-checked against the current
        // snapshot here, and the stop itself is issued by the Kernel, never by this handler.
        bool identityPermits = !lease.IdentityRequired || lease.IdentityAuthorized;
        bool confirmedNearEnd = tookConfirmation &&
            lease.OwnerTurnId == CurrentTurnId &&
            identityPermits &&
            _applier.TryConfirmFromNearEndWindow(lease.InitialAudio, lease.Decision, lease.IdentityRequired && lease.IdentityAuthorized, out confirmed) &&
            confirmations!.TryCommit(in lease, in confirmed);
        if (confirmedNearEnd)
            return true;

        if (tookConfirmation)
            confirmations!.Abort(in lease);
        return false;
    }

    /// <summary>
    /// Drains the near-end and recognition feeds before reporting the capture end, so the endpoint
    /// never finalises a session ahead of its final PCM block.
    /// </summary>
    public async Task DrainActiveNearEndSpeechAsync(long turnId, TimeSpan duration, CancellationToken cancellationToken)
    {
        try
        {
            await _recognition.DrainAudioAsync();
            cancellationToken.ThrowIfCancellationRequested();
            if (!_ingress.TryEnqueueCritical(
                    AssistantSignal.ActiveNearEndSpeechDrainCompleted(turnId, duration),
                    Stopwatch.GetTimestamp(),
                    AssistantSignalSource.DuplexCallback,
                    out _) &&
                !_ingress.HasTerminalFault)
            {
                _ingress.TryTerminate(
                    new AssistantFailure("VBX-CTRL-018", "capacity", "active-near-end-data-plane", "speech-drain-completion-admission-failed"),
                    Stopwatch.GetTimestamp(),
                    out _);
            }
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
        }
    }

    public void HandleConfirmedBargeIn(
        SpeakingDecision decision,
        BargeInTriggerSource source,
        IReadOnlyList<float[]>? initialAudio,
        BargeInIdentityContext identity,
        bool abortNearEndOnReject = false)
    {
        if (_identityRequired && decision.OldState == AssistantState.Speaking && !identity.PermitsInterruption)
        {
            // Never reaches the Kernel: with KWS enabled an unauthorized candidate cannot even be
            // requested as an interruption, so it cannot produce any playback side effect.
            _logger.LogDebug("播放期候选未获当前窗口 Speaker 授权, 不提交打断: turnId={TurnId}, source={Source}.", decision.TurnId, source);
            return;
        }

        TurnAuthorizationStatus authorization = _identityRequired ? TurnAuthorizationStatus.PendingSpeaker : TurnAuthorizationStatus.NotRequired;
        TurnSignal? signal = decision.OldState switch
        {
            AssistantState.Speaking => TurnSignal.InterruptionRequested(
                decision.InterruptedTurnId,
                decision.TurnId,
                publishHeard: true,
                source,
                decision.ConfirmedBargeInDiagnostics,
                hasBargeInContext: true,
                authorization: authorization,
                candidateId: identity.CandidateId),
            AssistantState.Thinking => TurnSignal.InterruptionRequested(
                decision.InterruptedTurnId,
                decision.TurnId,
                source: source,
                diagnostics: decision.ConfirmedBargeInDiagnostics,
                hasBargeInContext: true),
            _ => null,
        };
        if (signal is not { } interruptSignal)
            return;

        KernelCommitResult interruptKernel = _commit.CommitRequired(interruptSignal, "barge-in-InterruptionRequested");
        if (!interruptKernel.Accepted)
        {
            if (abortNearEndOnReject && decision.TurnId > 0)
                _nearEnd?.AbortCapture(decision.TurnId);
            return;
        }

        _diagnostics.RecordConfirmed(decision, source);
        _wakeup?.MarkUserActivity();
        if (!_applier.Apply(decision, initialAudio))
        {
            throw new InvalidOperationException("Confirmed barge-in observation could not be committed after Kernel acceptance.");
        }

        if (decision.OldState == AssistantState.Thinking)
        {
            // TurnKernel already emitted PrepareRecognitionEffect for Thinking-state interruption.
            _playbackInterruption.InterruptActiveResponse(decision.InterruptedTurnId, decision.ResponseToCancel);
            return;
        }

        _logger.LogDebug(
            "Barge-in candidate committed: source={Source}, turnId={TurnId}, interruptedTurnId={InterruptedTurnId}, " +
            "identity={IdentityMode}, candidateId={CandidateId}, candidateSamples={CandidateSamples}, " +
            "confirmationSamples={ConfirmationSamples}, minDurationMs={MinDurationMs}, minRms={MinRms:F4}, responseCts={HasResponseCts}.",
            source,
            decision.TurnId,
            decision.InterruptedTurnId,
            _identityRequired ? "pending-speaker" : "authorization-not-required:confirmation-disabled",
            identity.CandidateId,
            decision.ConfirmedCandidateSamples,
            decision.ConfirmedConfirmationSamples,
            decision.ConfirmationMinDurationMs,
            decision.ConfirmationMinRms,
            decision.ResponseToCancel is not null);

        if (_identityRequired)
        {
            // The module already holds this candidate's Match; the Kernel now records it as the one
            // legitimate stop trigger and issues the owner-scoped stop effects exactly once.
            KernelCommitResult authKernel = _commit.TryCommit(TurnSignal.AuthorizationResolved(
                decision.TurnId,
                _controlSignals.NextOperationId(),
                TurnAuthorizationStatus.Authorized,
                identity.CandidateId,
                SpeakerMatchReason));
            if (!authKernel.Accepted)
            {
                if (abortNearEndOnReject && decision.TurnId > 0)
                    _nearEnd?.AbortCapture(decision.TurnId);
                _logger.LogWarning(
                    "Kernel rejected the speaker authorization of validation turn {TurnId}; the candidate is dropped and playback continues.",
                    decision.TurnId);
                CommitValidationRejection(decision.TurnId, text: null, reason: "command-denied-speaker-unavailable:kernel-rejected");
                return;
            }

            _logger.LogDebug("physical-interrupt-issued:speaker-match: turnId={TurnId}, interruptedTurnId={InterruptedTurnId}.", decision.TurnId, decision.InterruptedTurnId);
            CommitValidationAcceptance(decision.TurnId, text: null, reason: SpeakerMatchReason);
            return;
        }

        CommitValidationAcceptance(decision.TurnId, text: null, reason: AudioConfirmedReason);
    }

    /// <summary>
    /// Resolves an incoming <see cref="AssistantSignalKind.InterruptionResolved"/> signal.
    /// Because interruptions are accepted at authorization time, this is usually a late completion
    /// of an already accepted turn and releases validation context cleanly.
    /// </summary>
    public ControlSignalOutcome HandleValidationResolution(AssistantSignal signal, ControlEnvelope envelope)
    {
        TurnSignal kernelSignal = TurnSignal.InterruptionResolved(
            signal.TurnId,
            signal.OperationId,
            signal.Flag,
            signal.Reason,
            signal.Text,
            sourceSequence: signal.SourceSequence,
            sourceTick: signal.SourceTimestamp);

        if (_validation.IsValidating(signal.TurnId) &&
            _turnState.IsCurrentTurn(signal.TurnId) &&
            _turnState.ConversationState == AssistantState.Listening)
        {
            KernelCommitResult lateKernel = _commit.TryCommit(kernelSignal);
            bool completed = false;
            if (!lateKernel.Accepted &&
                _validation.IsValidating(signal.TurnId) &&
                _turnState.IsCurrentTurn(signal.TurnId) &&
                _turnState.ConversationState == AssistantState.Listening)
            {
                completed = _validation.TryCompleteAccepted(signal.TurnId, out _);
                CompleteDecisionContext(signal.TurnId);
            }

            return new ControlSignalOutcome(completed, false, 0);
        }

        if (!_validation.IsValidating(signal.TurnId))
            return CommitFallbackResolution(signal, envelope);

        string reason = signal.Reason ?? "unknown";
        if (signal.Flag)
        {
            if (!_validation.TryGetValidated(signal.TurnId, out _, out _, out long interruptedTurnId))
                return CommitFallbackResolution(signal, envelope);

            KernelCommitResult kernel = _commit.TryCommit(kernelSignal);
            if (!kernel.Accepted)
                return ControlSignalOutcome.Rejected;

            ApplyValidationAccepted(signal.TurnId, interruptedTurnId, reason, !string.IsNullOrWhiteSpace(signal.Text));
            return ControlSignalOutcome.FromKernel(kernel);
        }

        if (!_validation.TryGetRejection(signal.TurnId, out _, out AssistantState restored))
            return CommitFallbackResolution(signal, envelope);

        KernelCommitResult rejectKernel = _commit.TryCommit(kernelSignal);
        if (!rejectKernel.Accepted)
            return ControlSignalOutcome.Rejected;

        ApplyValidationRejected(signal.TurnId, restored);
        return ControlSignalOutcome.FromKernel(rejectKernel);
    }

    public void CompleteTurn(long turnId, bool endConversationRequested)
    {
        CancellationTokenSource? responseCts = _turnState.IsCurrentTurn(turnId) ? _turnContexts.GetOrCreate(turnId).ResponseCts : null;
        bool completedCurrentTurn = _turnCompletion.TryCompleteTurn(turnId, endConversationRequested);
        if (completedCurrentTurn && responseCts?.IsCancellationRequested != true && _runScope.CanOpenInput && IsIdleWithoutCandidate)
        {
            _gate.Open();
        }

        ForgetDecisionContext(turnId);
        if (responseCts is null)
            _turnContexts.Release(turnId);
    }

    public void HandleRejectedStateRestored(AssistantState restoredState)
    {
        if (restoredState != AssistantState.Idle || _conversationOptions.ContinuousConversationEnabled || !_wakeupInstalled || !_runScope.CanOpenInput)
            return;

        WakeupTimeoutDecision decision = _wakeup!.ReturnToWakeWord();
        if (decision.ModeChanged)
            _controlSignals.SubmitWakeModeChanged(decision.OldMode, decision.NewMode);
    }

    private void CommitValidationAcceptance(long turnId, string? text, string reason)
    {
        if (!_validation.TryGetValidated(turnId, out _, out _, out long interruptedTurnId))
        {
            _logger.LogDebug("忽略已失效的播放期 barge-in 授权结果: turnId={TurnId}, reason={Reason}.", turnId, reason);
            return;
        }

        // The Accepted publication is an ordered effect of this Kernel decision, emitted before the
        // StateChanged(->Listening) publish effect (EO-13).
        TurnSignal signal = TurnSignal.InterruptionResolved(turnId, _controlSignals.NextOperationId(), accepted: true, reason: reason, text: text);
        KernelCommitResult kernel = _commit.CommitRequired(signal, "barge-in-ValidationAccepted");
        if (!kernel.Accepted)
            return;

        ApplyValidationAccepted(turnId, interruptedTurnId, reason, !string.IsNullOrWhiteSpace(text));
    }

    private void CommitValidationRejection(long turnId, string? text, string reason)
    {
        if (!_validation.TryGetRejection(turnId, out _, out AssistantState restored))
            return;

        // The Rejected publication is an ordered effect of this Kernel decision (EO-14).
        TurnSignal signal = TurnSignal.InterruptionResolved(
            turnId,
            _controlSignals.NextOperationId(),
            accepted: false,
            reason: reason,
            text: text,
            restoreState: restored);
        KernelCommitResult kernel = _commit.CommitRequired(signal, "barge-in-ValidationRejected");
        if (!kernel.Accepted)
            return;

        ApplyValidationRejected(turnId, restored);
        _nearEnd?.StopCapture(turnId, startCooldown: true);
    }

    private void ApplyValidationAccepted(long turnId, long interruptedTurnId, string reason, bool textPresent)
    {
        _logger.LogDebug(
            "播放期 barge-in 已接受: turnId={TurnId}, interruptedTurnId={InterruptedTurnId}, reason={Reason}, textPresent={TextPresent}.",
            turnId,
            interruptedTurnId,
            reason,
            textPresent);
        _turnContexts.TryCreate(turnId);
        if (!_validation.CommitAccepted(turnId, responseCts: null, clearValidationContext: false))
        {
            throw new InvalidOperationException("Validated barge-in acceptance could not be committed after Kernel acceptance.");
        }

        _recognitionTurn.ClearActiveSessionId();
        // Recognition readiness is deferred for every accepted interruption: the ASR session
        // opened for the candidate keeps collecting until the endpoint, then the whole-utterance
        // outcome decides whether a response follows.
        _deferredRecognition.MarkDeferred(turnId);
        // Open streaming preview only after InterruptionResolved(Accepted) and its
        // PublishBargeInValidationEffect(Accepted) have been enqueued (EO-21).
        _recognition.OpenPreview(turnId);
        CompleteDecisionContext(turnId);
    }

    private void ApplyValidationRejected(long turnId, AssistantState restored)
    {
        if (!_validation.CommitRejected(turnId))
        {
            throw new InvalidOperationException("Validated barge-in rejection could not be committed after Kernel acceptance.");
        }

        // Denied: the candidate is dropped; the interrupted reply was never touched, so nothing is
        // restored. Only the candidate's own capture and turn context are released.
        _candidates.Clear();
        CompleteDecisionContext(turnId);
        HandleRejectedStateRestored(restored);
        _deferredRecognition.TakeDeferred(turnId);
        _turnContexts.Release(turnId);
        if (_runScope.CanOpenInput)
            _gate.Open();
    }

    private ControlSignalOutcome CommitFallbackResolution(AssistantSignal signal, ControlEnvelope envelope)
    {
        TurnSignal? projected = signal.ToTurnSignal(
            _turnState.ConversationState,
            signal.SourceSequence != 0 ? signal.SourceSequence : envelope.IngressSequence,
            signal.SourceTimestamp != 0 ? signal.SourceTimestamp : envelope.SourceTimestamp);
        return projected is { } value ? ControlSignalOutcome.FromKernel(_commit.TryCommit(value)) : default;
    }
}
