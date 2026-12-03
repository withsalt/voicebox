using VoiceBox.Assistant.Kernel.Signals;
using VoiceBox.Assistant.Modules.Speaker.Controllers;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.TurnBoundary.Controllers;
using VoiceBox.Assistant.Modules.TurnBoundary.Models;
using VoiceBox.Assistant.Runtime.Control.Contracts;
using VoiceBox.Assistant.Runtime.Control.Handlers;
using VoiceBox.Assistant.Runtime.Control.Models;
using VoiceBox.Assistant.Runtime.Control.State;
using VoiceBox.Assistant.Runtime.Lifecycle.Controllers;
using VoiceBox.Assistant.Runtime.Lifecycle.Models;
using VoiceBox.Assistant.Runtime.TurnContext;

namespace VoiceBox.Assistant.Runtime.Control.Controllers;

/// <summary>
/// The control consumer's ingress protocol and dispatch table. Owns mutation-latch scoping,
/// recognition metadata capture, stateless response/lifecycle signal commits, uniform producer
/// signal completion, interruption admission settlement, and final state projection publishing.
/// </summary>
internal sealed class AssistantControlLoopRouter : IAssistantControlLoopHandler
{
    private readonly AssistantControlLoop _controlLoop;
    private readonly ControlOperationRegistry _operations;
    private readonly ITurnStateView _turnState;
    private readonly TurnCommitter _commit;
    private readonly TurnStateProjection _projection;
    private readonly TurnContextStore _turnContexts;
    private readonly DeferredRecognitionLedger _deferredRecognition;
    private readonly SpeechBoundaryIngress _speechIngress;
    private readonly TurnBoundaryHandler _turnBoundary;
    private readonly RecognitionHandler _recognition;
    private readonly BargeInHandler _bargeIn;
    private readonly WakeupHandler _wakeup;
    private readonly VadSpeakerGateHost _speakerGateHost;
    private readonly AssistantFaultConverger _faults;
    private readonly AssistantTaskSupervisor _tasks;

    public AssistantControlLoopRouter(
        AssistantControlLoop controlLoop,
        ControlOperationRegistry operations,
        ITurnStateView turnState,
        TurnCommitter commit,
        TurnStateProjection projection,
        TurnContextStore turnContexts,
        DeferredRecognitionLedger deferredRecognition,
        SpeechBoundaryIngress speechIngress,
        TurnBoundaryHandler turnBoundary,
        RecognitionHandler recognition,
        BargeInHandler bargeIn,
        WakeupHandler wakeup,
        VadSpeakerGateHost speakerGateHost,
        AssistantFaultConverger faults,
        AssistantTaskSupervisor tasks)
    {
        _controlLoop = controlLoop ?? throw new ArgumentNullException(nameof(controlLoop));
        _operations = operations ?? throw new ArgumentNullException(nameof(operations));
        _turnState = turnState ?? throw new ArgumentNullException(nameof(turnState));
        _commit = commit ?? throw new ArgumentNullException(nameof(commit));
        _projection = projection ?? throw new ArgumentNullException(nameof(projection));
        _turnContexts = turnContexts ?? throw new ArgumentNullException(nameof(turnContexts));
        _deferredRecognition = deferredRecognition ?? throw new ArgumentNullException(nameof(deferredRecognition));
        _speechIngress = speechIngress ?? throw new ArgumentNullException(nameof(speechIngress));
        _turnBoundary = turnBoundary ?? throw new ArgumentNullException(nameof(turnBoundary));
        _recognition = recognition ?? throw new ArgumentNullException(nameof(recognition));
        _bargeIn = bargeIn ?? throw new ArgumentNullException(nameof(bargeIn));
        _wakeup = wakeup ?? throw new ArgumentNullException(nameof(wakeup));
        _speakerGateHost = speakerGateHost ?? throw new ArgumentNullException(nameof(speakerGateHost));
        _faults = faults ?? throw new ArgumentNullException(nameof(faults));
        _tasks = tasks ?? throw new ArgumentNullException(nameof(tasks));
    }

    public ValueTask HandleRuntimeCommandAsync(RuntimeCommand command, ControlEnvelope envelope, CancellationToken cancellationToken)
    {
        _operations.CompleteCommand(command.OperationId);
        return ValueTask.CompletedTask;
    }

    public async ValueTask HandleAssistantSignalAsync(AssistantSignal signal, ControlEnvelope envelope, CancellationToken cancellationToken)
    {
        _controlLoop.BeginMutation("semantic work");
        try
        {
            CaptureKernelSignalMetadata(signal);
            switch (signal.Kind)
            {
                case AssistantSignalKind.WakeupModeChanged:
                    CompleteFromKernel(signal, ProjectAndCommit(signal, envelope));
                    break;

                case AssistantSignalKind.ActiveNearEndInterruptionRequested:
                    _bargeIn.HandleActiveNearEndInterruptionRequested(signal.OperationId);
                    break;

                case AssistantSignalKind.ActiveNearEndSpeechEnded:
                    _ = _tasks.Track(
                        _bargeIn.DrainActiveNearEndSpeechAsync(signal.TurnId, TimeSpan.FromTicks(signal.DurationTicks), cancellationToken),
                        "active-near-end.speech-drain",
                        signal.TurnId,
                        AssistantTaskFaultPolicy.ObserveAndLog);
                    break;

                case AssistantSignalKind.ActiveNearEndSpeechDrainCompleted:
                    _turnBoundary.HandleActiveNearEndSpeechDrainCompleted(signal.TurnId, TimeSpan.FromTicks(signal.DurationTicks));
                    break;

                case AssistantSignalKind.PlaybackTransportStarted:
                    _bargeIn.HandlePlaybackTransportStarted(signal.TurnId);
                    break;

                case AssistantSignalKind.SpeakerGateResolved:
                    if (_speakerGateHost.TryTakeObservation(
                            signal.OperationId,
                            out SpeakerVerificationPurpose gatePurpose,
                            out BargeInSpeakerGateStatus status,
                            out TimeSpan? pendingSpeechEnd))
                    {
                        _turnBoundary.HandleSpeakerGateResolved(gatePurpose, status, pendingSpeechEnd, _operations.NextOperationId());
                    }
                    break;

                case AssistantSignalKind.SpeechStarted:
                    if (!_speechIngress.IsCurrentAdmissionEpoch(signal.AdmissionEpoch))
                    {
                        _speechIngress.SettlePendingSpeechStart(signal.AdmissionEpoch);
                        break;
                    }

                    _turnBoundary.HandleSpeechStarted(signal.Flag, _operations.NextOperationId(), signal.WakeupReplayAuthorized);
                    _speechIngress.SettlePendingSpeechStart(signal.AdmissionEpoch);
                    DrainSpeechIngressAudio();
                    await _recognition.DrainAudioAsync();
                    break;

                case AssistantSignalKind.SpeechAudioAvailable:
                    _speechIngress.ReleaseAudioDrainSchedule();
                    DrainSpeechIngressAudio();
                    if (_speechIngress.HasDeferredSpeakingAudio)
                        _speechIngress.ScheduleDeferredSpeakingDrain();
                    break;

                case AssistantSignalKind.SpeechEnded:
                    if (!_speechIngress.IsCurrentAdmissionEpoch(signal.AdmissionEpoch))
                        break;
                    if (signal.Flag)
                    {
                        _turnBoundary.HandleSpeechEnded(TimeSpan.FromTicks(signal.DurationTicks), endpointObservationApplied: true);
                        break;
                    }
                    DrainSpeechIngressAudio();
                    await _recognition.DrainAudioAsync();
                    _turnBoundary.HandleSpeechEnded(TimeSpan.FromTicks(signal.DurationTicks), endpointObservationApplied: false);
                    break;

                case AssistantSignalKind.WakeupObserved:
                    _wakeup.HandleWakeupObserved(signal.OperationId);
                    break;

                case AssistantSignalKind.RecognitionStarted:
                    CompleteOutcome(signal, _recognition.HandleSessionStarted(signal, envelope));
                    break;

                case AssistantSignalKind.RecognitionFailed:
                    CompleteOutcome(signal, _recognition.HandleRecognitionFailed(signal, envelope));
                    break;

                case AssistantSignalKind.InterruptionResolved:
                    CompleteOutcome(signal, _bargeIn.HandleValidationResolution(signal, envelope));
                    break;

                case AssistantSignalKind.RecognitionCompleted:
                    CompleteOutcome(signal, _recognition.HandleRecognitionCompleted(signal, envelope));
                    break;

                case AssistantSignalKind.ResponseStarted:
                    CompleteOutcome(signal, new ControlSignalOutcome(_turnState.IsCurrentTurn(signal.TurnId), false, 0));
                    break;

                case AssistantSignalKind.BackgroundResponseStarted:
                    {
                        KernelCommitResult kernel = ProjectAndCommit(signal, envelope);
                        if (kernel.Accepted)
                            _turnContexts.TryCreate(signal.TurnId);
                        CompleteFromKernel(signal, kernel);
                        break;
                    }

                case AssistantSignalKind.ResponseSpeakableStarted:
                case AssistantSignalKind.ResponseCompleted:
                case AssistantSignalKind.PlaybackCompleted:
                    CompleteFromKernel(signal, ProjectAndCommit(signal, envelope));
                    break;

                case AssistantSignalKind.ResponseFailed:
                case AssistantSignalKind.OperationCanceled:
                    _ = ProjectAndCommit(signal, envelope);
                    _bargeIn.ForgetDecisionContext(signal.TurnId);
                    CompleteOutcome(signal, ControlSignalOutcome.AcceptedOnly);
                    break;

                case AssistantSignalKind.ValidationCancelled:
                    _ = ProjectAndCommit(signal, envelope);
                    _deferredRecognition.TakeDeferred(signal.TurnId);
                    _bargeIn.CompleteTurn(signal.TurnId, endConversationRequested: false);
                    CompleteOutcome(signal, ControlSignalOutcome.AcceptedOnly);
                    break;

                case AssistantSignalKind.TurnCompleted:
                    _ = ProjectAndCommit(signal, envelope);
                    _bargeIn.CompleteTurn(signal.TurnId, signal.Flag);
                    CompleteOutcome(signal, ControlSignalOutcome.AcceptedOnly);
                    break;

                case AssistantSignalKind.RuntimeFault:
                    _ = ProjectAndCommit(signal, envelope);
                    _faults.Converge(signal.Failure);
                    break;
            }
        }
        finally
        {
            _operations.SettleInterruptionAdmission(signal);
            _projection.Publish(_turnState.ConversationState);
            _controlLoop.EndMutation();
        }
    }

    public ValueTask HandleTerminalFaultAsync(AssistantFailure failure, ControlEnvelope envelope, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        _controlLoop.BeginMutation("terminal fault work");
        try
        {
            _controlLoop.MarkTerminated();
            _ = _commit.TryCommit(TurnSignal.RuntimeFaultObserved(failure));
            _faults.Converge(failure);
            return ValueTask.CompletedTask;
        }
        finally
        {
            _controlLoop.EndMutation();
        }
    }

    public ValueTask HandleAbandonedAfterBarrierAsync(ControlEnvelope envelope, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (envelope.Kind == ControlEnvelopeKind.RuntimeCommand)
        {
            _operations.CancelCommand(envelope.Command.OperationId, cancellationToken);
        }
        else if (envelope.Kind == ControlEnvelopeKind.AssistantSignal)
        {
            _operations.SettleInterruptionAdmission(envelope.Signal);
            _operations.CompleteSignal(envelope.Signal, ControlSignalOutcome.Rejected.ToSignalResult());
        }

        return ValueTask.CompletedTask;
    }

    private KernelCommitResult ProjectAndCommit(AssistantSignal signal, ControlEnvelope envelope)
    {
        TurnSignal? projected = signal.ToTurnSignal(
            _turnState.ConversationState,
            signal.SourceSequence != 0 ? signal.SourceSequence : envelope.IngressSequence,
            signal.SourceTimestamp != 0 ? signal.SourceTimestamp : envelope.SourceTimestamp);
        return projected is { } kernelSignal ? _commit.TryCommit(kernelSignal) : default;
    }

    private void DrainSpeechIngressAudio()
    {
        while (_speechIngress.TryReadAdmittedAudio(out float[] audio))
            _turnBoundary.HandleSpeaking(audio, _operations.NextOperationId());
    }

    private void CaptureKernelSignalMetadata(AssistantSignal signal)
    {
        if (signal.Kind != AssistantSignalKind.RecognitionCompleted)
            return;

        _turnContexts.TryGetRecognitionMetadata(signal.TurnId, out string? rawText, out _);
        _turnContexts.TrySetRecognitionMetadata(signal.TurnId, rawText, TimeSpan.FromTicks(signal.DurationTicks));
    }

    private void CompleteFromKernel(AssistantSignal signal, KernelCommitResult kernel)
        => CompleteOutcome(signal, ControlSignalOutcome.FromKernel(kernel));

    private void CompleteOutcome(AssistantSignal signal, ControlSignalOutcome outcome)
        => _operations.CompleteSignal(signal, outcome.ToSignalResult());
}
