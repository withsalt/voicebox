using Microsoft.Extensions.Logging;
using System.Diagnostics;
using VoiceBox.Assistant.Modules.BargeIn.Contracts;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.BargeIn.State;
using VoiceBox.Assistant.Modules.TurnBoundary.Models;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Modules.BargeIn.Controllers;

/// <summary>
/// Owns the confirmation handoff between trigger strategies and the control loop: prepares a
/// capture plan and optional pre-roll snapshot, queues the <see cref="NearEndConfirmationLease"/>
/// with overflow rollback, tracks queued resumed speech, and mediates two-phase
/// <c>TryAcquire</c> / <c>TryCommit</c> / <c>Abort</c> transactions.
/// </summary>
internal sealed class NearEndConfirmationCoordinator
{
    private readonly NearEndState _state;
    private readonly NearEndCapturePipeline _capture;
    private readonly IActiveNearEndConversationView _conversation;
    private readonly NearEndEffectExecutor _effects;
    private readonly ILogger _logger;

    public NearEndConfirmationCoordinator(
        NearEndState state,
        NearEndCapturePipeline capture,
        IActiveNearEndConversationView conversation,
        NearEndEffectExecutor effects,
        ILogger logger)
    {
        _state = state ?? throw new ArgumentNullException(nameof(state));
        _capture = capture ?? throw new ArgumentNullException(nameof(capture));
        _conversation = conversation ?? throw new ArgumentNullException(nameof(conversation));
        _effects = effects ?? throw new ArgumentNullException(nameof(effects));
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
    }

    public bool ObserveQueuedDuplexFrame(in DuplexAudioFrame frame, bool latestNearEndSpeech) => _state.ObserveQueuedDuplexFrame(in frame, latestNearEndSpeech);

    public void QueueAcousticConfirmation(long ownerTurnId, in BargeInDecision decision)
    {
        if (!_state.TryPrepareAcousticConfirmation(
            ownerTurnId,
            in decision,
            out NearEndState.PreparedConfirmation prepared,
            out bool logCannotStart,
            out string cannotStartOutcome,
            out NearEndCleanupIntents cleanup))
        {
            if (logCannotStart)
                NearEndDiagnosticsLog.LogCandidateCannotStart(_logger, cannotStartOutcome, in decision);
            ExecuteCleanup(in cleanup);
            return;
        }

        QueuePreparedConfirmation(in prepared);
    }

    public void QueueSpeakerConfirmation(long generation)
    {
        if (!_state.TryPrepareSpeakerConfirmation(
            generation,
            out NearEndState.PreparedConfirmation prepared,
            out BargeInDecision failedDecision,
            out bool logCannotStart,
            out string cannotStartOutcome,
            out NearEndCleanupIntents cleanup))
        {
            if (logCannotStart)
                NearEndDiagnosticsLog.LogCandidateCannotStart(_logger, cannotStartOutcome, in failedDecision);
            ExecuteCleanup(in cleanup);
            return;
        }

        QueuePreparedConfirmation(in prepared);
    }

    public bool TryAcquire(long operationId, out NearEndConfirmationLease lease) => _state.TryAcquireConfirmation(operationId, out lease);

    public bool TryCommit(in NearEndConfirmationLease lease, in SpeakingDecision confirmed)
    {
        // The control consumer owns the conversation snapshot; read it outside the data-plane
        // lock and require the decision to interrupt the same reply that admitted the candidate.
        if (lease.OwnerTurnId <= 0 || lease.OwnerTurnId != _conversation.CurrentTurnId || lease.OwnerTurnId != confirmed.InterruptedTurnId)
            return false;

        return _capture.CommitCapture(in lease, in confirmed);
    }

    public void Abort(in NearEndConfirmationLease lease)
    {
        NearEndCleanupIntents cleanup = _state.AbortConfirmation(in lease);
        ExecuteCleanup(in cleanup);
    }

    private void QueuePreparedConfirmation(in NearEndState.PreparedConfirmation prepared)
    {
        Debug.Assert(!_state.IsLockHeld && !_capture.IsFeedGateHeld);
        long operationId = _effects.NextOperationId();
        if (_state.TryQueueConfirmation(operationId, in prepared, out long queuedCandidateId, out long queuedMainEnd))
        {
            NearEndEffectResult enqueued = _effects.Execute(new NearEndEffect.QueueConfirmation(operationId));
            if (!enqueued.Succeeded)
            {
                NearEndCleanupIntents rollbackCleanup = _state.DiscardPendingConfirmation(operationId);
                ExecuteCleanup(in rollbackCleanup);
            }

            NearEndCapturePlan plan = prepared.CaptureStart.Plan;
            NearEndDiagnosticsLog.LogConfirmationQueued(_logger, queuedCandidateId, prepared.CaptureStart.IsReady, in plan, queuedMainEnd);
        }

        if (prepared.IdentityRequired)
        {
            NearEndCleanupIntents clearCleanup = _state.ClearSpeakerCandidateAfterQueued(prepared.Generation);
            ExecuteCleanup(in clearCleanup);
        }
    }

    private void ExecuteCleanup(in NearEndCleanupIntents cleanup)
    {
        if (cleanup.IsEmpty)
            return;

        Debug.Assert(!_state.IsLockHeld && !_capture.IsFeedGateHeld);
        _effects.ExecuteCleanup(in cleanup);
    }
}
