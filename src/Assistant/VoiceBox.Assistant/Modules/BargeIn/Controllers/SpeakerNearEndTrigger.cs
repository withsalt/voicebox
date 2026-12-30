using Microsoft.Extensions.Logging;
using System.Diagnostics;
using VoiceBox.Assistant.Modules.BargeIn.Contracts;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.BargeIn.Policies;
using VoiceBox.Assistant.Modules.Speaker.Controllers;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Runtime.Contracts;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Modules.BargeIn.Controllers;

/// <summary>
/// Identity-confirmed trigger strategy (online speaker confirmation enabled). Opens candidates from
/// DTD or located endpoint-VAD evidence, delegates candidate evaluation, bounded inference deadlines,
/// and single-flight streaming async waits to <see cref="SpeakerCandidateSession"/>, and optionally
/// applies speculative soft-ducking while verification is pending when configured.
/// </summary>
internal sealed class SpeakerNearEndTrigger : INearEndTriggerStrategy
{
    private readonly NearEndCoordinator _coordinator;
    private readonly SpeakerCandidateSession _session;
    private readonly PlaybackDuckingExecutor _ducking;
    private readonly IRuntimeTaskTracker? _taskTracker;
    private readonly Action<SpeakerVerificationResult>? _onSpeakerRejected;
    private readonly ILogger _logger;

    public SpeakerNearEndTrigger(
        NearEndCoordinator coordinator,
        SpeakerCandidateSession session,
        PlaybackDuckingExecutor ducking,
        ILogger logger,
        IRuntimeTaskTracker? taskTracker = null,
        Action<SpeakerVerificationResult>? onSpeakerRejected = null)
    {
        _coordinator = coordinator ?? throw new ArgumentNullException(nameof(coordinator));
        _session = session ?? throw new ArgumentNullException(nameof(session));
        _ducking = ducking ?? throw new ArgumentNullException(nameof(ducking));
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
        _taskTracker = taskTracker;
        _onSpeakerRejected = onSpeakerRejected;
    }

    public void ProcessDuplexFrame(in DuplexAudioFrame frame, in BargeInDecision decision)
    {
        bool strongNearEnd = NearEndDecisionRules.IsStrongNearEndDecision(in decision);
        _coordinator.ObserveSpeakerCandidateDecision(in decision, strongNearEnd, out bool candidateActive, out bool candidateAuthorized, out long generation);

        if (!candidateAuthorized && decision.HasSpeakerConditioning)
        {
            if (decision.SpeakerTier == SpeakerConditionedDtdTier.FastConfirm)
            {
                if (TryFastConfirmSpeakerConditioned(in decision, in frame, candidateActive ? generation : 0))
                    return;
            }
            else if (decision.SpeakerTier == SpeakerConditionedDtdTier.RejectImpostor)
            {
                // Dual-track hybrid multi-user barge-in: when multiple users are enrolled, a low target-DTD
                // score may belong to ANOTHER enrolled user interrupting the active speaker; let generic
                // near-end Interrupt/strong speech fall through to 1:N StreamingSpeakerLane identification.
                bool allowOtherEnrolledUserFallback = _session.Verifier.EnrolledUsers.Count > 1
                    && (decision.Action == BargeInAction.Interrupt || strongNearEnd);
                if (!allowOtherEnrolledUserFallback)
                {
                    RestoreDucking();
                    if (!candidateActive)
                        return;
                }
            }
            else if (!candidateActive && decision.SpeakerTier == SpeakerConditionedDtdTier.Neutral)
            {
                bool allowNeutralFallback = decision.Action == BargeInAction.Interrupt
                    || (_session.Verifier.EnrolledUsers.Count > 1 && strongNearEnd);
                if (!allowNeutralFallback)
                {
                    RestoreDucking();
                    return;
                }
            }
        }

        if (!candidateActive && !TryBeginSpeakerCandidate(in decision, in frame, strongNearEnd, out generation))
        {
            RestoreDucking();
            return;
        }

        if (!candidateAuthorized)
        {
            if (!_session.TryExtendRange(generation, frame.StreamEpoch, frame.EndSampleExclusive, frame.HasDiscontinuity, out bool invalidFrame))
                return;

            if (invalidFrame)
            {
                SpeakerEvidenceQuery empty = default;
                SpeakerVerificationResult invalid = SpeakerVerificationResult.Unavailable(0, in empty, SpeakerVerificationReason.TimelineGap);
                DenyCandidate(generation, in invalid);
                return;
            }

            Debug.Assert(!_coordinator.IsStateLockHeld);
            Task? update = _session.Verifier.EvidenceChanged;
            if (!_session.TryEvaluate(generation, out SpeakerCandidateSession.Evaluation evaluation))
                return;
            if (evaluation.Result.IsFinal)
            {
                SpeakerVerificationResult result = evaluation.Result;
                ApplySpeakerVerdict(generation, in result);
            }
            else
            {
                if (!decision.HasSpeakerConditioning
                    || decision.SpeakerTier is SpeakerConditionedDtdTier.SpeculativeDuck or SpeakerConditionedDtdTier.FastConfirm)
                    ApplySpeculativeDucking(generation, in frame, in decision);
                else
                    RestoreDucking();
                if (update is not null)
                    EnsureSpeakerWait(generation, evaluation.OwnerTurnId, update, evaluation.RemainingInferenceBudget);
            }
            return;
        }

        _coordinator.QueueSpeakerConfirmation(generation);
    }

    public void OnTriggerSuspended() => RestoreDucking();

    public void OnConversationLeftSpeaking() => _coordinator.ClearCandidateOnTriggerInactive("cleared:not-speaking");

    public void OnPlaybackInactive() => _coordinator.ClearCandidateOnTriggerInactive("cleared:playback-inactive");

    public void OnAcousticPathChangeGuard() => _coordinator.ClearCandidateOnTriggerInactive("cleared:acoustic-path-change-guard");

    private void ApplySpeculativeDucking(long generation, in DuplexAudioFrame frame, in BargeInDecision decision)
    {
        PlaybackDuckingPolicy.CommandBatch commands = _coordinator.UpdateDucking(in frame, in decision, _coordinator.CurrentConversationTurnId, generation);
        PlaybackDuckingPolicy.Command first = commands.First;
        PlaybackDuckingPolicy.Command second = commands.Second;
        ExecutePlaybackCommand(in first);
        ExecutePlaybackCommand(in second);
    }

    private void RestoreDucking()
    {
        PlaybackDuckingPolicy.Command restore = _coordinator.RestoreDucking();
        if (restore.Kind == PlaybackDuckingPolicy.Kind.None)
            return;

        Debug.Assert(!_coordinator.IsStateLockHeld);
        _ducking.ExecuteRestore(in restore);
    }

    private void ExecutePlaybackCommand(in PlaybackDuckingPolicy.Command command)
    {
        if (command.Kind == PlaybackDuckingPolicy.Kind.None)
            return;

        Debug.Assert(!_coordinator.IsStateLockHeld);
        switch (command.Kind)
        {
            case PlaybackDuckingPolicy.Kind.Duck:
                if (!_ducking.ExecuteDuck(in command))
                    _coordinator.RollbackDuck(command.Sequence);
                return;
            case PlaybackDuckingPolicy.Kind.Restore:
                _ducking.ExecuteRestore(in command);
                return;
        }
    }

    private bool TryBeginSpeakerCandidate(in BargeInDecision decision, in DuplexAudioFrame frame, bool strongNearEnd, out long generation)
    {
        generation = 0;
        if (decision.HasDiscontinuity ||
            frame.HasDiscontinuity ||
            decision.StreamEpoch <= 0 ||
            decision.StreamEpoch != frame.StreamEpoch ||
            decision.StartSample < 0 ||
            decision.EndSampleExclusive <= decision.StartSample)
        {
            return false;
        }

        if (!_coordinator.CanOpenSpeakerCandidate(in decision, frame.EndSampleExclusive))
            return false;

        SpeakerCandidateId candidateId = _session.Verifier.NewCandidateId();
        long ownerTurnId = _coordinator.CurrentConversationTurnId;
        if (!_coordinator.TryBeginSpeakerCandidate(
            in decision,
            in frame,
            candidateId,
            ownerTurnId,
            strongNearEnd,
            out bool created,
            out generation,
            out long mainStartSample,
            out bool strongUpstreamEvidence,
            out string trigger))
        {
            return false;
        }

        if (created)
            NearEndDiagnosticsLog.LogSpeakerCandidateCreated(_logger, candidateId, ownerTurnId, in decision, mainStartSample, strongUpstreamEvidence, trigger);
        return true;
    }

    private bool TryFastConfirmSpeakerConditioned(in BargeInDecision decision, in DuplexAudioFrame frame, long existingGeneration)
    {
        SpeakerCandidateId candidateId = existingGeneration == 0 ? _session.Verifier.NewCandidateId() : default;
        if (!_coordinator.TryFastConfirmSpeakerConditionedBargeIn(
            in decision,
            in frame,
            existingGeneration,
            candidateId,
            out long generation,
            out long ownerTurnId,
            out long streamEpoch,
            out SpeakerVerificationResult verdict))
        {
            return false;
        }

        NearEndDiagnosticsLog.LogCommandAuthorized(_logger, ownerTurnId, streamEpoch, in verdict, in decision);
        _coordinator.QueueSpeakerConfirmation(generation);
        return true;
    }

    private void ApplySpeakerVerdict(long generation, in SpeakerVerificationResult result)
    {
        if (result.Status != SpeakerVerificationStatus.Match)
        {
            DenyCandidate(generation, in result);
            return;
        }

        if (!_coordinator.TryAuthorizeSpeakerCandidate(generation, out BargeInDecision decision, out long ownerTurnId, out long streamEpoch))
            return;

        NearEndDiagnosticsLog.LogCommandAuthorized(_logger, ownerTurnId, streamEpoch, in result, in decision);
        _coordinator.QueueSpeakerConfirmation(generation);
    }

    private void DenyCandidate(long generation, in SpeakerVerificationResult verdict)
    {
        string outcome = verdict.Status switch
        {
            SpeakerVerificationStatus.Mismatch => "command-denied-mismatch",
            SpeakerVerificationStatus.InsufficientEvidence => "command-denied-insufficient-evidence",
            _ => $"command-denied-speaker-unavailable:{verdict.Reason}",
        };
        if (!_coordinator.TryDenySpeakerCandidate(generation, in verdict, outcome, out long ownerTurnId, out long candidateId, out BargeInDecision decision, out NearEndCleanupIntents cleanup))
            return;

        NearEndDiagnosticsLog.LogCommandDenied(_logger, outcome, candidateId, ownerTurnId, in verdict, in decision);
        _coordinator.ExecuteCleanup(in cleanup);
        _coordinator.StartCooldown();
        _onSpeakerRejected?.Invoke(verdict);
    }

    private void EnsureSpeakerWait(long generation, long ownerTurnId, Task update, TimeSpan remaining)
    {
        if (_coordinator.IsStopping)
            return;

        Debug.Assert(!_coordinator.IsStateLockHeld);
        if (!_session.TryStartStreamingWait(generation, update, remaining, _coordinator.StoppingToken, out Task<SpeakerCandidateSession.Evaluation?> waitTask))
            return;

        Task observeTask = ObserveStreamingWaitAsync(generation, waitTask);
        _taskTracker?.Track(observeTask, "active-near-end.speaker-wait", ownerTurnId);
    }

    private async Task ObserveStreamingWaitAsync(long generation, Task<SpeakerCandidateSession.Evaluation?> waitTask)
    {
        try
        {
            SpeakerCandidateSession.Evaluation? outcome = await waitTask.ConfigureAwait(false);
            if (outcome is { } final)
            {
                SpeakerVerificationResult result = final.Result;
                ApplySpeakerVerdict(final.Generation, in result);
            }
        }
        catch (Exception ex)
        {
            _logger.LogDebug(ex, "主动近端声纹等待失败: generation={Generation}.", generation);
        }
    }
}
