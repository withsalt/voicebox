using Microsoft.Extensions.Logging;
using System.Diagnostics;
using VoiceBox.Assistant.Modules.BargeIn.Contracts;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.BargeIn.Policies;
using VoiceBox.Assistant.Modules.BargeIn.State;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Runtime.Contracts;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Modules.BargeIn.Controllers;

/// <summary>
/// Identity-confirmed trigger strategy (online speaker confirmation enabled). Owns the private
/// speaker evaluation gate (<c>_speakerEvaluationGate</c>), opens candidates from DTD or located
/// endpoint-VAD evidence, runs synchronous cache/inference polls plus a single supervised async
/// wake-up wait per candidate, and never lowers playback gain.
/// </summary>
internal sealed class SpeakerNearEndTrigger : INearEndTriggerStrategy
{
    private readonly NearEndState _state;
    private readonly NearEndConfirmationCoordinator _confirmation;
    private readonly IActiveNearEndConversationView _conversation;
    private readonly NearEndEffectExecutor _effects;
    private readonly TimeProvider _timeProvider;
    private readonly IRuntimeTaskTracker? _taskTracker;
    private readonly ILogger _logger;
    private readonly object _speakerEvaluationGate = new();
    private long _commandAuthorizedCount;
    private long _commandDeniedCount;

    public SpeakerNearEndTrigger(
        NearEndState state,
        NearEndConfirmationCoordinator confirmation,
        IActiveNearEndConversationView conversation,
        NearEndEffectExecutor effects,
        TimeProvider timeProvider,
        ILogger logger,
        IRuntimeTaskTracker? taskTracker = null)
    {
        _state = state ?? throw new ArgumentNullException(nameof(state));
        _confirmation = confirmation ?? throw new ArgumentNullException(nameof(confirmation));
        _conversation = conversation ?? throw new ArgumentNullException(nameof(conversation));
        _effects = effects ?? throw new ArgumentNullException(nameof(effects));
        _timeProvider = timeProvider ?? TimeProvider.System;
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
        _taskTracker = taskTracker;
    }

    public long CommandAuthorizedCount => Volatile.Read(ref _commandAuthorizedCount);

    public long CommandDeniedCount => Volatile.Read(ref _commandDeniedCount);

    public void ProcessDuplexFrame(in DuplexAudioFrame frame, in BargeInDecision decision)
    {
        // Identity enabled: either DTD evidence or located endpoint-VAD speech can open the
        // candidate. Only the current candidate's speaker Match authorizes interruption.
        bool strongNearEnd = NearEndDecisionRules.IsStrongNearEndDecision(in decision);
        _state.ObserveSpeakerCandidateDecision(in decision, strongNearEnd, out bool candidateActive, out bool candidateAuthorized, out long generation);

        if (!candidateActive && !TryBeginSpeakerCandidate(in decision, in frame, strongNearEnd, out generation))
            return;

        if (!candidateAuthorized)
        {
            _state.ExtendSpeakerCandidateFrame(generation, in frame, out bool isCurrent, out bool invalidFrame);
            if (!isCurrent)
                return;

            if (invalidFrame)
            {
                SpeakerEvidenceQuery empty = default;
                SpeakerVerificationResult invalid = SpeakerVerificationResult.Unavailable(0, in empty, SpeakerVerificationReason.TimelineGap);
                DenyCandidate(generation, in invalid);
                return;
            }

            Task? update = _effects.SpeakerEvidenceChanged;
            if (!TryEvaluateCurrentSpeaker(generation, out SpeakerVerificationResult result, out TimeSpan remaining))
                return;
            if (result.IsFinal)
                ApplySpeakerVerdict(generation, in result);
            else if (update is not null)
                EnsureSpeakerWait(generation, update, remaining);
            return;
        }

        _confirmation.QueueSpeakerConfirmation(generation);
    }

    public void OnTriggerSuspended()
    {
        // Identity mode never ducks playback; suspension requires no side effect.
    }

    public void OnConversationLeftSpeaking() => ClearCandidateInactive("cleared:not-speaking");

    public void OnPlaybackInactive() => ClearCandidateInactive("cleared:playback-inactive");

    private void ClearCandidateInactive(string outcome)
    {
        NearEndCleanupIntents cleanup = _state.ClearCandidateOnTriggerInactive(outcome);
        if (cleanup.IsEmpty)
            return;

        Debug.Assert(!_state.IsLockHeld);
        _effects.ExecuteCleanup(in cleanup);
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

        // Check admission before allocating an external candidate ID outside the state lock;
        // recheck inside TryBeginSpeakerCandidate because capture callbacks can retire VAD state.
        if (!_state.CanOpenSpeakerCandidate(in decision, frame.EndSampleExclusive))
            return false;

        SpeakerCandidateId candidateId = _effects.NewSpeakerCandidateId();
        long ownerTurnId = _conversation.CurrentTurnId;
        if (!_state.TryBeginSpeakerCandidate(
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

    private bool TryEvaluateCurrentSpeaker(long generation, out SpeakerVerificationResult result, out TimeSpan remaining)
    {
        Debug.Assert(!_state.IsLockHeld);
        result = default;
        remaining = Timeout.InfiniteTimeSpan;
        // Serialize cache reads and deadline updates so an older poll cannot reinstall a completed job.
        lock (_speakerEvaluationGate)
        {
            if (!_state.TryReadSpeakerQueryOrFinal(
                generation,
                out SpeakerEvidenceQuery query,
                out SpeakerVerificationResult cachedFinal,
                out bool hasCachedFinal))
            {
                return false;
            }
            if (hasCachedFinal)
            {
                result = cachedFinal;
                return true;
            }

            result = _effects.EvaluateSpeaker(in query);
            TimeSpan budget = _effects.GetInferenceTimeout(SpeakerVerificationPurpose.BargeInCommand);
            long now = _timeProvider.GetTimestamp();
            return _state.TryRecordSpeakerEvaluation(generation, ref result, budget, now, _timeProvider, out remaining);
        }
    }

    private void ApplySpeakerVerdict(long generation, in SpeakerVerificationResult result)
    {
        if (result.Status != SpeakerVerificationStatus.Match)
        {
            DenyCandidate(generation, in result);
            return;
        }

        if (!_state.TryAuthorizeSpeakerCandidate(generation, out BargeInDecision decision, out long ownerTurnId, out long streamEpoch))
            return;

        Interlocked.Increment(ref _commandAuthorizedCount);
        NearEndDiagnosticsLog.LogCommandAuthorized(_logger, ownerTurnId, streamEpoch, in result, in decision);
        _confirmation.QueueSpeakerConfirmation(generation);
    }

    private void DenyCandidate(long generation, in SpeakerVerificationResult verdict)
    {
        string outcome = verdict.Status switch
        {
            SpeakerVerificationStatus.Mismatch => "command-denied-mismatch",
            SpeakerVerificationStatus.InsufficientEvidence => "command-denied-insufficient-evidence",
            _ => $"command-denied-speaker-unavailable:{verdict.Reason}",
        };
        if (!_state.TryDenySpeakerCandidate(
            generation,
            in verdict,
            outcome,
            out long ownerTurnId,
            out long candidateId,
            out BargeInDecision decision,
            out NearEndCleanupIntents cleanup))
        {
            return;
        }

        Interlocked.Increment(ref _commandDeniedCount);
        NearEndDiagnosticsLog.LogCommandDenied(_logger, outcome, candidateId, ownerTurnId, in verdict, in decision);
        if (!cleanup.IsEmpty)
        {
            Debug.Assert(!_state.IsLockHeld);
            _effects.ExecuteCleanup(in cleanup);
        }
        // A later window of the same utterance may still authorize; keep its timeline onset intact.
        _state.StartCooldown();
    }

    /// <summary>
    /// Starts one non-blocking supervised wait per candidate. It is the active wake-up path for a
    /// verdict that becomes final while no further duplex frame arrives.
    /// </summary>
    private void EnsureSpeakerWait(long generation, Task update, TimeSpan remaining)
    {
        if (!_state.TryArmSpeakerWait(generation, out long ownerTurnId, out CancellationTokenSource cancellation, out CancellationTokenSource? staleToCancel))
            return;

        if (staleToCancel is not null)
        {
            Debug.Assert(!_state.IsLockHeld);
            try { staleToCancel.Cancel(); }
            catch (ObjectDisposedException) { }
        }

        Task waitTask = Task.Run(() => WaitForSpeakerDecisionAsync(generation, update, remaining, cancellation));
        _taskTracker?.Track(waitTask, "active-near-end.speaker-wait", ownerTurnId);
    }

    private async Task WaitForSpeakerDecisionAsync(long generation, Task update, TimeSpan remaining, CancellationTokenSource cancellation)
    {
        try
        {
            while (!cancellation.IsCancellationRequested)
            {
                try
                {
                    await update.WaitAsync(remaining, _timeProvider, cancellation.Token).ConfigureAwait(false);
                }
                catch (TimeoutException)
                {
                    // Recheck the actual job: completion or a new window may have raced the timer.
                }

                // Read the next change signal BEFORE evaluating cache state so an update completing
                // concurrently with evaluation cannot be missed on the next await.
                Task? nextUpdate = _effects.SpeakerEvidenceChanged;
                if (!TryEvaluateCurrentSpeaker(generation, out SpeakerVerificationResult result, out remaining))
                    return;
                if (result.IsFinal)
                {
                    ApplySpeakerVerdict(generation, in result);
                    return;
                }
                if (nextUpdate is null)
                    return;
                update = nextUpdate;
            }
        }
        catch (OperationCanceledException) when (cancellation.IsCancellationRequested)
        {
            // Cancellation exit must remain strictly inert: no effects, logging or business state mutation.
        }
        catch (Exception ex)
        {
            _logger.LogDebug(ex, "主动近端声纹等待失败: generation={Generation}.", generation);
        }
        finally
        {
            _state.ReleaseSpeakerWait(cancellation);
            cancellation.Dispose();
        }
    }
}
