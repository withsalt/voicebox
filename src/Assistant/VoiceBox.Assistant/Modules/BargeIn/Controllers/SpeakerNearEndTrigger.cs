using Microsoft.Extensions.Logging;
using System.Diagnostics;
using VoiceBox.Assistant.Modules.BargeIn.Contracts;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.BargeIn.Policies;
using VoiceBox.Assistant.Modules.Speaker.Contracts;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Runtime.Contracts;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Modules.BargeIn.Controllers;

/// <summary>
/// Identity-confirmed trigger strategy (online speaker confirmation enabled). Owns
/// <see cref="_speakerEvaluationGate"/>, opens candidates from DTD or located endpoint-VAD
/// evidence, runs synchronous cache polls plus a single supervised async wake-up wait per candidate,
/// and never lowers playback gain.
/// </summary>
internal sealed class SpeakerNearEndTrigger : INearEndTriggerStrategy
{
    private readonly NearEndCoordinator _coordinator;
    private readonly ISpeakerVerifier _speaker;
    private readonly TimeProvider _timeProvider;
    private readonly IRuntimeTaskTracker? _taskTracker;
    private readonly ILogger _logger;
    private readonly object _speakerEvaluationGate = new();
    private long _commandAuthorizedCount;
    private long _commandDeniedCount;

    public SpeakerNearEndTrigger(
        NearEndCoordinator coordinator,
        ISpeakerVerifier speaker,
        TimeProvider timeProvider,
        ILogger logger,
        IRuntimeTaskTracker? taskTracker = null)
    {
        _coordinator = coordinator ?? throw new ArgumentNullException(nameof(coordinator));
        _speaker = speaker ?? throw new ArgumentNullException(nameof(speaker));
        _timeProvider = timeProvider ?? TimeProvider.System;
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
        _taskTracker = taskTracker;
    }

    public long CommandAuthorizedCount => Volatile.Read(ref _commandAuthorizedCount);

    public long CommandDeniedCount => Volatile.Read(ref _commandDeniedCount);

    public void ProcessDuplexFrame(in DuplexAudioFrame frame, in BargeInDecision decision)
    {
        bool strongNearEnd = NearEndDecisionRules.IsStrongNearEndDecision(in decision);
        _coordinator.ObserveSpeakerCandidateDecision(in decision, strongNearEnd, out bool candidateActive, out bool candidateAuthorized, out long generation);

        if (!candidateActive && !TryBeginSpeakerCandidate(in decision, in frame, strongNearEnd, out generation))
            return;

        if (!candidateAuthorized)
        {
            _coordinator.ExtendSpeakerCandidateFrame(generation, in frame, out bool isCurrent, out bool invalidFrame);
            if (!isCurrent)
                return;

            if (invalidFrame)
            {
                SpeakerEvidenceQuery empty = default;
                SpeakerVerificationResult invalid = SpeakerVerificationResult.Unavailable(0, in empty, SpeakerVerificationReason.TimelineGap);
                DenyCandidate(generation, in invalid);
                return;
            }

            Task? update = _speaker.EvidenceChanged;
            if (!TryEvaluateCurrentSpeaker(generation, out SpeakerVerificationResult result, out TimeSpan remaining))
                return;
            if (result.IsFinal)
                ApplySpeakerVerdict(generation, in result);
            else if (update is not null)
                EnsureSpeakerWait(generation, update, remaining);
            return;
        }

        _coordinator.QueueSpeakerConfirmation(generation);
    }

    public void OnTriggerSuspended() { }

    public void OnConversationLeftSpeaking() => _coordinator.ClearCandidateOnTriggerInactive("cleared:not-speaking");

    public void OnPlaybackInactive() => _coordinator.ClearCandidateOnTriggerInactive("cleared:playback-inactive");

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

        SpeakerCandidateId candidateId = _speaker.NewCandidateId();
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

    private bool TryEvaluateCurrentSpeaker(long generation, out SpeakerVerificationResult result, out TimeSpan remaining)
    {
        Debug.Assert(!_coordinator.IsStateLockHeld);
        result = default;
        remaining = Timeout.InfiniteTimeSpan;
        lock (_speakerEvaluationGate)
        {
            if (!_coordinator.TryReadSpeakerQueryOrFinal(generation, out SpeakerEvidenceQuery query, out SpeakerVerificationResult cachedFinal, out bool hasCachedFinal))
                return false;
            if (hasCachedFinal)
            {
                result = cachedFinal;
                return true;
            }

            result = _speaker.Evaluate(in query);
            TimeSpan budget = _speaker.GetInferenceTimeout(SpeakerVerificationPurpose.BargeInCommand);
            long now = _timeProvider.GetTimestamp();
            return _coordinator.TryRecordSpeakerEvaluation(generation, ref result, budget, now, out remaining);
        }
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

        Interlocked.Increment(ref _commandAuthorizedCount);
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

        Interlocked.Increment(ref _commandDeniedCount);
        NearEndDiagnosticsLog.LogCommandDenied(_logger, outcome, candidateId, ownerTurnId, in verdict, in decision);
        _coordinator.ExecuteCleanup(in cleanup);
        _coordinator.StartCooldown();
    }

    private void EnsureSpeakerWait(long generation, Task update, TimeSpan remaining)
    {
        bool hasFiniteTimeout = remaining != Timeout.InfiniteTimeSpan;
        if (!_coordinator.TryArmSpeakerWait(
            generation,
            hasFiniteTimeout,
            out long ownerTurnId,
            out CancellationTokenSource cancellation,
            out CancellationTokenSource? staleToCancel))
        {
            return;
        }

        if (staleToCancel is not null)
        {
            Debug.Assert(!_coordinator.IsStateLockHeld);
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
                try { await update.WaitAsync(remaining, _timeProvider, cancellation.Token).ConfigureAwait(false); }
                catch (TimeoutException) { }

                Task? nextUpdate = _speaker.EvidenceChanged;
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
        }
        catch (Exception ex)
        {
            _logger.LogDebug(ex, "主动近端声纹等待失败: generation={Generation}.", generation);
        }
        finally
        {
            _coordinator.ReleaseSpeakerWait(cancellation);
            cancellation.Dispose();
        }
    }
}
