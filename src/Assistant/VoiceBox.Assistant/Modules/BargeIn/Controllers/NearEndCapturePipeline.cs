using Microsoft.Extensions.Logging;
using System.Diagnostics;
using System.Runtime.ExceptionServices;
using VoiceBox.Assistant.Kernel.Signals;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.BargeIn.Policies;
using VoiceBox.Assistant.Modules.BargeIn.State;
using VoiceBox.Assistant.Modules.TurnBoundary.Models;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Modules.BargeIn.Controllers;

/// <summary>
/// Owns the capture-side operation ordering gate (<c>_feedGate</c>), pending-capture expiry timer
/// creation and the single data-plane fault latch. Drives main-timeline ingestion, ordered ASR
/// direct feeding, deferred pending activation, end-drain finalization, and capture lifecycle
/// teardown without ever touching <see cref="NearEndState"/>'s private state lock directly.
/// </summary>
internal sealed class NearEndCapturePipeline
{
    private readonly NearEndState _state;
    private readonly NearEndEffectExecutor _effects;
    private readonly TimeProvider _timeProvider;
    private readonly ILogger _logger;
    private readonly object _feedGate = new();
    private int _dataPlaneFaultReported;

    public NearEndCapturePipeline(NearEndState state, NearEndEffectExecutor effects, TimeProvider timeProvider, ILogger logger)
    {
        _state = state ?? throw new ArgumentNullException(nameof(state));
        _effects = effects ?? throw new ArgumentNullException(nameof(effects));
        _timeProvider = timeProvider ?? throw new ArgumentNullException(nameof(timeProvider));
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
    }

    public bool IsFeedGateHeld => Monitor.IsEntered(_feedGate);

    public bool IsDirectFeedActive(long activeTurnId) => _state.IsDirectFeedActive(activeTurnId);

    public MainAudioObservation ObserveRecognitionAudio(in ProcessedCaptureFrame frame)
    {
        ReadOnlySpan<float> audio = frame.Audio.Span;
        if (audio.IsEmpty)
            return default;

        NearEndCleanupIntents cleanup = _state.ObserveMainAudio(audio, in frame, out MainAudioObservation observation, out bool hasPendingCapture);
        ExecuteCleanup(in cleanup);
        if (hasPendingCapture)
            TryActivatePendingCapture();
        return observation;
    }

    public void FeedFromRecognitionAudio(ReadOnlySpan<float> audio, MainAudioObservation observation)
    {
        if (audio.IsEmpty)
            return;

        // Every feed drains the still-unfed main timeline range first and holds _feedGate across
        // the provider call so recognition callbacks and control-plane commits never invert order.
        NearEndCaptureStateMachine.Finalization pendingEnd = default;
        try
        {
            lock (_feedGate)
            {
                if (_state.NeedsBacklogDrain(in observation))
                    DrainUnfedMainAudioBeforeFeed(ref pendingEnd);
                if (!pendingEnd.Claimed)
                    FeedFromRecognitionAudioCore(audio, observation, ref pendingEnd);
            }
        }
        finally
        {
            CompleteFinalization(in pendingEnd);
        }
    }

    public bool CommitCapture(in NearEndConfirmationLease lease, in SpeakingDecision confirmed)
    {
        NearEndCleanupIntents commitCleanup = NearEndCleanupIntents.None;
        NearEndCleanupIntents activationCleanup = NearEndCleanupIntents.None;
        ITimer? supersededTimer = null;
        NearEndCaptureStateMachine.Finalization pendingEnd = default;
        bool committed = false;
        try
        {
            lock (_feedGate)
            {
                if (!_state.TryCommitCapture(
                    in lease,
                    confirmed.TurnId,
                    out NearEndCommitIntent intent,
                    out long committedStreamEpoch,
                    out long mainEndSample,
                    out int feedsInFlight,
                    out commitCleanup))
                {
                    return false;
                }

                committed = true;
                Volatile.Write(ref _dataPlaneFaultReported, 0);
                if (intent.IsPending)
                {
                    long operationId = lease.OperationId;
                    TimeSpan budget = TimeSpan.FromMilliseconds(_state.AudioFormat.SamplesToMilliseconds(_state.Options.DrainTimeoutSamples));
                    ITimer timer = _timeProvider.CreateTimer(_ => ExpirePendingCapture(operationId), null, budget, Timeout.InfiniteTimeSpan);
                    supersededTimer = _state.InstallPendingTimer(confirmed.TurnId, operationId, timer);
                    NearEndDiagnosticsLog.LogPendingCaptureRegistered(
                        _logger,
                        confirmed.TurnId,
                        lease.CapturePlan.Source,
                        lease.CapturePlan.StartSample,
                        mainEndSample,
                        committedStreamEpoch,
                        feedsInFlight);
                    TryActivatePendingCaptureOrdered(ref pendingEnd, ref activationCleanup);
                }
                else
                {
                    if (intent.RebasedAfterStreamEpochChange)
                    {
                        NearEndDiagnosticsLog.LogRebasedAfterStreamEpochChange(
                            _logger,
                            confirmed.TurnId,
                            lease.Selection.SelectedEndSample,
                            intent.FirstFeedSample,
                            committedStreamEpoch);
                    }

                    ActiveNearEndPreRollSelection selection = lease.Selection;
                    NearEndDiagnosticsLog.LogCaptureStarted(_logger, _state.AudioFormat, confirmed.TurnId, in selection);
                    DrainUnfedMainAudioBeforeFeed(ref pendingEnd);
                    if (!pendingEnd.Claimed)
                        pendingEnd = _state.TryClaimEndFinalization(confirmed.TurnId);
                }
            }
        }
        finally
        {
            supersededTimer?.Dispose();
            ExecuteCleanup(in commitCleanup);
            ExecuteCleanup(in activationCleanup);
            CompleteFinalization(in pendingEnd);
        }

        return committed;
    }

    public void TryActivatePendingCapture()
    {
        NearEndCleanupIntents cleanup = NearEndCleanupIntents.None;
        NearEndCaptureStateMachine.Finalization pendingEnd = default;
        try
        {
            lock (_feedGate)
                TryActivatePendingCaptureOrdered(ref pendingEnd, ref cleanup);
        }
        finally
        {
            ExecuteCleanup(in cleanup);
            CompleteFinalization(in pendingEnd);
        }
    }

    public void ObserveActiveDuplexFrame(long activeTurnId, in DuplexAudioFrame frame, in BargeInDecision decision)
    {
        double frameMs = NearEndTimelineMath.ComputeFrameDurationMs(in frame);
        NearEndCaptureStateMachine.Finalization finalization = _state.ObserveActiveAudioFrame(
            activeTurnId,
            frame.StreamEpoch,
            frame.EndSampleExclusive,
            frame.HasDiscontinuity,
            frameMs,
            decision.LatestFrameAccepted);
        CompleteFinalization(in finalization);
    }

    public void BeginEndpointObservation() => _state.BeginEndpointObservation();

    public void CompleteEndpointObservation()
    {
        NearEndCaptureStateMachine.Finalization finalization = _state.CompleteEndpointObservation();
        CompleteFinalization(in finalization);
    }

    public void CompleteFinalization(in NearEndCaptureStateMachine.Finalization finalization)
    {
        if (finalization.Claimed)
            EndCapture(finalization.TurnId, finalization.SpeechDuration, finalization.Outcome);
    }

    public bool StopCapture(long turnId, bool startCooldown)
    {
        if (!_state.TryStopCapture(turnId, startCooldown, out _, out NearEndCleanupIntents cleanup))
            return false;

        ExecuteCleanup(in cleanup);
        return true;
    }

    public void AbortCapture(long turnId)
    {
        if (!StopCapture(turnId, startCooldown: true))
            return;

        PlaybackDuckingPolicy.Command restore = _state.RestoreDucking();
        Debug.Assert(!_state.IsLockHeld && !IsFeedGateHeld);
        _effects.ExecuteRestore(in restore);
        _effects.Execute(new NearEndEffect.ResetRecognition(turnId));
    }

    public void Reset()
    {
        Volatile.Write(ref _dataPlaneFaultReported, 0);
        _state.ResetCapture(out long turnId, out NearEndCleanupIntents cleanup);
        ExecuteCleanup(in cleanup);
        Debug.Assert(!_state.IsLockHeld && !IsFeedGateHeld);
        _effects.Execute(new NearEndEffect.ResetRecognition(turnId));
        ClearAudioReservoirs();
    }

    public void ClearAudioReservoirs(long playbackTurnId = 0)
    {
        NearEndCleanupIntents cleanup = _state.ClearReservoirs(playbackTurnId);
        ExecuteCleanup(in cleanup);
    }

    private bool TryActivatePendingCaptureOrdered(
        ref NearEndCaptureStateMachine.Finalization pendingEnd,
        ref NearEndCleanupIntents cleanup,
        bool allowVadFallback = false)
    {
        if (!_state.TryActivatePendingCapture(allowVadFallback, out NearEndState.PendingActivationOutcome activation, out NearEndCleanupIntents stepCleanup))
        {
            if (stepCleanup.PendingTimerToDispose is not null)
                cleanup = stepCleanup;
            return false;
        }

        cleanup = stepCleanup;
        NearEndDiagnosticsLog.LogPendingCaptureActivated(
            _logger,
            activation.TurnId,
            activation.StreamEpoch,
            activation.StartSample,
            activation.EndSampleExclusive,
            activation.Rebased);
        DrainUnfedMainAudioBeforeFeed(ref pendingEnd);
        return true;
    }

    private void ExpirePendingCapture(long operationId)
    {
        NearEndCleanupIntents activationCleanup = NearEndCleanupIntents.None;
        NearEndCleanupIntents expiryCleanup = NearEndCleanupIntents.None;
        NearEndCaptureStateMachine.Finalization pendingEnd = default;
        try
        {
            lock (_feedGate)
                ExpirePendingCaptureOrdered(operationId, ref pendingEnd, ref activationCleanup, ref expiryCleanup);
        }
        finally
        {
            ExecuteCleanup(in activationCleanup);
            ExecuteCleanup(in expiryCleanup);
            CompleteFinalization(in pendingEnd);
        }
    }

    private void ExpirePendingCaptureOrdered(
        long operationId,
        ref NearEndCaptureStateMachine.Finalization pendingEnd,
        ref NearEndCleanupIntents activationCleanup,
        ref NearEndCleanupIntents expiryCleanup)
    {
        if (!_state.TryGetPendingCaptureForExpiry(operationId, out NearEndCaptureStateMachine.PendingCapture expired))
            return;

        // At the deadline a missing VAD location may fall back to the stored start. Deliver any
        // retained PCM before closing, including when the device never sends another callback.
        if (TryActivatePendingCaptureOrdered(ref pendingEnd, ref activationCleanup))
            return;
        if (expired.Plan.PreferEndpointVadStart)
        {
            TryActivatePendingCaptureOrdered(ref pendingEnd, ref activationCleanup, allowVadFallback: true);
            if (pendingEnd.Claimed)
                return;
        }

        if (!_state.TryExpirePendingCapture(expired.TurnId, out long mainEnd, out NearEndCaptureStateMachine.Finalization expiredEnd, out expiryCleanup))
            return;

        NearEndDiagnosticsLog.LogPendingCaptureExpired(_logger, expired.TurnId, expired.Plan.StartSample, mainEnd, expiredEnd.Claimed);
        if (expiredEnd.Claimed)
            pendingEnd = expiredEnd;
    }

    private void DrainUnfedMainAudioBeforeFeed(ref NearEndCaptureStateMachine.Finalization pendingEnd)
    {
        if (!_state.TrySnapshotBacklog(out MainAudioObservation observation, out float[] audio))
            return;

        FeedFromRecognitionAudioCore(audio, observation, ref pendingEnd);
    }

    private void FeedFromRecognitionAudioCore(
        ReadOnlySpan<float> audio,
        MainAudioObservation observation,
        ref NearEndCaptureStateMachine.Finalization pendingEnd)
    {
        if (audio.IsEmpty)
            return;

        NearEndCaptureStateMachine.FeedDecision feed = _state.ReserveFeed(in observation);
        if (!feed.Handled)
            return;

        if (feed.Reservation.IsValid)
        {
            NearEndFeedReservation reservation = feed.Reservation;
            int offset = checked((int)(reservation.StartSample - observation.StartSample));
            int length = checked((int)(reservation.EndSampleExclusive - reservation.StartSample));
            Exception? feedError = null;
            bool accepted = false;
            bool attached = false;
            try
            {
                Debug.Assert(!_state.IsLockHeld);
                NearEndEffectResult result = _effects.FeedRecognition(reservation.TurnId, audio.Slice(offset, length));
                accepted = result.Succeeded;
                attached = result.HasAttachedSession;
            }
            catch (Exception ex)
            {
                feedError = ex;
            }

            NearEndCaptureStateMachine.Finalization finalization = _state.CompleteFeed(
                reservation.TurnId,
                in reservation,
                accepted ? length : 0,
                failed: feedError is not null || !accepted);
            if (feedError is null && !accepted)
                ReportDataPlaneFault(attached ? "asr-feed-queue-overflow" : "asr-pending-queue-overflow");
            if (finalization.Claimed)
                pendingEnd = finalization;
            if (feedError is not null)
                ExceptionDispatchInfo.Capture(feedError).Throw();
            return;
        }

        if (feed.Finalized)
            pendingEnd = new NearEndCaptureStateMachine.Finalization(true, feed.TurnId, feed.SpeechDuration, feed.Outcome);
    }

    private void EndCapture(long turnId, TimeSpan speechDuration, ActiveEndDrainOutcome drainOutcome)
    {
        Debug.Assert(!_state.IsLockHeld && !IsFeedGateHeld);
        if (!_state.TryStopCapture(turnId, startCooldown: true, out NearEndState.ActiveCaptureAudioStats stats, out NearEndCleanupIntents cleanup))
            return;

        ExecuteCleanup(in cleanup);
        NearEndDiagnosticsLog.LogCaptureEnded(
            _logger,
            _state.AudioFormat,
            turnId,
            speechDuration,
            stats.PreRollSource,
            stats.PreRollSamples,
            stats.DirectFeedSamples,
            drainOutcome);
        _effects.Execute(new NearEndEffect.PublishSpeechEnded(turnId, speechDuration));
    }

    private void ExecuteCleanup(in NearEndCleanupIntents cleanup)
    {
        if (cleanup.IsEmpty)
            return;

        Debug.Assert(!_state.IsLockHeld && !IsFeedGateHeld);
        _effects.ExecuteCleanup(in cleanup);
    }

    private void ReportDataPlaneFault(string detail)
    {
        if (Interlocked.Exchange(ref _dataPlaneFaultReported, 1) != 0)
            return;

        Debug.Assert(!_state.IsLockHeld);
        _effects.Execute(new NearEndEffect.ReportDataPlaneFault(new AssistantFailure("VBX-CTRL-018", "capacity", "active-near-end-data-plane", detail)));
    }
}
