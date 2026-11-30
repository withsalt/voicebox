using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.BargeIn.Buffering;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.BargeIn.Policies;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Modules.BargeIn.State;

/// <summary>
/// Single lock-owning state aggregate for the near-end data plane. Owns the private state lock
/// (<c>_lock</c>) and all pure in-memory transitions across timeline, endpoint, candidate,
/// confirmation journal, capture, ducking and handle slots. Holds zero external ports, loggers,
/// clocks, task trackers or operation gates; every external cleanup is returned via value-type
/// <see cref="NearEndCleanupIntents"/> for lock-free execution by the calling coordinator.
/// </summary>
internal sealed class NearEndState
{
    private readonly object _lock = new();
    private readonly BargeInRuntimeOptions _options;
    private readonly AssistantAudioFormat _audioFormat;
    private readonly NearEndTimelineBuffer _timeline;
    private readonly NearEndEndpointTracker _endpoint;
    private readonly NearEndCandidateStateMachine _candidate;
    private readonly NearEndCaptureStateMachine _capture;
    private readonly NearEndConfirmationJournal _journal;
    private readonly NearEndPendingTimerSlot _pendingTimer;
    private readonly PlaybackDuckingPolicy? _ducking;
    private readonly NearEndSpeakerWaitSlot? _speakerWait;
    private long _cooldownUntilTicks;
    private string _lastCandidateOutcome = "none";

    public readonly record struct ActiveCaptureAudioStats(string PreRollSource, int PreRollSamples, long DirectFeedSamples);

    public readonly record struct PendingActivationOutcome(long TurnId, long StreamEpoch, long StartSample, long EndSampleExclusive, bool Rebased);

    public readonly record struct PreparedConfirmation(
        bool IdentityRequired,
        long Generation,
        SpeakerCandidateId CandidateId,
        long OwnerTurnId,
        BargeInDecision Decision,
        SpeakerVerificationResult SpeakerResult,
        NearEndCaptureStart CaptureStart);

    public NearEndState(
        BargeInRuntimeOptions options,
        AssistantAudioFormat audioFormat,
        NearEndTimelineBuffer timeline,
        NearEndEndpointTracker endpoint,
        NearEndCandidateStateMachine candidate,
        NearEndCaptureStateMachine capture,
        NearEndConfirmationJournal journal,
        NearEndPendingTimerSlot pendingTimer,
        PlaybackDuckingPolicy? ducking,
        NearEndSpeakerWaitSlot? speakerWait)
    {
        _options = options ?? throw new ArgumentNullException(nameof(options));
        _audioFormat = audioFormat ?? throw new ArgumentNullException(nameof(audioFormat));
        _timeline = timeline ?? throw new ArgumentNullException(nameof(timeline));
        _endpoint = endpoint ?? throw new ArgumentNullException(nameof(endpoint));
        _candidate = candidate ?? throw new ArgumentNullException(nameof(candidate));
        _capture = capture ?? throw new ArgumentNullException(nameof(capture));
        _journal = journal ?? throw new ArgumentNullException(nameof(journal));
        _pendingTimer = pendingTimer ?? throw new ArgumentNullException(nameof(pendingTimer));
        _ducking = ducking;
        _speakerWait = speakerWait;
    }

    public BargeInRuntimeOptions Options => _options;

    public AssistantAudioFormat AudioFormat => _audioFormat;

    public bool IsLockHeld => Monitor.IsEntered(_lock);

    public long ReadActiveTurnIdVolatile() => _capture.ReadActiveTurnIdVolatile();

    public bool IsInCooldown() => Environment.TickCount64 < Volatile.Read(ref _cooldownUntilTicks);

    public void StartCooldown()
    {
        if (_options.ActiveNearEndCooldownMs > 0)
            Volatile.Write(ref _cooldownUntilTicks, Environment.TickCount64 + _options.ActiveNearEndCooldownMs);
    }

    // ---------------------------------------------------------------------------------------
    // Diagnostics
    // ---------------------------------------------------------------------------------------

    public ActiveNearEndDiagnosticSnapshot GetDiagnosticSnapshot()
    {
        lock (_lock)
        {
            return new ActiveNearEndDiagnosticSnapshot(
                _candidate.Active,
                _candidate.Authorized,
                _candidate.Decision.EndSampleExclusive,
                _timeline.EndSample,
                _capture.ActiveTurnId,
                _lastCandidateOutcome,
                _journal.HasQueued,
                _candidate.CandidateId.Value,
                _candidate.DtdInterruptObserved);
        }
    }

    public ActiveNearEndProcessingState GetProcessingState()
    {
        lock (_lock)
            return new ActiveNearEndProcessingState(_capture.ActiveTurnId != 0, _candidate.Active || _endpoint.CandidateActive);
    }

    // ---------------------------------------------------------------------------------------
    // Timeline ingestion, direct feed & capture lifecycle
    // ---------------------------------------------------------------------------------------

    public NearEndCleanupIntents ObserveMainAudio(
        ReadOnlySpan<float> audio,
        in ProcessedCaptureFrame frame,
        out MainAudioObservation observation,
        out bool hasPendingCapture)
    {
        NearEndCleanupIntents cleanup = NearEndCleanupIntents.None;
        lock (_lock)
        {
            CaptureRange sourceRange = frame.SourceRange;
            bool discontinuity = _timeline.Add(audio, in sourceRange, frame.HasDiscontinuity);
            if (discontinuity)
            {
                PlaybackDuckingPolicy.Command restore = RestoreDuckingLocked();
                _capture.ClearSpeechOrigin();
                _journal.ClearResumedSpeech();
                ClearCandidateAndAnchorLocked(out SpeakerCandidateId cancelled, out CancellationTokenSource? waitToCancel);
                _endpoint.ClearCandidate();
                _capture.ForceEndDrain("capture-discontinuity");
                if (_capture.ActiveTurnId == 0)
                    _capture.SetFeedWatermark(sourceRange.EndSampleExclusive);
                if (_capture.RebasePending(_timeline.StreamEpoch, _timeline.EndSample) &&
                    _endpoint.UnownedObserved &&
                    _endpoint.UnownedStreamEpoch != _timeline.StreamEpoch)
                {
                    _endpoint.ClearUnowned();
                }

                cleanup = new NearEndCleanupIntents(cancelled, waitToCancel, PendingTimerToDispose: null, restore);
            }

            observation = new MainAudioObservation(
                _timeline.Generation,
                sourceRange.StreamEpoch,
                sourceRange.StartSample,
                sourceRange.EndSampleExclusive,
                discontinuity);
            hasPendingCapture = _capture.HasPendingCapture;
        }

        return cleanup;
    }

    public bool NeedsBacklogDrain(in MainAudioObservation observation)
    {
        lock (_lock)
        {
            if (_capture.ActiveTurnId == 0 || !_capture.DirectFeed)
                return false;
            return observation.StartSample != _capture.DirectFeedNextSample || observation.EndSample != _timeline.EndSample;
        }
    }

    public bool TrySnapshotBacklog(out MainAudioObservation observation, out float[] audio)
    {
        lock (_lock)
        {
            if (_capture.ActiveTurnId == 0 || !_capture.DirectFeed)
            {
                observation = default;
                audio = [];
                return false;
            }

            long startSample = _capture.DirectFeedNextSample;
            long endSample = _timeline.EndSample;
            if (endSample <= startSample || !_timeline.TrySnapshotRange(_timeline.StreamEpoch, startSample, endSample, out audio))
            {
                observation = default;
                audio = [];
                return false;
            }

            observation = new MainAudioObservation(_timeline.Generation, _timeline.StreamEpoch, startSample, endSample, HasDiscontinuity: false);
            return true;
        }
    }

    public NearEndCaptureStateMachine.FeedDecision ReserveFeed(in MainAudioObservation observation)
    {
        lock (_lock)
            return _capture.ReserveFeed(in observation, _timeline.Generation, _timeline.StreamEpoch);
    }

    public NearEndCaptureStateMachine.Finalization CompleteFeed(long turnId, in NearEndFeedReservation reservation, int acceptedSamples, bool failed)
    {
        lock (_lock)
        {
            if (acceptedSamples > 0)
                _capture.AddSamples(turnId, acceptedSamples);
            _capture.CompleteFeed(turnId, in reservation, failed);
            return _capture.TryClaimEndFinalization(out TimeSpan speechDuration, out ActiveEndDrainOutcome outcome)
                ? new NearEndCaptureStateMachine.Finalization(true, turnId, speechDuration, outcome)
                : NearEndCaptureStateMachine.Finalization.None;
        }
    }

    public bool IsDirectFeedActive(long activeTurnId)
    {
        lock (_lock)
            return _capture.IsActive(activeTurnId) && _capture.DirectFeed;
    }

    public NearEndCaptureStateMachine.Finalization ObserveActiveAudioFrame(
        long activeTurnId,
        long streamEpoch,
        long endSampleExclusive,
        bool hasDiscontinuity,
        double frameMs,
        bool latestNearEndSpeech)
    {
        lock (_lock)
        {
            bool latestSpeechActive = _endpoint.IsLatestSpeechActive(latestNearEndSpeech);
            return _capture.ObserveAudioFrame(
                activeTurnId,
                streamEpoch,
                endSampleExclusive,
                hasDiscontinuity,
                frameMs,
                latestSpeechActive,
                _options.ActiveNearEndEndSilenceMs,
                _options.DrainTimeoutSamples);
        }
    }

    public void BeginEndpointObservation()
    {
        lock (_lock)
            _capture.BeginEndpointObservation();
    }

    public NearEndCaptureStateMachine.Finalization CompleteEndpointObservation()
    {
        lock (_lock)
            return _capture.CompleteEndpointObservation();
    }

    public NearEndCaptureStateMachine.Finalization TryClaimEndFinalization(long turnId)
    {
        lock (_lock)
        {
            return _capture.TryClaimEndFinalization(out TimeSpan speechDuration, out ActiveEndDrainOutcome outcome)
                ? new NearEndCaptureStateMachine.Finalization(true, turnId, speechDuration, outcome)
                : NearEndCaptureStateMachine.Finalization.None;
        }
    }

    public bool TryCommitCapture(
        in NearEndConfirmationLease lease,
        long turnId,
        out NearEndCommitIntent intent,
        out long committedStreamEpoch,
        out long mainEndSample,
        out int feedsInFlight,
        out NearEndCleanupIntents cleanup)
    {
        intent = default;
        committedStreamEpoch = 0;
        mainEndSample = 0;
        feedsInFlight = 0;
        cleanup = NearEndCleanupIntents.None;
        lock (_lock)
        {
            if (_capture.ActiveTurnId != 0 || _capture.HasPendingCapture)
                return false;
            if (!_journal.TryCommit(in lease, out (long Generation, long StartSample)? locatedVadStart, out long resumedSpeechEndSample))
                return false;

            _capture.ClearEndDrain();
            committedStreamEpoch = _timeline.StreamEpoch;
            mainEndSample = _timeline.EndSample;
            feedsInFlight = _capture.DirectFeedsInFlight;
            NearEndCaptureStart captureStart = lease.CaptureStart;
            BargeInDecision decision = lease.Decision;
            intent = NearEndCapturePlanner.PlanCommit(
                in captureStart,
                in decision,
                committedStreamEpoch,
                _timeline.Generation,
                mainEndSample,
                locatedVadStart,
                resumedSpeechEndSample,
                _endpoint.UnownedObserved,
                _options.PreRollSamples);

            NearEndSpeechOrigin speechOrigin = intent.SpeechOrigin;
            if (intent.IsPending)
            {
                NearEndCapturePlan pendingPlan = intent.PendingPlan;
                _capture.BeginPending(turnId, in pendingPlan, in lease, intent.SpeechDurationMs, in speechOrigin);
                cleanup = new NearEndCleanupIntents(default, null, _pendingTimer.TakeForDispose(), RestoreDuckingLocked());
            }
            else
            {
                _capture.Start(turnId, intent.FirstFeedSample, intent.SpeechDurationMs, lease.Selection.Source, lease.Selection.Samples, in speechOrigin);
                if (_endpoint.ReconcileOnCaptureActive(
                    committedStreamEpoch,
                    intent.FirstFeedSample,
                    mainEndSample,
                    lease.EndpointVadCandidate,
                    intent.RebasedAfterStreamEpochChange,
                    requireAcknowledgedEndpoint: true,
                    in speechOrigin,
                    out long drainTargetSample))
                {
                    _capture.BeginDrain(committedStreamEpoch, drainTargetSample, hasDiscontinuity: false, _options.DrainTimeoutSamples);
                }
            }

            return true;
        }
    }

    /// <summary>
    /// Installs the expiry timer only while the matching pending capture is still active. Returns
    /// any superseded timer (or the supplied timer if the pending capture already finished) for
    /// lock-free disposal.
    /// </summary>
    public ITimer? InstallPendingTimer(long turnId, long operationId, ITimer timer)
    {
        lock (_lock)
        {
            if (!_capture.TryGetPending(out NearEndCaptureStateMachine.PendingCapture pending) ||
                pending.TurnId != turnId ||
                pending.Lease.OperationId != operationId)
            {
                return timer;
            }

            return _pendingTimer.Replace(timer);
        }
    }

    public bool TryActivatePendingCapture(bool allowVadFallback, out PendingActivationOutcome outcome, out NearEndCleanupIntents cleanup)
    {
        outcome = default;
        cleanup = NearEndCleanupIntents.None;
        lock (_lock)
        {
            if (!_capture.TryGetPending(out NearEndCaptureStateMachine.PendingCapture pending))
            {
                ITimer? strayTimer = _pendingTimer.TakeForDispose();
                if (strayTimer is not null)
                    cleanup = new NearEndCleanupIntents(default, null, strayTimer, default);
                return false;
            }

            if (_capture.DirectFeedsInFlight != 0)
                return false;
            if (!_timeline.TryGetBounds(out long streamEpoch, out long retainedStartSample, out long endSample))
                return false;

            NearEndCapturePlan pendingPlan = pending.Plan;
            BargeInDecision pendingDecision = pending.Lease.Decision;
            NearEndActivationIntent intent = NearEndCapturePlanner.PlanActivation(
                in pendingPlan,
                in pendingDecision,
                streamEpoch,
                retainedStartSample,
                endSample,
                _endpoint,
                _options.PreRollSamples,
                ComputeMaxCandidateAgeSamples(),
                allowVadFallback);
            if (!intent.CanActivate)
                return false;

            if (!_capture.ActivatePending(intent.StartSample, intent.SpeechDurationMs))
            {
                cleanup = new NearEndCleanupIntents(default, null, _pendingTimer.TakeForDispose(), default);
                return false;
            }

            NearEndSpeechOrigin speechOrigin = _capture.SpeechOrigin;
            if (_endpoint.ReconcileOnCaptureActive(
                intent.StreamEpoch,
                intent.StartSample,
                intent.EndSampleExclusive,
                intent.LocatedVad || pending.Plan.EndpointVadCandidate,
                intent.Rebased,
                requireAcknowledgedEndpoint: false,
                in speechOrigin,
                out long drainTargetSample))
            {
                _capture.BeginDrain(intent.StreamEpoch, drainTargetSample, hasDiscontinuity: false, _options.DrainTimeoutSamples);
            }

            cleanup = new NearEndCleanupIntents(default, null, _pendingTimer.TakeForDispose(), default);
            outcome = new PendingActivationOutcome(pending.TurnId, intent.StreamEpoch, intent.StartSample, intent.EndSampleExclusive, intent.Rebased);
            return true;
        }
    }

    public bool TryGetPendingCaptureForExpiry(long operationId, out NearEndCaptureStateMachine.PendingCapture pending)
    {
        lock (_lock)
        {
            if (_capture.TryGetPending(out NearEndCaptureStateMachine.PendingCapture current) && current.Lease.OperationId == operationId)
            {
                pending = current;
                return true;
            }

            pending = default;
            return false;
        }
    }

    public bool TryExpirePendingCapture(
        long turnId,
        out long mainEndSample,
        out NearEndCaptureStateMachine.Finalization finalization,
        out NearEndCleanupIntents cleanup)
    {
        mainEndSample = 0;
        finalization = NearEndCaptureStateMachine.Finalization.None;
        cleanup = NearEndCleanupIntents.None;
        lock (_lock)
        {
            if (_capture.ActiveTurnId != turnId)
                return false;

            long streamEpoch = _timeline.StreamEpoch;
            mainEndSample = _timeline.EndSample;
            if (_capture.Pending)
            {
                _capture.ActivatePending(mainEndSample, speechDurationMs: 0);
                cleanup = new NearEndCleanupIntents(default, null, _pendingTimer.TakeForDispose(), default);
            }

            _endpoint.ClearCandidate();
            _endpoint.ClearUnowned();
            _capture.BeginDrain(streamEpoch, mainEndSample, hasDiscontinuity: false, _options.DrainTimeoutSamples);
            if (_capture.TryClaimEndFinalization(out TimeSpan speechDuration, out ActiveEndDrainOutcome outcome))
                finalization = new NearEndCaptureStateMachine.Finalization(true, turnId, speechDuration, outcome);
            return true;
        }
    }

    public bool TryStopCapture(long turnId, bool startCooldown, out ActiveCaptureAudioStats stats, out NearEndCleanupIntents cleanup)
    {
        stats = default;
        cleanup = NearEndCleanupIntents.None;
        lock (_lock)
        {
            if (_capture.ActiveTurnId != turnId)
                return false;

            stats = new ActiveCaptureAudioStats(_capture.PreRollSource, _capture.PreRollSamples, _capture.DirectFeedSamples);
            _capture.Stop();
            ITimer? timerToDispose = _pendingTimer.TakeForDispose();
            _endpoint.ClearCaptureObservation();
            _journal.Clear();
            _endpoint.ClearCandidate();
            _endpoint.ClearUnowned();
            ClearCandidateAndAnchorLocked(out SpeakerCandidateId cancelled, out CancellationTokenSource? waitToCancel);
            if (startCooldown)
                StartCooldown();

            cleanup = new NearEndCleanupIntents(cancelled, waitToCancel, timerToDispose, PlaybackRestore: default);
            return true;
        }
    }

    public void ResetCapture(out long activeTurnId, out NearEndCleanupIntents cleanup)
    {
        lock (_lock)
        {
            PlaybackDuckingPolicy.Command restore = RestoreDuckingLocked();
            activeTurnId = _capture.ActiveTurnId;
            _capture.Stop();
            ITimer? timerToDispose = _pendingTimer.TakeForDispose();
            _endpoint.ClearCaptureObservation();
            _journal.Clear();
            _endpoint.ClearCandidate();
            _endpoint.ClearUnowned();
            Volatile.Write(ref _cooldownUntilTicks, 0);
            ClearCandidateAndAnchorLocked(out SpeakerCandidateId cancelled, out CancellationTokenSource? waitToCancel);
            cleanup = new NearEndCleanupIntents(cancelled, waitToCancel, timerToDispose, restore);
        }
    }

    public NearEndCleanupIntents ClearReservoirs(long playbackTurnId)
    {
        lock (_lock)
        {
            // A pending or active barge-in capture owns the current timeline and its pre-roll.
            // A later playback boundary must not erase the utterance it is still assembling.
            if (_capture.HasPendingCapture || _capture.ActiveTurnId != 0)
                return NearEndCleanupIntents.None;

            if (playbackTurnId > 0)
            {
                bool sameOwner = (_candidate.Active && _candidate.OwnerTurnId == playbackTurnId) ||
                    (_journal.TryPeekActive(out NearEndConfirmationLease queued) && queued.OwnerTurnId == playbackTurnId);
                if (sameOwner)
                    return NearEndCleanupIntents.None;
            }

            ClearCandidateAndAnchorLocked(out SpeakerCandidateId cancelled, out CancellationTokenSource? waitToCancel);
            PlaybackDuckingPolicy.Command restore = RestoreDuckingLocked();
            _timeline.Clear();
            _capture.ResetFeedWatermark();
            // Playback start retires the previous reply's pending and acquired confirmations
            // together with their audio. A producer may still enqueue its now-stale operation.
            _journal.Clear();
            _endpoint.ClearCandidate();
            _endpoint.ClearUnowned();
            return new NearEndCleanupIntents(cancelled, waitToCancel, PendingTimerToDispose: null, restore);
        }
    }

    // ---------------------------------------------------------------------------------------
    // Confirmation planning & journal transitions
    // ---------------------------------------------------------------------------------------

    public bool ObserveQueuedDuplexFrame(in DuplexAudioFrame frame, bool latestNearEndSpeech)
    {
        lock (_lock)
        {
            if (!_journal.TryPeekActive(out NearEndConfirmationLease queued))
                return false;

            if (!frame.HasDiscontinuity && frame.StreamEpoch == queued.Selection.StreamEpoch && _endpoint.IsLatestSpeechActive(latestNearEndSpeech))
                _journal.RecordResumedSpeech(frame.StreamEpoch, frame.EndSampleExclusive);
            return true;
        }
    }

    public bool TryPrepareAcousticConfirmation(
        long ownerTurnId,
        in BargeInDecision decision,
        out PreparedConfirmation prepared,
        out bool logCannotStart,
        out string cannotStartOutcome,
        out NearEndCleanupIntents cleanup)
    {
        lock (_lock)
        {
            return TryPrepareConfirmationLocked(
                identityRequired: false,
                generation: 0,
                candidateId: default,
                ownerTurnId,
                candidateStreamEpoch: 0,
                candidateMainStartSample: -1,
                in decision,
                speakerResult: default,
                out prepared,
                out logCannotStart,
                out cannotStartOutcome,
                out cleanup);
        }
    }

    public bool TryPrepareSpeakerConfirmation(
        long generation,
        out PreparedConfirmation prepared,
        out BargeInDecision failedDecision,
        out bool logCannotStart,
        out string cannotStartOutcome,
        out NearEndCleanupIntents cleanup)
    {
        prepared = default;
        failedDecision = default;
        logCannotStart = false;
        cannotStartOutcome = string.Empty;
        cleanup = NearEndCleanupIntents.None;
        lock (_lock)
        {
            if (!_candidate.Active || !_candidate.Authorized || !_candidate.IsCurrent(generation) || _capture.ActiveTurnId != 0)
            {
                _lastCandidateOutcome = "skipped:candidate-state-mismatch";
                return false;
            }

            BargeInDecision decision = _candidate.AuthorizedDecision;
            failedDecision = decision;
            return TryPrepareConfirmationLocked(
                identityRequired: true,
                generation,
                _candidate.CandidateId,
                _candidate.OwnerTurnId,
                _candidate.StreamEpoch,
                _candidate.MainStartSample,
                in decision,
                _candidate.SpeakerResult,
                out prepared,
                out logCannotStart,
                out cannotStartOutcome,
                out cleanup);
        }
    }

    public bool TryQueueConfirmation(long operationId, in PreparedConfirmation prepared, out long queuedCandidateId, out long queuedMainEnd)
    {
        queuedCandidateId = 0;
        queuedMainEnd = 0;
        lock (_lock)
        {
            if (_journal.HasQueued || _capture.ActiveTurnId != 0 || _capture.HasPendingCapture)
                return false;
            if (prepared.IdentityRequired && !_candidate.IsCurrent(prepared.Generation))
                return false;

            var lease = new NearEndConfirmationLease(
                operationId,
                prepared.CandidateId,
                prepared.OwnerTurnId,
                prepared.CaptureStart,
                prepared.Decision,
                prepared.CaptureStart.Plan.EndpointVadCandidate,
                prepared.IdentityRequired,
                prepared.IdentityRequired,
                prepared.SpeakerResult);
            if (!_journal.TryQueue(in lease))
                return false;

            _lastCandidateOutcome = prepared.CaptureStart.IsReady ? "queued:confirmation" : "queued:confirmation-pending-capture";
            queuedCandidateId = prepared.CandidateId.Value;
            queuedMainEnd = _timeline.EndSample;
            return true;
        }
    }

    public NearEndCleanupIntents DiscardPendingConfirmation(long operationId)
    {
        lock (_lock)
        {
            PlaybackDuckingPolicy.Command restore = RestoreDuckingLocked();
            if (_journal.TryDiscardPending(operationId))
                _lastCandidateOutcome = "failed:confirmation-overflow";
            return new NearEndCleanupIntents(default, null, PendingTimerToDispose: null, restore);
        }
    }

    public NearEndCleanupIntents ClearSpeakerCandidateAfterQueued(long generation)
    {
        lock (_lock)
        {
            if (!_candidate.IsCurrent(generation))
                return NearEndCleanupIntents.None;

            // The candidate has been handed to the control plane; release module-private state
            // while keeping cached speaker embeddings reusable (no external CancelSpeakerCandidate).
            _candidate.Clear();
            _candidate.ClearDeniedAnchor();
            CancellationTokenSource? waitToCancel = _speakerWait?.TakeForCancel();
            return new NearEndCleanupIntents(default, waitToCancel, PendingTimerToDispose: null, PlaybackRestore: default);
        }
    }

    public bool TryAcquireConfirmation(long operationId, out NearEndConfirmationLease lease)
    {
        lock (_lock)
            return _journal.TryAcquire(operationId, out lease);
    }

    public NearEndCleanupIntents AbortConfirmation(in NearEndConfirmationLease lease)
    {
        lock (_lock)
        {
            if (!_journal.TryAbort(in lease))
                return NearEndCleanupIntents.None;

            return new NearEndCleanupIntents(default, null, PendingTimerToDispose: null, RestoreDuckingLocked());
        }
    }

    // ---------------------------------------------------------------------------------------
    // Endpoint VAD alignment transitions
    // ---------------------------------------------------------------------------------------

    public void ObserveEndpointSpeechStarted()
    {
        lock (_lock)
        {
            // A fresh VAD onset definitively separates this utterance from any endpoint that was
            // retained while the prior DTD candidate was still forming.
            _endpoint.ClearUnowned();
            _candidate.ClearDeniedAnchor();
            if (_capture.DirectFeed)
            {
                _endpoint.MarkCaptureSpeechActive();
                // Synchronous VAD facts can lag the DTD endpoint in sample coordinates. A
                // fresh onset must reopen capture even before recognition catches up to it.
                _capture.TryResumeFromDrain(_timeline.StreamEpoch);
                return;
            }

            _endpoint.RestartCandidate();
        }
    }

    public bool ObserveEndpointSpeechAudio(ReadOnlySpan<float> audio)
    {
        lock (_lock)
        {
            if (_capture.DirectFeed)
            {
                _endpoint.MarkCaptureSpeechActive();
                _capture.TryResumeFromDrain(_timeline.StreamEpoch);
                return false;
            }

            // IVoiceActivityDetectService promises that OnSpeaking contains audio from Predict.
            // Locate that exact chunk in the main-AEC timeline instead of estimating its start
            // from the later fused decision window.
            if (!_endpoint.CandidateActive)
                _endpoint.BeginCandidate();

            if (_endpoint.CandidateGeneration == _timeline.Generation &&
                _endpoint.TryLocate(audio, out long streamEpoch, out long startSample, out long endSample) &&
                (_endpoint.CandidateStreamEpoch == 0 || _endpoint.CandidateStreamEpoch == streamEpoch))
            {
                _endpoint.ExtendCandidate(streamEpoch, startSample, endSample);
                if (_journal.TryPeekActive(out NearEndConfirmationLease lease) && lease.CapturePlan.PreferEndpointVadStart)
                {
                    BargeInDecision leaseDecision = lease.Decision;
                    if (_endpoint.TryGetCandidateStart(in leaseDecision, ComputeMaxCandidateAgeSamples(), out _, out long onset, out _))
                        _journal.RecordVadStart(_timeline.Generation, onset);
                }
            }

            return _capture.HasPendingCapture;
        }
    }

    public void ObserveUnownedEndpointSpeechEnded()
    {
        lock (_lock)
        {
            _endpoint.RecordUnowned(_timeline.Generation, _timeline.StreamEpoch, _timeline.EndSample);
            // SpeechEnded arrived while the speaker verdict is still pending: the candidate's
            // input is complete, and the bounded wait for the verdict continues on its own.
            _candidate.TryMarkEndpointObserved(_timeline.StreamEpoch, _timeline.EndSample);
        }
    }

    public NearEndCaptureStateMachine.Finalization ObserveEndpointSpeechEnded(bool captureCommittedAfterEndpoint)
    {
        lock (_lock)
        {
            if (_capture.DirectFeed && captureCommittedAfterEndpoint &&
                (!_endpoint.UnownedObserved || _endpoint.UnownedProcessed ||
                 _endpoint.UnownedGeneration != _timeline.Generation ||
                 _endpoint.UnownedStreamEpoch != _timeline.StreamEpoch))
            {
                // Commit already retired this queued endpoint, or a fresh onset superseded it.
                return NearEndCaptureStateMachine.Finalization.None;
            }

            long endpointSample = captureCommittedAfterEndpoint ? _endpoint.UnownedEndSample : _timeline.EndSample;
            if (_capture.ActiveTurnId != 0 && _capture.EndpointPredatesSpeech(_timeline.StreamEpoch, endpointSample))
            {
                _endpoint.ClearUnowned();
                _endpoint.ClearCandidate();
                _endpoint.ClearCaptureObservation();
                return NearEndCaptureStateMachine.Finalization.None;
            }

            _endpoint.ClearCandidate();
            if (_capture.DirectFeed)
            {
                _endpoint.MarkCaptureSpeechEnded();
                long activeTurnId = _capture.ActiveTurnId;
                // VAD already waited for its own silence threshold. Drain the observed primary
                // audio now; in-flight endpoint observations and feeds still protect the tail.
                _capture.BeginDrain(_timeline.StreamEpoch, _timeline.EndSample, hasDiscontinuity: false, _options.DrainTimeoutSamples);
                NearEndCaptureStateMachine.Finalization finalization =
                    _capture.TryClaimEndFinalization(out TimeSpan speechDuration, out ActiveEndDrainOutcome drainOutcome)
                        ? new NearEndCaptureStateMachine.Finalization(true, activeTurnId, speechDuration, drainOutcome)
                        : NearEndCaptureStateMachine.Finalization.None;
                _endpoint.ClearUnowned();
                return finalization;
            }

            if (_capture.Pending)
            {
                // The committed capture is still waiting for its first main-timeline frame. Keep
                // the VAD endpoint as the utterance tail for activation instead of dropping it.
                if (!_endpoint.UnownedObserved)
                    _endpoint.RecordUnowned(_timeline.Generation, _timeline.StreamEpoch, _timeline.EndSample);
                _endpoint.MarkUnownedProcessed();
            }
            else if (_endpoint.UnownedObserved)
            {
                _endpoint.MarkUnownedProcessed();
            }

            return NearEndCaptureStateMachine.Finalization.None;
        }
    }

    public bool TryLocate(ReadOnlySpan<float> audio, out long streamEpoch, out long startSample, out long endSample)
    {
        lock (_lock)
            return _timeline.TryLocate(audio, out streamEpoch, out startSample, out endSample);
    }

    // ---------------------------------------------------------------------------------------
    // Acoustic ducking transitions
    // ---------------------------------------------------------------------------------------

    public PlaybackDuckingPolicy.CommandBatch UpdateDucking(in DuplexAudioFrame frame, in BargeInDecision decision, long ownerTurnId)
    {
        lock (_lock)
        {
            return _ducking is null
                ? default
                : _ducking.Update(in frame, in decision, _journal.HasPending, ownerTurnId, _options.PlaybackDuckGain, _options.PlaybackDuckReleaseMs);
        }
    }

    public PlaybackDuckingPolicy.Command RestoreDucking()
    {
        lock (_lock)
            return RestoreDuckingLocked();
    }

    public void RollbackDuck(long sequence)
    {
        lock (_lock)
            _ducking?.RollbackDuck(sequence);
    }

    // ---------------------------------------------------------------------------------------
    // Speaker trigger & evaluation transitions
    // ---------------------------------------------------------------------------------------

    public NearEndCleanupIntents ClearCandidateOnTriggerInactive(string outcome)
    {
        lock (_lock)
        {
            if (_candidate.Active)
                _lastCandidateOutcome = outcome;

            ClearCandidatePreservingAnchorLocked(out SpeakerCandidateId cancelled, out CancellationTokenSource? waitToCancel);
            return new NearEndCleanupIntents(cancelled, waitToCancel, PendingTimerToDispose: null, PlaybackRestore: default);
        }
    }

    public void ObserveSpeakerCandidateDecision(in BargeInDecision decision, bool strongNearEnd, out bool active, out bool authorized, out long generation)
    {
        lock (_lock)
        {
            active = _candidate.Active;
            authorized = _candidate.Authorized;
            generation = _candidate.Generation;
            if (active)
                _candidate.ObserveDecision(in decision, strongNearEnd);
        }
    }

    public bool CanOpenSpeakerCandidate(in BargeInDecision decision, long frameEndSampleExclusive)
    {
        lock (_lock)
            return TryGetSpeakerCandidateAnchorLocked(in decision, frameEndSampleExclusive, out _, out _);
    }

    public bool TryBeginSpeakerCandidate(
        in BargeInDecision decision,
        in DuplexAudioFrame frame,
        SpeakerCandidateId candidateId,
        long ownerTurnId,
        bool strongNearEnd,
        out bool created,
        out long generation,
        out long mainStartSample,
        out bool strongUpstreamEvidence,
        out string trigger)
    {
        created = false;
        generation = 0;
        mainStartSample = -1;
        strongUpstreamEvidence = false;
        trigger = string.Empty;
        lock (_lock)
        {
            if (_candidate.Active)
            {
                generation = _candidate.Generation;
                return true;
            }

            if (!TryGetSpeakerCandidateAnchorLocked(in decision, frame.EndSampleExclusive, out long anchorSample, out trigger))
                return false;

            _candidate.BeginSpeaker(
                in decision,
                candidateId,
                ownerTurnId,
                anchorSample,
                frame.EndSampleExclusive,
                NearEndCaptureStateMachine.SaturatingAdd(anchorSample, _options.MaxCandidateSamples),
                strongNearEnd);
            _lastCandidateOutcome = "awaiting-speaker";
            generation = _candidate.Generation;
            mainStartSample = _candidate.MainStartSample;
            strongUpstreamEvidence = _candidate.StrongUpstreamEvidence;
            created = true;
            return true;
        }
    }

    public void ExtendSpeakerCandidateFrame(long generation, in DuplexAudioFrame frame, out bool isCurrent, out bool invalidFrame)
    {
        lock (_lock)
        {
            if (!_candidate.IsCurrent(generation))
            {
                isCurrent = false;
                invalidFrame = false;
                return;
            }

            isCurrent = true;
            invalidFrame = frame.HasDiscontinuity || _candidate.StreamEpoch != frame.StreamEpoch;
            if (!invalidFrame && !_candidate.EndpointObserved)
                _candidate.ExtendEndSample(frame.EndSampleExclusive);
        }
    }

    public bool TryReadSpeakerQueryOrFinal(long generation, out SpeakerEvidenceQuery query, out SpeakerVerificationResult cachedFinal, out bool hasCachedFinal)
    {
        query = default;
        cachedFinal = default;
        hasCachedFinal = false;
        lock (_lock)
        {
            if (!_candidate.TryBuildSpeakerQuery(generation, out query))
                return false;
            if (_candidate.SpeakerResult.IsFinal)
            {
                cachedFinal = _candidate.SpeakerResult;
                hasCachedFinal = true;
            }

            return true;
        }
    }

    public bool TryRecordSpeakerEvaluation(
        long generation,
        ref SpeakerVerificationResult result,
        TimeSpan budget,
        long nowTimestamp,
        TimeProvider timeProvider,
        out TimeSpan remaining)
    {
        remaining = Timeout.InfiniteTimeSpan;
        lock (_lock)
        {
            if (!_candidate.IsCurrent(generation) || _candidate.Authorized)
                return false;

            _candidate.ObserveInferenceWait(in result, nowTimestamp);
            if (_candidate.InferenceReadyTimestamp >= 0)
            {
                remaining = budget - timeProvider.GetElapsedTime(_candidate.InferenceReadyTimestamp, nowTimestamp);
                if (remaining <= TimeSpan.Zero)
                    result = result.WithInferenceTimeout();
            }

            _candidate.SetSpeakerResult(in result);
            return true;
        }
    }

    public bool TryAuthorizeSpeakerCandidate(long generation, out BargeInDecision decision, out long ownerTurnId, out long streamEpoch)
    {
        decision = default;
        ownerTurnId = 0;
        streamEpoch = 0;
        lock (_lock)
        {
            if (!_candidate.IsCurrent(generation) || _candidate.Authorized)
                return false;

            _candidate.Authorize();
            _lastCandidateOutcome = "command-authorized";
            decision = _candidate.AuthorizedDecision;
            ownerTurnId = _candidate.OwnerTurnId;
            streamEpoch = _candidate.StreamEpoch;
            return true;
        }
    }

    public bool TryDenySpeakerCandidate(
        long generation,
        in SpeakerVerificationResult verdict,
        string outcome,
        out long ownerTurnId,
        out long candidateId,
        out BargeInDecision decision,
        out NearEndCleanupIntents cleanup)
    {
        ownerTurnId = 0;
        candidateId = 0;
        decision = default;
        cleanup = NearEndCleanupIntents.None;
        lock (_lock)
        {
            if (!_candidate.IsCurrent(generation) || _candidate.Authorized)
                return false;

            _lastCandidateOutcome = outcome;
            ownerTurnId = _candidate.OwnerTurnId;
            candidateId = _candidate.CandidateId.Value;
            decision = _candidate.Decision;
            _candidate.RecordDeniedAnchor(in decision, in verdict);
            ClearCandidatePreservingAnchorLocked(out SpeakerCandidateId cancelled, out CancellationTokenSource? waitToCancel);
            cleanup = new NearEndCleanupIntents(cancelled, waitToCancel, PendingTimerToDispose: null, PlaybackRestore: default);
            return true;
        }
    }

    public bool TryArmSpeakerWait(long generation, out long ownerTurnId, out CancellationTokenSource created, out CancellationTokenSource? staleToCancel)
    {
        ownerTurnId = 0;
        created = null!;
        staleToCancel = null;
        lock (_lock)
        {
            if (_speakerWait is null || !_candidate.IsCurrent(generation) || _candidate.Authorized)
                return false;
            if (!_speakerWait.TryArm(generation, out created, out staleToCancel))
                return false;

            ownerTurnId = _candidate.OwnerTurnId;
            return true;
        }
    }

    public void ReleaseSpeakerWait(CancellationTokenSource cancellation)
    {
        lock (_lock)
            _speakerWait?.Release(cancellation);
    }

    // ---------------------------------------------------------------------------------------
    // Private lock-held helpers
    // ---------------------------------------------------------------------------------------

    private bool TryPrepareConfirmationLocked(
        bool identityRequired,
        long generation,
        SpeakerCandidateId candidateId,
        long ownerTurnId,
        long candidateStreamEpoch,
        long candidateMainStartSample,
        in BargeInDecision decision,
        SpeakerVerificationResult speakerResult,
        out PreparedConfirmation prepared,
        out bool logCannotStart,
        out string cannotStartOutcome,
        out NearEndCleanupIntents cleanup)
    {
        prepared = default;
        logCannotStart = false;
        cannotStartOutcome = string.Empty;
        cleanup = NearEndCleanupIntents.None;
        if (_capture.ActiveTurnId != 0 || _capture.HasPendingCapture)
        {
            _lastCandidateOutcome = "skipped:candidate-state-mismatch";
            return false;
        }

        if (_journal.HasQueued)
            return false;

        if (!NearEndCapturePlanner.TryBuildPlan(
            in decision,
            _endpoint,
            candidateStreamEpoch,
            candidateMainStartSample,
            _options,
            _audioFormat,
            out NearEndCapturePlan plan))
        {
            cannotStartOutcome = "failed:missing-decision-timeline:terminal";
            logCannotStart = !string.Equals(_lastCandidateOutcome, cannotStartOutcome, StringComparison.Ordinal);
            _lastCandidateOutcome = cannotStartOutcome;
            ClearCandidatePreservingAnchorLocked(out SpeakerCandidateId cancelled, out CancellationTokenSource? waitToCancel);
            cleanup = new NearEndCleanupIntents(cancelled, waitToCancel, PendingTimerToDispose: null, RestoreDuckingLocked());
            return false;
        }

        NearEndCaptureStart captureStart = !plan.PreferEndpointVadStart &&
            _capture.DirectFeedsInFlight == 0 &&
            NearEndCapturePlanner.TrySnapshotPlan(
                in plan,
                in decision,
                _timeline,
                _options.TimelineAlignedAudioLimitSamples,
                out ActiveNearEndPreRollSelection selection,
                out IReadOnlyList<float[]> audio)
                ? NearEndCaptureStart.Ready(plan, selection, audio)
                : NearEndCaptureStart.Pending(plan, NearEndTimelineMath.CreatePendingSelection(in plan, in decision));

        prepared = new PreparedConfirmation(identityRequired, generation, candidateId, ownerTurnId, decision, speakerResult, captureStart);
        return true;
    }

    private bool TryGetSpeakerCandidateAnchorLocked(in BargeInDecision decision, long frameEndSampleExclusive, out long anchorSample, out string trigger)
    {
        bool hasDeniedFloor = _candidate.TryGetDeniedAnchorFloor(decision.StreamEpoch, out long deniedFloor);
        bool dtdEvidence = NearEndDecisionRules.HasNearEndSpeechEvidence(in decision);
        bool vadEvidence = !_endpoint.UnownedObserved &&
            _endpoint.TryGetCandidateStart(in decision, ComputeMaxCandidateAgeSamples(), out _, out _, out _) &&
            _endpoint.CandidateEndSample > decision.StartSample &&
            _endpoint.CandidateStartSample < decision.EndSampleExclusive &&
            (!hasDeniedFloor || _endpoint.CandidateEndSample > deniedFloor);
        trigger = dtdEvidence ? "dtd" : "endpoint-vad";
        if (!dtdEvidence && !vadEvidence)
        {
            anchorSample = 0;
            return false;
        }

        // The already-located utterance start can precede the DTD window. Keep it for speaker
        // windows too, so the evidence budget does not restart at a late DTD onset.
        // After a denial on this utterance, advance the speaker anchor past the denied windows
        // while leaving _endpoint.CandidateStartSample intact for ASR pre-roll if a later window matches.
        anchorSample = vadEvidence
            ? _endpoint.CandidateStartSample
            : decision.FirstAcceptedStartSample >= decision.StartSample && decision.FirstAcceptedStartSample < decision.EndSampleExclusive
                ? decision.FirstAcceptedStartSample
                : decision.StartSample;
        if (hasDeniedFloor && anchorSample < deniedFloor)
            anchorSample = deniedFloor;

        return anchorSample < frameEndSampleExclusive;
    }

    private void ClearCandidatePreservingAnchorLocked(out SpeakerCandidateId cancelled, out CancellationTokenSource? waitToCancel)
    {
        cancelled = _candidate.CandidateId;
        _candidate.Clear();
        waitToCancel = _speakerWait?.TakeForCancel();
    }

    private void ClearCandidateAndAnchorLocked(out SpeakerCandidateId cancelled, out CancellationTokenSource? waitToCancel)
    {
        ClearCandidatePreservingAnchorLocked(out cancelled, out waitToCancel);
        _candidate.ClearDeniedAnchor();
    }

    private PlaybackDuckingPolicy.Command RestoreDuckingLocked() => _ducking?.Restore() ?? PlaybackDuckingPolicy.Command.None;

    private long ComputeMaxCandidateAgeSamples()
        => AssistantAudioFormat.SamplesFromMilliseconds(_options.PlaybackMaxCandidateMs, _audioFormat.AudioSampleRate, _audioFormat.AudioChannels);
}
