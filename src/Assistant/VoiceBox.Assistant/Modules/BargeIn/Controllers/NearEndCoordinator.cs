using Microsoft.Extensions.Logging;
using System.Diagnostics;
using System.Runtime.ExceptionServices;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Kernel.Signals;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.BargeIn.Contracts;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.BargeIn.Policies;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Contracts;
using VoiceBox.Assistant.Modules.BargeIn.State;
using VoiceBox.Assistant.Modules.Playback.Controllers;
using VoiceBox.Assistant.Modules.Recognition.Controllers;
using VoiceBox.Assistant.Modules.Speaker.Contracts;
using VoiceBox.Assistant.Modules.Speaker.Controllers;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Runtime.Contracts;
using VoiceBox.Assistant.Runtime.Control;
using VoiceBox.Assistant.Runtime.Control.Models;
using VoiceBox.Assistant.Runtime.Control.State;
using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Modules.BargeIn.Controllers;

/// <summary>
/// Single-owner real-time near-end coordinator (5 lock-free internal collaborators + 1 coordinator).
/// Owns Level-2 <see cref="_feedGate"/> and Level-3 <see cref="_stateLock"/> (<see cref="_feedGate"/>
/// is strictly outer to <see cref="_stateLock"/>). All external side effects (playback ducking, mailbox ingress,
/// ASR direct feeding, speaker cancel, timer disposal, CTS cancellation) run strictly outside
/// <see cref="_stateLock"/> via stack-allocated intents with zero heap <c>NearEndEffect</c> wrappers.
/// </summary>
internal sealed class NearEndCoordinator
{
    private readonly object _stateLock = new();
    private readonly object _feedGate = new();

    private readonly BargeInRuntimeOptions _options;
    private readonly AudioTrack _processedTrack;
    private readonly AssistantAudioFormat _audioFormat;
    private readonly ActiveNearEndConversationView _conversation;
    private readonly IPlaybackBargeInDetector _decisions;
    private readonly ControlMailbox _mailbox;
    private readonly RecognitionPipeline _recognition;
    private readonly PlaybackDuckingExecutor _duckingExecutor;
    private readonly ISpeakerVerifier? _speaker;
    private readonly IRuntimeLivenessView _runtime;
    private readonly TimeProvider _timeProvider;
    private readonly ILogger _logger;
    private readonly TimeSpan _cooldownDuration;
    private readonly TimeSpan _activeNearEndWindow;

    // 5 lock-free internal collaborators guarded solely by _stateLock.
    private readonly NearEndTimeline _timeline;
    private readonly NearEndCaptureState _capture;
    private readonly NearEndConfirmationJournal _journal;
    private readonly PlaybackDuckingPolicy? _duckingPolicy;
    private readonly SpeakerCandidateSession? _speakerSession;
    private readonly NearEndSpeakerCandidate? _speakerCandidate;
    private readonly INearEndTriggerStrategy _trigger;

    private long _cooldownStartTimestamp;
    private int _cooldownArmed;
    private int _dataPlaneFaultReported;

    private NearEndCoordinator(
        BargeInRuntimeOptions options,
        AudioTrack processedTrack,
        AssistantAudioFormat audioFormat,
        ActiveNearEndConversationView conversation,
        IPlaybackBargeInDetector decisions,
        ControlMailbox mailbox,
        RecognitionPipeline recognition,
        SpeechPlaybackCoordinator playback,
        ISpeakerVerifier? speaker,
        IRuntimeLivenessView runtime,
        TimeProvider timeProvider,
        IRuntimeTaskTracker? taskTracker,
        ILogger logger,
        Action<SpeakerVerificationResult>? onSpeakerRejected = null)
    {
        _options = options;
        _processedTrack = processedTrack;
        _audioFormat = audioFormat;
        _conversation = conversation;
        _decisions = decisions;
        _mailbox = mailbox;
        _recognition = recognition;
        _duckingExecutor = new PlaybackDuckingExecutor(playback);
        _speaker = speaker;
        _runtime = runtime;
        _timeProvider = timeProvider;
        _logger = logger;
        _cooldownDuration = TimeSpan.FromMilliseconds(Math.Max(0, options.ActiveNearEndCooldownMs));
        _activeNearEndWindow = TimeSpan.FromMilliseconds(options.ActiveNearEndWindowMs);

        bool identityRequired = speaker is not null;
        _timeline = new NearEndTimeline(processedTrack);
        _capture = new NearEndCaptureState();
        _journal = new NearEndConfirmationJournal();
        _duckingPolicy = !identityRequired || options.EnableSpeakerSpeculativeDucking ? new PlaybackDuckingPolicy() : null;
        _speakerSession = identityRequired ? new SpeakerCandidateSession(speaker!, timeProvider) : null;
        _speakerCandidate = identityRequired ? new NearEndSpeakerCandidate() : null;
        _trigger = identityRequired
            ? new SpeakerNearEndTrigger(this, _speakerSession!, _duckingExecutor, logger, taskTracker, onSpeakerRejected)
            : new AcousticNearEndTrigger(this, _duckingExecutor);
    }

    public static NearEndCoordinator Create(
        VoiceAssistantBargeInOptions options,
        AudioTrack processedTrack,
        ActiveNearEndConversationView conversation,
        IPlaybackBargeInDetector decisions,
        AssistantAudioFormat audioFormat,
        ControlMailbox mailbox,
        RecognitionPipeline recognition,
        SpeechPlaybackCoordinator playback,
        IRuntimeLivenessView runtime,
        ILogger logger,
        ISpeakerVerifier? speaker = null,
        TimeProvider? timeProvider = null,
        IRuntimeTaskTracker? taskTracker = null,
        int minIdentityCandidateMs = 0,
        BargeInTuning? tuning = null,
        BargeInRuntimeOptions? runtimeOptions = null,
        Action<SpeakerVerificationResult>? onSpeakerRejected = null)
    {
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(processedTrack);
        ArgumentNullException.ThrowIfNull(conversation);
        ArgumentNullException.ThrowIfNull(decisions);
        ArgumentNullException.ThrowIfNull(audioFormat);
        ArgumentNullException.ThrowIfNull(mailbox);
        ArgumentNullException.ThrowIfNull(recognition);
        ArgumentNullException.ThrowIfNull(playback);
        ArgumentNullException.ThrowIfNull(runtime);
        ArgumentNullException.ThrowIfNull(logger);

        BargeInRuntimeOptions effectiveRuntimeOptions = runtimeOptions ?? BargeInRuntimeOptions.From(
            options,
            audioFormat,
            identityRequired: speaker is not null,
            minIdentityCandidateMs,
            tuning);
        return new NearEndCoordinator(
            effectiveRuntimeOptions,
            processedTrack,
            audioFormat,
            conversation,
            decisions,
            mailbox,
            recognition,
            playback,
            speaker,
            runtime,
            timeProvider ?? TimeProvider.System,
            taskTracker,
            logger,
            onSpeakerRejected);
    }

    internal BargeInRuntimeOptions RuntimeOptions => _options;

    internal bool IsStateLockHeld => Monitor.IsEntered(_stateLock);

    internal bool IsStopping => _runtime.IsStopping;

    internal CancellationToken StoppingToken => _runtime.Token;

    internal long CurrentConversationTurnId => _conversation.CurrentTurnId;

    public bool IsInCooldown()
    {
        if (Volatile.Read(ref _cooldownArmed) == 0 || _cooldownDuration <= TimeSpan.Zero)
            return false;
        long start = Volatile.Read(ref _cooldownStartTimestamp);
        return _timeProvider.GetElapsedTime(start, _timeProvider.GetTimestamp()) < _cooldownDuration;
    }

    internal void StartCooldown()
    {
        if (_cooldownDuration > TimeSpan.Zero)
        {
            Volatile.Write(ref _cooldownStartTimestamp, _timeProvider.GetTimestamp());
            Volatile.Write(ref _cooldownArmed, 1);
        }
    }

    public ActiveNearEndDiagnosticSnapshot GetDiagnosticSnapshot()
    {
        lock (_stateLock)
        {
            return new ActiveNearEndDiagnosticSnapshot(
                _speakerCandidate?.Active ?? false,
                _speakerCandidate?.Authorized ?? false,
                _speakerCandidate?.Decision.EndSampleExclusive ?? 0,
                _timeline.EndSample,
                _capture.ActiveTurnId,
                _journal.LastCandidateOutcome,
                _journal.HasQueued,
                _speakerCandidate?.CandidateId ?? 0,
                _speakerCandidate?.DtdInterruptObserved ?? false);
        }
    }

    public bool HasActiveCapture => _capture.ReadActiveTurnIdVolatile() != 0;

    public ActiveNearEndProcessingState GetProcessingState()
    {
        lock (_stateLock)
            return new ActiveNearEndProcessingState(_capture.ActiveTurnId != 0, (_speakerCandidate?.Active ?? false) || _timeline.CandidateActive);
    }

    // ---------------------------------------------------------------------------------------
    // Audio callback ingress (duplex & processed capture & endpoint VAD)
    // ---------------------------------------------------------------------------------------

    public void ObserveDuplexAudio(
        in DuplexAudioFrame frame,
        bool playbackStartupGuardActive,
        bool latestNearEndSpeech,
        bool acousticPathChangeGuardActive,
        out bool decisionEvaluated,
        out BargeInDecision decision,
        bool playbackTransportActive = true)
    {
        decisionEvaluated = false;
        decision = default;
        if (playbackStartupGuardActive || _runtime.IsStopping)
        {
            _trigger.OnTriggerSuspended();
            return;
        }

        long activeTurnId = _capture.ReadActiveTurnIdVolatile();
        if (activeTurnId != 0)
        {
            bool directFeed;
            lock (_stateLock)
                directFeed = _capture.IsActive(activeTurnId) && _capture.DirectFeed;
            if (!directFeed)
            {
                _trigger.OnTriggerSuspended();
                return;
            }

            bool fallbackSpeechActive;
            if (playbackTransportActive)
            {
                decision = GetRecentDecision();
                decisionEvaluated = true;
                fallbackSpeechActive = decision.LatestFrameAccepted;
            }
            else
            {
                fallbackSpeechActive = ComputePostStopSpeechActive(in frame, _options.MinRms);
            }

            double frameMs = NearEndCaptureState.ComputeFrameDurationMs(in frame);
            NearEndCaptureState.Finalization finalization;
            lock (_stateLock)
            {
                bool latestSpeechActive = _timeline.IsLatestSpeechActive(fallbackSpeechActive);
                finalization = _capture.ObserveAudioFrame(activeTurnId, frame.StreamEpoch, frame.EndSampleExclusive, frame.HasDiscontinuity, frameMs, latestSpeechActive, _options.ActiveNearEndEndSilenceMs, _options.DrainTimeoutSamples);
            }
            CompleteFinalization(in finalization);
            return;
        }

        if (IsInCooldown())
            return;
        if (!_conversation.IsSpeakingWithoutPendingCandidate)
        {
            _trigger.OnConversationLeftSpeaking();
            return;
        }
        if (!_duckingExecutor.IsPlaybackActive)
        {
            _trigger.OnPlaybackInactive();
            return;
        }

        if (ObserveQueuedDuplexFrame(in frame, latestNearEndSpeech && !acousticPathChangeGuardActive))
            return;

        if (acousticPathChangeGuardActive)
        {
            _trigger.OnAcousticPathChangeGuard();
            return;
        }

        decision = GetRecentDecision();
        decisionEvaluated = true;
        _trigger.ProcessDuplexFrame(in frame, decision);
    }

    public MainAudioObservation ObserveRecognitionAudio(in AudioSegment segment, long trackGeneration, bool hasDiscontinuity)
    {
        if (!segment.IsNonEmpty)
            return default;

        NearEndCleanupIntents cleanup = NearEndCleanupIntents.None;
        MainAudioObservation observation;
        bool hasPendingCapture;
        lock (_stateLock)
        {
            bool discontinuity = _timeline.Observe(in segment, trackGeneration, hasDiscontinuity);
            if (discontinuity)
            {
                PlaybackDuckingPolicy.Command restore = RestoreDuckingLocked();
                _capture.ClearSpeechOrigin();
                _journal.ClearResumedSpeech();
                _journal.InvalidateEndpointVad();
                ClearCandidateAndAnchorLocked(out SpeakerCandidateSession.Retirement retirement);
                _timeline.ClearCandidate();
                _timeline.ClearUnowned();
                _timeline.ClearCaptureObservation();
                _capture.ForceEndDrain("capture-discontinuity");
                if (_capture.ActiveTurnId == 0)
                    _capture.SetFeedWatermark(segment.StreamEpoch, segment.EndSampleExclusive);
                else
                    _capture.RebaseDirectFeedOnDiscontinuity(_timeline.StreamEpoch, _timeline.EndSample);
                _capture.ClearPendingEndpointVad();
                _ = _capture.RebasePending(_timeline.StreamEpoch, _timeline.EndSample);

                cleanup = new NearEndCleanupIntents(retirement, PendingTimerToDispose: null, restore);
            }

            observation = new MainAudioObservation(
                _timeline.Generation,
                _timeline.TrackGeneration,
                segment.StreamEpoch,
                segment.StartSample,
                segment.EndSampleExclusive,
                discontinuity);
            hasPendingCapture = _capture.HasPendingCapture;
        }

        ExecuteCleanup(in cleanup);
        if (hasPendingCapture)
            TryActivatePendingCapture();
        return observation;
    }

    public void AdvanceFromRecognitionAudio(MainAudioObservation observation)
    {
        if (observation.EndSample <= observation.StartSample || _capture.ReadActiveTurnIdVolatile() == 0)
            return;

        NearEndCaptureState.Finalization pendingEnd = default;
        try
        {
            lock (_feedGate)
            {
                bool needsBacklog = false;
                NearEndCaptureState.FeedDecision reserved = default;
                lock (_stateLock)
                {
                    if (_capture.ActiveTurnId == 0 || !_capture.DirectFeed)
                        return;

                    needsBacklog = observation.StartSample != _capture.DirectFeedNextSample || observation.EndSample != _timeline.EndSample;
                    if (!needsBacklog)
                        reserved = _capture.ReserveFeed(in observation, _timeline.Generation, _timeline.StreamEpoch);
                }

                if (needsBacklog)
                {
                    DrainUnfedMainAudioBeforeFeed(ref pendingEnd);
                    if (!pendingEnd.Claimed)
                        AdvanceFromRecognitionAudioCore(observation, ref pendingEnd);
                }
                else
                {
                    ExecuteReservedFeed(in reserved, observation.TrackGeneration, ref pendingEnd);
                }
            }
        }
        finally
        {
            CompleteFinalization(in pendingEnd);
        }
    }

    public void BeginEndpointObservation()
    {
        lock (_stateLock)
            _capture.BeginEndpointObservation();
    }

    public void CompleteEndpointObservation()
    {
        NearEndCaptureState.Finalization finalization;
        lock (_stateLock)
            finalization = _capture.CompleteEndpointObservation();
        CompleteFinalization(in finalization);
    }

    /// <summary>
    /// Clears mirrored endpoint-VAD state after the VAD service is reset (which drops any active
    /// speech segment without emitting <c>OnSpeechEnded</c>), so active capture falls back to DTD
    /// silence detection rather than waiting forever for an endpoint that will never arrive.
    /// </summary>
    public void ObserveEndpointVadReset()
    {
        lock (_stateLock)
        {
            _timeline.ClearCaptureObservation();
            _timeline.ClearCandidate();
            _timeline.ClearUnowned();
            _journal.InvalidateEndpointVad();
            _capture.ClearPendingEndpointVad();
        }
    }

    public void ObserveEndpointSpeechStarted(AudioSegment speechSegment = default)
    {
        bool hasPending = false;
        lock (_stateLock)
        {
            _timeline.ClearUnowned();
            _speakerCandidate?.ClearDeniedAnchor();
            if (_capture.DirectFeed)
            {
                _timeline.MarkCaptureSpeechActive();
                _capture.TryResumeFromDrain(_timeline.StreamEpoch);
                return;
            }

            _timeline.RestartCandidate();
            if (speechSegment.IsNonEmpty)
                TryExtendEndpointCandidateLocked(in speechSegment);
            hasPending = _capture.HasPendingCapture;
        }

        if (hasPending)
            TryActivatePendingCapture();
    }

    public void ObserveEndpointSpeechSegment(in AudioSegment segment)
    {
        if (!segment.IsNonEmpty)
            return;

        bool hasPending;
        lock (_stateLock)
        {
            if (_capture.DirectFeed)
            {
                _timeline.MarkCaptureSpeechActive();
                _capture.TryResumeFromDrain(_timeline.StreamEpoch);
                return;
            }

            if (!_timeline.CandidateActive)
                _timeline.BeginCandidate();

            TryExtendEndpointCandidateLocked(in segment);
            hasPending = _capture.HasPendingCapture;
        }

        if (hasPending)
            TryActivatePendingCapture();
    }

    public void ObserveUnownedEndpointSpeechEnded()
    {
        bool markInputComplete = false;
        long streamEpoch = 0;
        long endSample = 0;
        lock (_stateLock)
        {
            _timeline.RecordUnowned(_timeline.Generation, _timeline.StreamEpoch, _timeline.EndSample);
            if (_speakerCandidate is { Active: true, Authorized: false })
            {
                markInputComplete = true;
                streamEpoch = _timeline.StreamEpoch;
                endSample = _timeline.EndSample;
            }
        }

        if (markInputComplete)
            _speakerSession?.TryMarkInputComplete(streamEpoch, endSample);
    }

    public void ObserveEndpointSpeechEnded(bool captureCommittedAfterEndpoint = false)
    {
        NearEndCaptureState.Finalization finalization = NearEndCaptureState.Finalization.None;
        lock (_stateLock)
        {
            if (_capture.DirectFeed && captureCommittedAfterEndpoint &&
                (!_timeline.UnownedObserved || _timeline.UnownedProcessed ||
                 _timeline.UnownedGeneration != _timeline.Generation ||
                 _timeline.UnownedStreamEpoch != _timeline.StreamEpoch))
            {
                return;
            }

            long endpointSample = captureCommittedAfterEndpoint ? _timeline.UnownedEndSample : _timeline.EndSample;
            if (_capture.ActiveTurnId != 0 && _capture.EndpointPredatesSpeech(_timeline.StreamEpoch, endpointSample))
            {
                _timeline.ClearUnowned();
                _timeline.ClearCandidate();
                _timeline.ClearCaptureObservation();
                return;
            }

            _timeline.ClearCandidate();
            if (_capture.DirectFeed)
            {
                _timeline.MarkCaptureSpeechEnded();
                long activeTurnId = _capture.ActiveTurnId;
                _capture.BeginDrain(_timeline.StreamEpoch, _timeline.EndSample, hasDiscontinuity: false, _options.DrainTimeoutSamples);
                if (_capture.TryClaimEndFinalization(out TimeSpan speechDuration, out NearEndCaptureState.DrainOutcome drainOutcome))
                    finalization = new NearEndCaptureState.Finalization(true, activeTurnId, speechDuration, drainOutcome);
                _timeline.ClearUnowned();
            }
            else if (_capture.Pending)
            {
                if (!_timeline.IsCurrentUnowned)
                    _timeline.RecordUnowned(_timeline.Generation, _timeline.StreamEpoch, _timeline.EndSample);
                _timeline.MarkUnownedProcessed();
            }
            else if (_timeline.IsCurrentUnowned)
            {
                _timeline.MarkUnownedProcessed();
            }
        }

        CompleteFinalization(in finalization);
    }

    // ---------------------------------------------------------------------------------------
    // Confirmation lease lifecycle (control plane two-phase handoff)
    // ---------------------------------------------------------------------------------------

    public bool TryAcquire(long operationId, out NearEndConfirmationLease lease)
    {
        lock (_stateLock)
            return _journal.TryAcquire(operationId, out lease);
    }

    public bool TryCommit(
        in NearEndConfirmationLease lease,
        long newTurnId,
        long expectedInterruptedTurnId,
        bool initialSegmentDowngraded = false,
        int committedPreRollSamples = -1)
    {
        // P0-5 post-commit order: TurnStateStore already reflects Listening(newTurnId) before commit runs.
        if (lease.OwnerTurnId <= 0 || newTurnId <= 0 || _conversation.CurrentTurnId != newTurnId || lease.OwnerTurnId != expectedInterruptedTurnId)
            return false;

        NearEndCleanupIntents commitCleanup = NearEndCleanupIntents.None;
        NearEndCleanupIntents activationCleanup = NearEndCleanupIntents.None;
        ITimer? supersededTimer = null;
        NearEndCaptureState.Finalization pendingEnd = default;
        bool committed = false;
        try
        {
            lock (_feedGate)
            {
                NearEndCaptureState.CommitIntent intent;
                NearEndConfirmationLease committedLease;
                long committedStreamEpoch;
                long mainEndSample;
                int feedsInFlight;
                lock (_stateLock)
                {
                    if (_capture.ActiveTurnId != 0 || _capture.HasPendingCapture)
                        return false;
                    if (!_journal.TryCommit(
                        in lease,
                        out committedLease,
                        out (long Generation, long StartSample)? locatedVadStart,
                        out long resumedSpeechEndSample))
                    {
                        return false;
                    }

                    _capture.ClearEndDrain();
                    committedStreamEpoch = _timeline.StreamEpoch;
                    mainEndSample = _timeline.EndSample;
                    feedsInFlight = _capture.DirectFeedsInFlight;
                    intent = NearEndCaptureState.PlanCommit(
                        in committedLease,
                        committedStreamEpoch,
                        _timeline.TrackGeneration,
                        _timeline.Generation,
                        mainEndSample,
                        locatedVadStart,
                        resumedSpeechEndSample,
                        _timeline.IsCurrentUnowned,
                        _options.PreRollSamples,
                        _options.RecognitionAudioLimitSamples,
                        initialSegmentDowngraded);

                    NearEndCaptureState.SpeechOrigin speechOrigin = intent.SpeechOrigin;
                    if (intent.IsPending)
                    {
                        NearEndCapturePlan pendingPlan = intent.PendingPlan;
                        _capture.BeginPending(newTurnId, in pendingPlan, in committedLease, intent.SpeechDurationMs, in speechOrigin);
                        commitCleanup = new NearEndCleanupIntents(SpeakerCandidateSession.Retirement.None, _capture.TakePendingTimerForDispose(), RestoreDuckingLocked());
                    }
                    else
                    {
                        int preRollSamples = committedPreRollSamples >= 0 ? committedPreRollSamples : committedLease.Selection.Samples;
                        _capture.Start(
                            newTurnId,
                            committedStreamEpoch,
                            intent.FirstFeedSample,
                            intent.SpeechDurationMs,
                            committedLease.Selection.Source,
                            preRollSamples,
                            in speechOrigin);
                        commitCleanup = new NearEndCleanupIntents(SpeakerCandidateSession.Retirement.None, PendingTimerToDispose: null, RestoreDuckingLocked());
                        if (_timeline.ReconcileOnCaptureActive(
                            committedStreamEpoch,
                            intent.FirstFeedSample,
                            mainEndSample,
                            committedLease.EndpointVadCandidate,
                            intent.RebasedAfterStreamEpochChange,
                            requireAcknowledgedEndpoint: true,
                            in speechOrigin,
                            out long drainTargetSample))
                        {
                            _capture.BeginDrain(committedStreamEpoch, drainTargetSample, hasDiscontinuity: false, _options.DrainTimeoutSamples);
                        }
                    }
                }

                committed = true;
                Volatile.Write(ref _dataPlaneFaultReported, 0);
                if (intent.IsPending)
                {
                    long operationId = committedLease.OperationId;
                    TimeSpan budget = TimeSpan.FromMilliseconds(_audioFormat.SamplesToMilliseconds(_options.DrainTimeoutSamples));
                    ITimer timer = _timeProvider.CreateTimer(_ => ExpirePendingCapture(operationId), null, budget, Timeout.InfiniteTimeSpan);
                    lock (_stateLock)
                    {
                        supersededTimer = _capture.TryGetPending(out NearEndCaptureState.PendingCapture currentPending) &&
                                          currentPending.TurnId == newTurnId &&
                                          currentPending.Lease.OperationId == operationId
                            ? _capture.ReplacePendingTimer(timer)
                            : timer;
                    }

                    NearEndDiagnosticsLog.LogPendingCaptureRegistered(
                        _logger,
                        newTurnId,
                        intent.PendingPlan.Source,
                        intent.PendingPlan.StartSample,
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
                            newTurnId,
                            committedLease.Selection.SelectedEndSample,
                            intent.FirstFeedSample,
                            committedStreamEpoch);
                    }

                    ActiveNearEndPreRollSelection selection = committedLease.Selection;
                    NearEndDiagnosticsLog.LogCaptureStarted(_logger, _audioFormat, newTurnId, in selection);
                    DrainUnfedMainAudioBeforeFeed(ref pendingEnd);
                    if (!pendingEnd.Claimed)
                    {
                        lock (_stateLock)
                        {
                            if (_capture.TryClaimEndFinalization(out TimeSpan speechDuration, out NearEndCaptureState.DrainOutcome outcome))
                                pendingEnd = new NearEndCaptureState.Finalization(true, newTurnId, speechDuration, outcome);
                        }
                    }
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

    public void Abort(in NearEndConfirmationLease lease)
    {
        NearEndCleanupIntents cleanup = NearEndCleanupIntents.None;
        lock (_stateLock)
        {
            if (_journal.TryAbort(in lease))
                cleanup = new NearEndCleanupIntents(SpeakerCandidateSession.Retirement.None, PendingTimerToDispose: null, RestoreDuckingLocked());
        }

        ExecuteCleanup(in cleanup);
    }

    public bool StopCapture(long turnId, bool startCooldown)
    {
        if (!TryStopCaptureCore(turnId, startCooldown, out _, out NearEndCleanupIntents cleanup))
            return false;

        ExecuteCleanup(in cleanup);
        return true;
    }

    public void AbortCapture(long turnId)
    {
        if (!StopCapture(turnId, startCooldown: true))
            return;

        PlaybackDuckingPolicy.Command restore = RestoreDucking();
        Debug.Assert(!IsStateLockHeld && !Monitor.IsEntered(_feedGate));
        _duckingExecutor.ExecuteRestore(in restore);
        _recognition.ResetAudio(turnId);
    }

    public void Reset()
    {
        Volatile.Write(ref _dataPlaneFaultReported, 0);
        long turnId;
        NearEndCleanupIntents cleanup;
        lock (_stateLock)
        {
            PlaybackDuckingPolicy.Command restore = RestoreDuckingLocked();
            turnId = _capture.ActiveTurnId;
            _capture.Stop();
            ITimer? timerToDispose = _capture.TakePendingTimerForDispose();
            _timeline.ClearCaptureObservation();
            _journal.Clear();
            _timeline.ClearCandidate();
            _timeline.ClearUnowned();
            Volatile.Write(ref _cooldownArmed, 0);
            Volatile.Write(ref _cooldownStartTimestamp, 0);
            ClearCandidateAndAnchorLocked(out SpeakerCandidateSession.Retirement retirement);
            cleanup = new NearEndCleanupIntents(retirement, timerToDispose, restore);
        }

        ExecuteCleanup(in cleanup);
        Debug.Assert(!IsStateLockHeld && !Monitor.IsEntered(_feedGate));
        if (turnId > 0)
            _recognition.ResetAudio(turnId);
        ClearAudioReservoirs();
    }

    public void ClearAudioReservoirs(long playbackTurnId = 0)
    {
        NearEndCleanupIntents cleanup;
        lock (_stateLock)
        {
            if (_capture.HasPendingCapture || _capture.ActiveTurnId != 0)
                return;

            if (playbackTurnId > 0)
            {
                bool sameOwner = (_speakerCandidate is { Active: true } sc && sc.OwnerTurnId == playbackTurnId) ||
                                 (_journal.TryPeekActive(out NearEndConfirmationLease queued) && queued.OwnerTurnId == playbackTurnId);
                if (sameOwner)
                    return;
            }

            ClearCandidateAndAnchorLocked(out SpeakerCandidateSession.Retirement retirement);
            PlaybackDuckingPolicy.Command restore = RestoreDuckingLocked();
            _timeline.Clear();
            _capture.ResetFeedWatermark();
            _journal.Clear();
            _timeline.ClearCandidate();
            _timeline.ClearUnowned();
            cleanup = new NearEndCleanupIntents(retirement, PendingTimerToDispose: null, restore);
        }

        ExecuteCleanup(in cleanup);
    }

    // ---------------------------------------------------------------------------------------
    // Internal coordinator operations used by AcousticNearEndTrigger & SpeakerNearEndTrigger
    // ---------------------------------------------------------------------------------------

    internal PlaybackDuckingPolicy.CommandBatch UpdateDucking(
        in DuplexAudioFrame frame,
        in BargeInDecision decision,
        long ownerTurnId,
        long speakerCandidateGeneration = 0)
    {
        lock (_stateLock)
        {
            if (_duckingPolicy is null)
                return default;
            if (_speaker is not null && (_speakerCandidate is not { Active: true, Authorized: false } sc || !sc.IsCurrent(speakerCandidateGeneration)))
                return default;
            float duckGain = _speaker is not null ? _options.SpeakerSpeculativeDuckGain : BargeInTuning.PlaybackDuckGain;
            bool allowDuckOnInterrupt = _speaker is not null;
            return _duckingPolicy.Update(
                in frame,
                in decision,
                _journal.HasPending,
                ownerTurnId,
                duckGain,
                BargeInTuning.PlaybackDuckReleaseMs,
                allowDuckOnInterrupt);
        }
    }

    internal PlaybackDuckingPolicy.Command RestoreDucking()
    {
        if (_duckingPolicy is null || !_duckingPolicy.IsDuckedVolatile)
            return PlaybackDuckingPolicy.Command.None;

        lock (_stateLock)
            return RestoreDuckingLocked();
    }

    internal void RollbackDuck(long sequence)
    {
        lock (_stateLock)
            _duckingPolicy?.RollbackDuck(sequence);
    }

    internal void QueueAcousticConfirmation(long ownerTurnId, in BargeInDecision decision)
    {
        PreparedConfirmation prepared;
        bool logCannotStart;
        string cannotStartOutcome;
        NearEndCleanupIntents cleanup;
        bool preparedOk;
        lock (_stateLock)
        {
            preparedOk = TryPrepareConfirmationLocked(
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

        if (!preparedOk)
        {
            if (logCannotStart)
                NearEndDiagnosticsLog.LogCandidateCannotStart(_logger, cannotStartOutcome, in decision);
            ExecuteCleanup(in cleanup);
            return;
        }

        QueuePreparedConfirmation(in prepared);
    }

    internal void QueueSpeakerConfirmation(long generation)
    {
        PreparedConfirmation prepared;
        BargeInDecision failedDecision = default;
        bool logCannotStart = false;
        string cannotStartOutcome = string.Empty;
        NearEndCleanupIntents cleanup = NearEndCleanupIntents.None;
        bool preparedOk;
        lock (_stateLock)
        {
            if (_speakerCandidate is not { Active: true, Authorized: true } sc ||
                !sc.IsCurrent(generation) ||
                _speakerSession is not { } ss ||
                !ss.TryGetSnapshot(generation, out SpeakerCandidateSession.Snapshot snapshot) ||
                _capture.ActiveTurnId != 0)
            {
                _journal.LastCandidateOutcome = "skipped:candidate-state-mismatch";
                return;
            }

            BargeInDecision decision = sc.AuthorizedDecision;
            SpeakerVerificationResult speakerResult = sc.AuthorizedResult ?? snapshot.LastResult;
            failedDecision = decision;
            preparedOk = TryPrepareConfirmationLocked(
                identityRequired: true,
                generation,
                snapshot.CandidateId,
                snapshot.OwnerTurnId,
                snapshot.StreamEpoch,
                snapshot.StartSample,
                in decision,
                speakerResult,
                out prepared,
                out logCannotStart,
                out cannotStartOutcome,
                out cleanup);
        }

        if (!preparedOk)
        {
            if (logCannotStart)
                NearEndDiagnosticsLog.LogCandidateCannotStart(_logger, cannotStartOutcome, in failedDecision);
            ExecuteCleanup(in cleanup);
            return;
        }

        QueuePreparedConfirmation(in prepared);
    }

    internal void ObserveSpeakerCandidateDecision(in BargeInDecision decision, bool strongNearEnd, out bool active, out bool authorized, out long generation)
    {
        bool markStrong = false;
        lock (_stateLock)
        {
            if (_speakerCandidate is not { } sc || _speakerSession is null)
            {
                active = false;
                authorized = false;
                generation = 0;
                return;
            }

            active = sc.Active;
            authorized = sc.Authorized;
            generation = sc.BoundGeneration;
            if (active && sc.ObserveDecision(in decision, sc.StreamEpoch, strongNearEnd))
                markStrong = true;
        }

        if (markStrong)
            _speakerSession!.MarkStrongUpstreamEvidence(generation);
    }

    internal bool CanOpenSpeakerCandidate(in BargeInDecision decision, long frameEndSampleExclusive)
    {
        lock (_stateLock)
            return TryGetSpeakerCandidateAnchorLocked(in decision, frameEndSampleExclusive, out _, out _);
    }

    internal bool TryBeginSpeakerCandidate(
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
        SpeakerCandidateSession.Retirement retirement = SpeakerCandidateSession.Retirement.None;
        lock (_stateLock)
        {
            if (_runtime.IsStopping || _speakerCandidate is not { } sc || _speakerSession is not { } ss)
                return false;
            if (sc.Active)
            {
                generation = sc.BoundGeneration;
                return true;
            }

            if (!TryGetSpeakerCandidateAnchorLocked(in decision, frame.EndSampleExclusive, out long anchorSample, out trigger))
                return false;

            long maxEndSample = _options.PlaybackMaxCandidateMs > 0 ? NearEndCaptureState.SaturatingAdd(anchorSample, _options.MaxCandidateSamples) : 0;
            var anchor = new SpeakerCandidateSession.Anchor(
                SpeakerVerificationPurpose.BargeInCommand,
                decision.StreamEpoch,
                anchorSample,
                frame.EndSampleExclusive,
                MaxEndSampleExclusive: maxEndSample,
                StrongUpstreamEvidence: strongNearEnd,
                OwnerTurnId: ownerTurnId);
            generation = ss.BeginDeferred(candidateId, in anchor, out retirement);
            sc.Begin(generation, candidateId.Value, ownerTurnId, decision.StreamEpoch, in decision);
            _journal.LastCandidateOutcome = "awaiting-speaker";
            mainStartSample = anchorSample;
            strongUpstreamEvidence = strongNearEnd;
            created = true;
        }

        retirement.Execute(_speaker);
        return true;
    }

    internal bool TryFastConfirmSpeakerConditionedBargeIn(
        in BargeInDecision decision,
        in DuplexAudioFrame frame,
        long existingGeneration,
        SpeakerCandidateId newCandidateId,
        out long generation,
        out long ownerTurnId,
        out long streamEpoch,
        out SpeakerVerificationResult verdict)
    {
        generation = 0;
        ownerTurnId = 0;
        streamEpoch = 0;
        verdict = default;
        if (decision.HasDiscontinuity ||
            frame.HasDiscontinuity ||
            decision.StreamEpoch <= 0 ||
            decision.StreamEpoch != frame.StreamEpoch ||
            decision.StartSample < 0 ||
            decision.EndSampleExclusive <= decision.StartSample)
        {
            return false;
        }

        SpeakerCandidateSession.Retirement retirement = SpeakerCandidateSession.Retirement.None;
        lock (_stateLock)
        {
            if (_runtime.IsStopping || _capture.ActiveTurnId != 0 || _capture.HasPendingCapture || _journal.HasQueued ||
                _speakerCandidate is not { } sc || _speakerSession is not { } ss)
            {
                return false;
            }

            string? fastConfirmUserId = _conversation.CurrentUserId
                ?? (_speaker?.EnrolledUsers.Count == 1 ? _speaker.EnrolledUsers[0].UserId : null);
            if (string.IsNullOrEmpty(fastConfirmUserId))
                return false;

            if (sc.Active && existingGeneration != 0 && sc.IsCurrent(existingGeneration) && !sc.Authorized &&
                ss.TryGetSnapshot(existingGeneration, out SpeakerCandidateSession.Snapshot existingSnap))
            {
                generation = existingGeneration;
                ownerTurnId = existingSnap.OwnerTurnId;
                streamEpoch = existingSnap.StreamEpoch;
                verdict = new SpeakerVerificationResult(
                    SpeakerVerificationStatus.Match,
                    Score: decision.PeakSmoothedTargetProbability,
                    Threshold: _options.SpeakerFastConfirmThreshold,
                    StreamEpoch: streamEpoch,
                    EvidenceStartSample: decision.StartSample,
                    EvidenceEndSampleExclusive: decision.EndSampleExclusive,
                    Reason: SpeakerVerificationReason.SpeakerConditionedDtdFastConfirm,
                    ObservedWindows: decision.TargetConfirmedFrameCount,
                    MatchedWindows: decision.TargetConfirmedFrameCount,
                    RequiredMatches: 1,
                    HighConfidenceMatch: true,
                    UsedStrongUpstreamEvidence: true,
                    CandidateId: existingSnap.CandidateId,
                    MatchedUserId: fastConfirmUserId);
                sc.Authorize(in decision, in verdict);
                _journal.LastCandidateOutcome = "command-authorized-speaker-dtd";
                return true;
            }

            if (sc.Active)
                return false;

            if (!TryGetSpeakerCandidateAnchorLocked(in decision, frame.EndSampleExclusive, out long anchorSample, out _))
                return false;

            ownerTurnId = _conversation.CurrentTurnId;
            streamEpoch = decision.StreamEpoch;
            long maxEndSample = _options.PlaybackMaxCandidateMs > 0 ? NearEndCaptureState.SaturatingAdd(anchorSample, _options.MaxCandidateSamples) : 0;
            var anchor = new SpeakerCandidateSession.Anchor(
                SpeakerVerificationPurpose.BargeInCommand,
                streamEpoch,
                anchorSample,
                frame.EndSampleExclusive,
                MaxEndSampleExclusive: maxEndSample,
                StrongUpstreamEvidence: true,
                OwnerTurnId: ownerTurnId);
            generation = ss.BeginDeferred(newCandidateId, in anchor, out retirement);
            sc.Begin(generation, newCandidateId.Value, ownerTurnId, streamEpoch, in decision);
            verdict = new SpeakerVerificationResult(
                SpeakerVerificationStatus.Match,
                Score: decision.PeakSmoothedTargetProbability,
                Threshold: _options.SpeakerFastConfirmThreshold,
                StreamEpoch: streamEpoch,
                EvidenceStartSample: decision.StartSample,
                EvidenceEndSampleExclusive: decision.EndSampleExclusive,
                Reason: SpeakerVerificationReason.SpeakerConditionedDtdFastConfirm,
                ObservedWindows: decision.TargetConfirmedFrameCount,
                MatchedWindows: decision.TargetConfirmedFrameCount,
                RequiredMatches: 1,
                HighConfidenceMatch: true,
                UsedStrongUpstreamEvidence: true,
                CandidateId: newCandidateId,
                MatchedUserId: fastConfirmUserId);
            sc.Authorize(in decision, in verdict);
            _journal.LastCandidateOutcome = "command-authorized-speaker-dtd";
        }

        retirement.Execute(_speaker);
        return true;
    }

    internal bool TryAuthorizeSpeakerCandidate(long generation, out BargeInDecision decision, out long ownerTurnId, out long streamEpoch)
    {
        decision = default;
        ownerTurnId = 0;
        streamEpoch = 0;
        lock (_stateLock)
        {
            if (_speakerCandidate is not { } sc ||
                !sc.IsCurrent(generation) ||
                sc.Authorized ||
                _speakerSession is not { } ss ||
                !ss.TryGetSnapshot(generation, out SpeakerCandidateSession.Snapshot snapshot))
            {
                return false;
            }

            sc.Authorize();
            _journal.LastCandidateOutcome = "command-authorized";
            decision = sc.AuthorizedDecision;
            ownerTurnId = snapshot.OwnerTurnId;
            streamEpoch = snapshot.StreamEpoch;
            return true;
        }
    }

    internal bool TryDenySpeakerCandidate(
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
        lock (_stateLock)
        {
            if (_speakerCandidate is not { } sc ||
                !sc.IsCurrent(generation) ||
                sc.Authorized ||
                _speakerSession is not { } ss ||
                !ss.TryGetSnapshot(generation, out SpeakerCandidateSession.Snapshot snapshot))
            {
                return false;
            }

            _journal.LastCandidateOutcome = outcome;
            ownerTurnId = snapshot.OwnerTurnId;
            candidateId = snapshot.CandidateId.Value;
            decision = sc.Decision;
            sc.RecordDeniedAnchor(snapshot.StreamEpoch, snapshot.StartSample, snapshot.EndSampleExclusive, in decision, in verdict);
            ClearCandidatePreservingAnchorLocked(out SpeakerCandidateSession.Retirement retirement);
            cleanup = new NearEndCleanupIntents(retirement, PendingTimerToDispose: null, RestoreDuckingLocked());
            return true;
        }
    }

    internal void ClearCandidateOnTriggerInactive(string outcome)
    {
        bool hasCandidate = _speakerCandidate is not null && _speakerCandidate.IsActiveVolatile;
        bool isDucked = _duckingPolicy is not null && _duckingPolicy.IsDuckedVolatile;
        if (!hasCandidate && !isDucked)
            return;

        NearEndCleanupIntents cleanup;
        lock (_stateLock)
        {
            if (_speakerCandidate is { Active: true })
                _journal.LastCandidateOutcome = outcome;

            ClearCandidatePreservingAnchorLocked(out SpeakerCandidateSession.Retirement retirement);
            cleanup = new NearEndCleanupIntents(retirement, PendingTimerToDispose: null, RestoreDuckingLocked());
        }

        ExecuteCleanup(in cleanup);
    }

    internal void ExecuteCleanup(in NearEndCleanupIntents intents)
    {
        if (intents.IsEmpty)
            return;

        Debug.Assert(!IsStateLockHeld && !Monitor.IsEntered(_feedGate));
        intents.SpeakerRetirement.Execute(_speaker);
        intents.PendingTimerToDispose?.Dispose();

        PlaybackDuckingPolicy.Command restore = intents.PlaybackRestore;
        _duckingExecutor.ExecuteRestore(in restore);
    }

    // ---------------------------------------------------------------------------------------
    // Private coordination & ordered feed helpers
    // ---------------------------------------------------------------------------------------

    private BargeInDecision GetRecentDecision()
        => _decisions.GetRecentDecision(_activeNearEndWindow, _options.MinDurationMs, _options.MinRms);

    private static bool ComputePostStopSpeechActive(in DuplexAudioFrame frame, float configuredMinRms)
    {
        ReadOnlyMemory<float> audio = !frame.CaptureAfterAecValid.IsEmpty
            ? frame.CaptureAfterAecValid
            : !frame.CaptureBeforeAecValid.IsEmpty ? frame.CaptureBeforeAecValid : frame.CaptureRawValid;
        ReadOnlySpan<float> samples = audio.Span;
        if (samples.IsEmpty)
            return false;

        double sumSquares = 0;
        for (int i = 0; i < samples.Length; i++)
        {
            float sample = samples[i];
            sumSquares += (double)sample * sample;
        }
        double threshold = configuredMinRms > 0f ? configuredMinRms : 1e-4;
        return Math.Sqrt(sumSquares / samples.Length) >= threshold;
    }

    private bool ObserveQueuedDuplexFrame(in DuplexAudioFrame frame, bool latestNearEndSpeech)
    {
        if (!_journal.HasQueuedVolatile)
            return false;

        lock (_stateLock)
        {
            if (!_journal.TryPeekActive(out NearEndConfirmationLease queued))
                return false;

            if (!frame.HasDiscontinuity && frame.StreamEpoch == queued.Selection.StreamEpoch && _timeline.IsLatestSpeechActive(latestNearEndSpeech))
                _journal.RecordResumedSpeech(frame.StreamEpoch, frame.EndSampleExclusive);
            return true;
        }
    }

    private void QueuePreparedConfirmation(in PreparedConfirmation prepared)
    {
        Debug.Assert(!IsStateLockHeld && !Monitor.IsEntered(_feedGate));
        long operationId = _mailbox.NextOperationId();
        bool queued = false;
        long queuedCandidateId = 0;
        long queuedMainEnd = 0;
        lock (_stateLock)
        {
            if (!_journal.HasQueued &&
                _capture.ActiveTurnId == 0 &&
                !_capture.HasPendingCapture &&
                (!prepared.IdentityRequired || (_speakerCandidate is { } sc && sc.IsCurrent(prepared.Generation))))
            {
                var lease = new NearEndConfirmationLease(
                    operationId,
                    prepared.CandidateId,
                    prepared.OwnerTurnId,
                    prepared.Plan,
                    prepared.Selection,
                    prepared.InitialSegment,
                    prepared.InitialTrackGeneration,
                    prepared.Decision,
                    prepared.Plan.EndpointVadCandidate,
                    prepared.IdentityRequired,
                    prepared.IdentityRequired,
                    prepared.SpeakerResult);
                if (_journal.TryQueue(in lease))
                {
                    _journal.LastCandidateOutcome = prepared.Plan.Ready ? "queued:confirmation" : "queued:confirmation-pending-capture";
                    queuedCandidateId = prepared.CandidateId.Value;
                    queuedMainEnd = _timeline.EndSample;
                    queued = true;
                }
            }
        }

        if (queued)
        {
            bool admitted = _mailbox.TryEnqueueCritical(ControlMessage.BargeInConfirmed(operationId), trackInterruptionAdmission: true);
            if (!admitted)
            {
                NearEndCleanupIntents rollbackCleanup;
                lock (_stateLock)
                {
                    PlaybackDuckingPolicy.Command restore = RestoreDuckingLocked();
                    if (_journal.TryDiscardPending(operationId))
                        _journal.LastCandidateOutcome = "failed:confirmation-overflow";
                    rollbackCleanup = new NearEndCleanupIntents(SpeakerCandidateSession.Retirement.None, PendingTimerToDispose: null, restore);
                }
                ExecuteCleanup(in rollbackCleanup);
            }
            else
            {
                NearEndCapturePlan plan = prepared.Plan;
                NearEndDiagnosticsLog.LogConfirmationQueued(_logger, queuedCandidateId, plan.Ready, in plan, queuedMainEnd);
            }
        }

        if (prepared.IdentityRequired)
        {
            NearEndCleanupIntents clearCleanup = NearEndCleanupIntents.None;
            lock (_stateLock)
            {
                if (_speakerCandidate is { } sc && sc.IsCurrent(prepared.Generation))
                {
                    sc.Clear();
                    sc.ClearDeniedAnchor();
                    bool cancelCandidate = prepared.SpeakerResult.Reason == SpeakerVerificationReason.SpeakerConditionedDtdFastConfirm;
                    SpeakerCandidateSession.Retirement retirement = _speakerSession!.ResetDeferred(cancelCandidate: cancelCandidate);
                    clearCleanup = new NearEndCleanupIntents(retirement, PendingTimerToDispose: null, PlaybackRestore: default);
                }
            }
            ExecuteCleanup(in clearCleanup);
        }
    }

    private void TryActivatePendingCapture()
    {
        NearEndCleanupIntents cleanup = NearEndCleanupIntents.None;
        NearEndCaptureState.Finalization pendingEnd = default;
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

    private bool TryActivatePendingCaptureOrdered(ref NearEndCaptureState.Finalization pendingEnd, ref NearEndCleanupIntents cleanup, bool allowVadFallback = false)
    {
        long turnId;
        NearEndCaptureState.ActivationIntent intent;
        NearEndCleanupIntents stepCleanup = NearEndCleanupIntents.None;
        lock (_stateLock)
        {
            if (!_capture.TryGetPending(out NearEndCaptureState.PendingCapture pending))
            {
                ITimer? strayTimer = _capture.TakePendingTimerForDispose();
                if (strayTimer is not null)
                    cleanup = new NearEndCleanupIntents(SpeakerCandidateSession.Retirement.None, strayTimer, default);
                return false;
            }

            if (_capture.DirectFeedsInFlight != 0 || !_timeline.TryGetBounds(out long streamEpoch, out long retainedStart, out long endSample))
                return false;

            NearEndCapturePlan pendingPlan = pending.Plan;
            BargeInDecision pendingDecision = pending.Lease.Decision;
            intent = NearEndCaptureState.PlanActivation(
                in pendingPlan,
                in pendingDecision,
                streamEpoch,
                retainedStart,
                endSample,
                _timeline,
                _options.PreRollSamples,
                ComputeMaxCandidateAgeSamples(),
                allowVadFallback,
                _options.RecognitionAudioLimitSamples);
            if (!intent.CanActivate)
                return false;

            if (!_capture.ActivatePending(intent.StreamEpoch, intent.StartSample, intent.SpeechDurationMs))
            {
                cleanup = new NearEndCleanupIntents(SpeakerCandidateSession.Retirement.None, _capture.TakePendingTimerForDispose(), default);
                return false;
            }

            NearEndCaptureState.SpeechOrigin speechOrigin = _capture.CurrentSpeechOrigin;
            if (_timeline.ReconcileOnCaptureActive(intent.StreamEpoch, intent.StartSample, intent.EndSampleExclusive, intent.LocatedVad || pending.Plan.EndpointVadCandidate, intent.Rebased, requireAcknowledgedEndpoint: false, in speechOrigin, out long drainTargetSample))
                _capture.BeginDrain(intent.StreamEpoch, drainTargetSample, hasDiscontinuity: false, _options.DrainTimeoutSamples);

            turnId = pending.TurnId;
            stepCleanup = new NearEndCleanupIntents(SpeakerCandidateSession.Retirement.None, _capture.TakePendingTimerForDispose(), default);
        }

        cleanup = stepCleanup;
        NearEndDiagnosticsLog.LogPendingCaptureActivated(_logger, turnId, intent.StreamEpoch, intent.StartSample, intent.EndSampleExclusive, intent.Rebased);
        DrainUnfedMainAudioBeforeFeed(ref pendingEnd);
        if (!pendingEnd.Claimed)
        {
            lock (_stateLock)
            {
                if (_capture.TryClaimEndFinalization(out TimeSpan speechDuration, out NearEndCaptureState.DrainOutcome outcome))
                    pendingEnd = new NearEndCaptureState.Finalization(true, turnId, speechDuration, outcome);
            }
        }
        return true;
    }

    private void ExpirePendingCapture(long operationId)
    {
        NearEndCleanupIntents activationCleanup = NearEndCleanupIntents.None;
        NearEndCleanupIntents expiryCleanup = NearEndCleanupIntents.None;
        NearEndCaptureState.Finalization pendingEnd = default;
        try
        {
            lock (_feedGate)
            {
                NearEndCaptureState.PendingCapture expired;
                lock (_stateLock)
                {
                    if (!_capture.TryGetPending(out NearEndCaptureState.PendingCapture current) || current.Lease.OperationId != operationId)
                        return;
                    expired = current;
                }

                if (TryActivatePendingCaptureOrdered(ref pendingEnd, ref activationCleanup))
                    return;
                if (expired.Plan.PreferEndpointVadStart)
                {
                    TryActivatePendingCaptureOrdered(ref pendingEnd, ref activationCleanup, allowVadFallback: true);
                    if (pendingEnd.Claimed)
                        return;
                }

                long mainEnd;
                NearEndCaptureState.Finalization expiredEnd = NearEndCaptureState.Finalization.None;
                lock (_stateLock)
                {
                    if (_capture.ActiveTurnId != expired.TurnId)
                        return;

                    long streamEpoch = _timeline.StreamEpoch;
                    mainEnd = _timeline.EndSample;
                    if (_capture.Pending)
                    {
                        _capture.ActivatePending(streamEpoch, mainEnd, speechDurationMs: 0);
                        expiryCleanup = new NearEndCleanupIntents(SpeakerCandidateSession.Retirement.None, _capture.TakePendingTimerForDispose(), default);
                    }

                    _timeline.ClearCandidate();
                    _timeline.ClearUnowned();
                    _capture.BeginDrain(streamEpoch, mainEnd, hasDiscontinuity: false, _options.DrainTimeoutSamples);
                    if (_capture.TryClaimEndFinalization(out TimeSpan speechDuration, out NearEndCaptureState.DrainOutcome outcome))
                        expiredEnd = new NearEndCaptureState.Finalization(true, expired.TurnId, speechDuration, outcome);
                }

                NearEndDiagnosticsLog.LogPendingCaptureExpired(_logger, expired.TurnId, expired.Plan.StartSample, mainEnd, expiredEnd.Claimed);
                if (expiredEnd.Claimed)
                    pendingEnd = expiredEnd;
            }
        }
        finally
        {
            ExecuteCleanup(in activationCleanup);
            ExecuteCleanup(in expiryCleanup);
            CompleteFinalization(in pendingEnd);
        }
    }

    private void DrainUnfedMainAudioBeforeFeed(ref NearEndCaptureState.Finalization pendingEnd)
    {
        MainAudioObservation observation;
        lock (_stateLock)
        {
            if (_capture.ActiveTurnId == 0 || !_capture.DirectFeed)
                return;

            long startSample = _capture.DirectFeedNextSample;
            long endSample = _timeline.EndSample;
            if (endSample <= startSample ||
                !_timeline.TryValidateRange(_timeline.StreamEpoch, startSample, endSample, out AudioSegment range, out long trackGen))
                return;

            observation = new MainAudioObservation(
                _timeline.Generation,
                trackGen,
                range.StreamEpoch,
                range.StartSample,
                range.EndSampleExclusive,
                HasDiscontinuity: false);
        }

        AdvanceFromRecognitionAudioCore(observation, ref pendingEnd);
    }

    private void AdvanceFromRecognitionAudioCore(MainAudioObservation observation, ref NearEndCaptureState.Finalization pendingEnd)
    {
        if (observation.EndSample <= observation.StartSample)
            return;

        NearEndCaptureState.FeedDecision feed;
        lock (_stateLock)
            feed = _capture.ReserveFeed(in observation, _timeline.Generation, _timeline.StreamEpoch);

        ExecuteReservedFeed(in feed, observation.TrackGeneration, ref pendingEnd);
    }

    private void ExecuteReservedFeed(in NearEndCaptureState.FeedDecision feed, long expectedTrackGeneration, ref NearEndCaptureState.Finalization pendingEnd)
    {
        if (!feed.Handled)
            return;

        if (feed.Reservation.IsValid)
        {
            NearEndCaptureState.FeedReservation reservation = feed.Reservation;
            var segment = new AudioSegment(reservation.StreamEpoch, reservation.StartSample, reservation.EndSampleExclusive);
            AudioTrackBounds bounds = _processedTrack.GetBounds();
            bool trackCompatible = bounds.HasData &&
                bounds.StreamEpoch == segment.StreamEpoch &&
                (expectedTrackGeneration == 0 || bounds.TimelineGeneration == expectedTrackGeneration) &&
                segment.EndSampleExclusive <= bounds.EndSampleExclusive;
            if (!trackCompatible)
            {
                // Track epoch/generation shifted before enqueue: complete reservation cleanly without feeding dead coordinates.
                NearEndCaptureState.Finalization staleFinalization = NearEndCaptureState.Finalization.None;
                lock (_stateLock)
                {
                    _capture.CompleteFeed(reservation.TurnId, in reservation, failed: false);
                    if (_capture.TryClaimEndFinalization(out TimeSpan speechDuration, out NearEndCaptureState.DrainOutcome outcome))
                        staleFinalization = new NearEndCaptureState.Finalization(true, reservation.TurnId, speechDuration, outcome);
                }

                if (staleFinalization.Claimed)
                    pendingEnd = staleFinalization;
                return;
            }

            if (segment.StartSample < bounds.RetainedStartSample)
            {
                segment = segment.ClampStart(bounds.RetainedStartSample);
                if (!segment.IsNonEmpty)
                {
                    NearEndCaptureState.Finalization overrunFinalization = NearEndCaptureState.Finalization.None;
                    lock (_stateLock)
                    {
                        _capture.CompleteFeed(reservation.TurnId, in reservation, failed: true);
                        if (_capture.TryClaimEndFinalization(out TimeSpan speechDuration, out NearEndCaptureState.DrainOutcome outcome))
                            overrunFinalization = new NearEndCaptureState.Finalization(true, reservation.TurnId, speechDuration, outcome);
                    }

                    ReportDataPlaneFault("asr-feed-buffer-overrun");
                    if (overrunFinalization.Claimed)
                        pendingEnd = overrunFinalization;
                    return;
                }
            }

            int length = checked((int)segment.Length);
            Exception? feedError = null;
            bool accepted = false;
            bool attached = false;
            try
            {
                Debug.Assert(!IsStateLockHeld);
                accepted = _recognition.TryAdvanceAudio(reservation.TurnId, in segment, expectedTrackGeneration);
                if (!accepted)
                    attached = _recognition.HasAttachedSession(reservation.TurnId);
            }
            catch (Exception ex)
            {
                feedError = ex;
            }

            NearEndCaptureState.Finalization finalization = NearEndCaptureState.Finalization.None;
            lock (_stateLock)
            {
                if (accepted && length > 0)
                    _capture.AddSamples(reservation.TurnId, length);
                _capture.CompleteFeed(reservation.TurnId, in reservation, failed: feedError is not null || !accepted);
                if (_capture.TryClaimEndFinalization(out TimeSpan speechDuration, out NearEndCaptureState.DrainOutcome outcome))
                    finalization = new NearEndCaptureState.Finalization(true, reservation.TurnId, speechDuration, outcome);
            }

            if (feedError is null && !accepted)
                ReportDataPlaneFault(attached ? "asr-feed-queue-overflow" : "asr-pending-queue-overflow");
            if (finalization.Claimed)
                pendingEnd = finalization;
            if (feedError is not null)
                ExceptionDispatchInfo.Capture(feedError).Throw();
            return;
        }

        if (feed.Finalized)
            pendingEnd = new NearEndCaptureState.Finalization(true, feed.TurnId, feed.SpeechDuration, feed.Outcome);
    }

    private void CompleteFinalization(in NearEndCaptureState.Finalization finalization)
    {
        if (!finalization.Claimed)
            return;

        Debug.Assert(!IsStateLockHeld && !Monitor.IsEntered(_feedGate));
        if (!TryStopCaptureCore(finalization.TurnId, startCooldown: true, out ActiveCaptureAudioStats stats, out NearEndCleanupIntents cleanup))
            return;

        ExecuteCleanup(in cleanup);
        NearEndDiagnosticsLog.LogCaptureEnded(_logger, _audioFormat, finalization.TurnId, finalization.SpeechDuration, stats.PreRollSource, stats.PreRollSamples, stats.DirectFeedSamples, finalization.Outcome);
        _ = _mailbox.TryEnqueueCritical(ControlMessage.NearEndSpeechEnded(finalization.TurnId, finalization.SpeechDuration));
    }

    private bool TryStopCaptureCore(long turnId, bool startCooldown, out ActiveCaptureAudioStats stats, out NearEndCleanupIntents cleanup)
    {
        stats = default;
        cleanup = NearEndCleanupIntents.None;
        lock (_stateLock)
        {
            if (_capture.ActiveTurnId != turnId)
                return false;

            stats = new ActiveCaptureAudioStats(_capture.PreRollSource, _capture.PreRollSamples, _capture.DirectFeedSamples);
            _capture.Stop();
            ITimer? timerToDispose = _capture.TakePendingTimerForDispose();
            _timeline.ClearCaptureObservation();
            _journal.Clear();
            _timeline.ClearCandidate();
            _timeline.ClearUnowned();
            ClearCandidateAndAnchorLocked(out SpeakerCandidateSession.Retirement retirement);
            if (startCooldown)
                StartCooldown();

            cleanup = new NearEndCleanupIntents(retirement, timerToDispose, PlaybackRestore: default);
            return true;
        }
    }

    private void ReportDataPlaneFault(string detail)
    {
        if (Interlocked.Exchange(ref _dataPlaneFaultReported, 1) != 0)
            return;

        Debug.Assert(!IsStateLockHeld);
        _mailbox.TryTerminate(new AssistantFailure("VBX-CTRL-018", "capacity", "active-near-end-data-plane", detail));
    }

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
            _journal.LastCandidateOutcome = "skipped:candidate-state-mismatch";
            return false;
        }

        if (_journal.HasQueued)
            return false;

        if (!NearEndCaptureState.TryBuildPlan(in decision, _timeline, candidateStreamEpoch, candidateMainStartSample, _options, _audioFormat, out NearEndCapturePlan plan))
        {
            cannotStartOutcome = "failed:missing-decision-timeline:terminal";
            logCannotStart = !string.Equals(_journal.LastCandidateOutcome, cannotStartOutcome, StringComparison.Ordinal);
            _journal.LastCandidateOutcome = cannotStartOutcome;
            ClearCandidatePreservingAnchorLocked(out SpeakerCandidateSession.Retirement retirement);
            cleanup = new NearEndCleanupIntents(retirement, PendingTimerToDispose: null, RestoreDuckingLocked());
            return false;
        }

        ActiveNearEndPreRollSelection selection;
        AudioSegment initialSegment;
        long initialTrackGeneration;
        if (!plan.PreferEndpointVadStart &&
            _capture.DirectFeedsInFlight == 0 &&
            NearEndCaptureState.TryResolvePlanSegment(
                in plan,
                in decision,
                _timeline,
                _options.TimelineAlignedAudioLimitSamples,
                out selection,
                out initialSegment,
                out initialTrackGeneration))
        {
            plan = plan with { Ready = true };
        }
        else
        {
            plan = plan with { Ready = false };
            selection = NearEndCaptureState.CreatePendingSelection(in plan, in decision);
            initialSegment = AudioSegment.Empty;
            initialTrackGeneration = 0;
        }

        prepared = new PreparedConfirmation(
            identityRequired,
            generation,
            candidateId,
            ownerTurnId,
            decision,
            speakerResult,
            plan,
            selection,
            initialSegment,
            initialTrackGeneration);
        return true;
    }

    private void TryExtendEndpointCandidateLocked(in AudioSegment segment)
    {
        if (_timeline.CandidateGeneration != _timeline.Generation)
            return;

        _timeline.MarkCandidateLocationAttempted();
        if (segment.StreamEpoch != _timeline.StreamEpoch ||
            segment.EndSampleExclusive > _timeline.EndSample ||
            (_timeline.CandidateStreamEpoch != 0 && _timeline.CandidateStreamEpoch != segment.StreamEpoch))
        {
            return;
        }

        _timeline.ExtendCandidate(segment.StreamEpoch, segment.StartSample, segment.EndSampleExclusive);
        if (_journal.TryPeekActive(out NearEndConfirmationLease lease) && lease.CapturePlan.PreferEndpointVadStart)
        {
            BargeInDecision leaseDecision = lease.Decision;
            if (_timeline.TryGetCandidateStart(in leaseDecision, ComputeMaxCandidateAgeSamples(), out _, out long onset, out _))
                _journal.RecordVadStart(_timeline.Generation, onset);
        }
    }

    private bool TryGetSpeakerCandidateAnchorLocked(in BargeInDecision decision, long frameEndSampleExclusive, out long anchorSample, out string trigger)
    {
        long deniedFloor = 0;
        bool hasDeniedFloor = _speakerCandidate is not null && _speakerCandidate.TryGetDeniedAnchorFloor(decision.StreamEpoch, out deniedFloor);

        bool dtdEvidence = NearEndDecisionRules.HasNearEndSpeechEvidence(in decision);
        bool vadEvidence = !_timeline.IsCurrentUnowned &&
            _timeline.TryGetCandidateStart(in decision, ComputeMaxCandidateAgeSamples(), out _, out _, out _) &&
            _timeline.CandidateEndSample > decision.StartSample &&
            _timeline.CandidateStartSample < decision.EndSampleExclusive &&
            (!hasDeniedFloor || _timeline.CandidateEndSample > deniedFloor);
        trigger = dtdEvidence ? "dtd" : "endpoint-vad";
        if (!dtdEvidence && !vadEvidence)
        {
            anchorSample = 0;
            return false;
        }

        anchorSample = vadEvidence
            ? _timeline.CandidateStartSample
            : decision.FirstAcceptedStartSample >= decision.StartSample && decision.FirstAcceptedStartSample < decision.EndSampleExclusive
                ? decision.FirstAcceptedStartSample
                : decision.StartSample;
        if (hasDeniedFloor && anchorSample < deniedFloor)
            anchorSample = deniedFloor;

        return anchorSample < frameEndSampleExclusive;
    }

    private void ClearCandidatePreservingAnchorLocked(out SpeakerCandidateSession.Retirement retirement)
    {
        _speakerCandidate?.Clear();
        retirement = _speakerSession?.ResetDeferred() ?? SpeakerCandidateSession.Retirement.None;
    }

    private void ClearCandidateAndAnchorLocked(out SpeakerCandidateSession.Retirement retirement)
    {
        ClearCandidatePreservingAnchorLocked(out retirement);
        _speakerCandidate?.ClearDeniedAnchor();
    }

    private PlaybackDuckingPolicy.Command RestoreDuckingLocked() => _duckingPolicy?.Restore() ?? PlaybackDuckingPolicy.Command.None;

    private long ComputeMaxCandidateAgeSamples() => _options.MaxCandidateAgeSamples;

    private readonly record struct ActiveCaptureAudioStats(string PreRollSource, int PreRollSamples, long DirectFeedSamples);

    private readonly record struct PreparedConfirmation(
        bool IdentityRequired,
        long Generation,
        SpeakerCandidateId CandidateId,
        long OwnerTurnId,
        BargeInDecision Decision,
        SpeakerVerificationResult SpeakerResult,
        NearEndCapturePlan Plan,
        ActiveNearEndPreRollSelection Selection,
        AudioSegment InitialSegment,
        long InitialTrackGeneration);
}
