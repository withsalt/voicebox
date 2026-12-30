using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Kernel.Models;
using VoiceBox.Assistant.Kernel.Signals;
using VoiceBox.Assistant.Modules.BargeIn.Controllers;
using VoiceBox.Assistant.Modules.Playback.Controllers;
using VoiceBox.Assistant.Modules.Recognition.Controllers;
using VoiceBox.Assistant.Modules.Wakeup.Models;
using VoiceBox.Assistant.Modules.Wakeup.Policies;
using VoiceBox.Assistant.Runtime.Control;
using VoiceBox.Assistant.Runtime.Control.Contracts;
using VoiceBox.Assistant.Runtime.Control.Models;
using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.VadService.Models;

namespace VoiceBox.Assistant.Modules.TurnBoundary.Controllers;

/// <summary>
/// Audio-callback side of the turn boundary. Admits VAD boundary events to <see cref="ControlMailbox"/>
/// and routes active utterance <see cref="AudioSegment"/> intervals directly into the turn's single
/// <see cref="RecognitionSession"/> channel once attached, buffering only pre-admission/candidate
/// descriptors in a fixed 256-slot value-type ring with zero heap audio copies.
/// </summary>
internal sealed class SpeechBoundaryIngress
{
    private const int DeferredSpeakingSegmentCapacity = 256;

    private readonly ControlMailbox _mailbox;
    private readonly ITurnStateView _turnState;
    private readonly NearEndCoordinator? _nearEnd;
    private readonly VadSpeakerGate _speakerGate;
    private readonly PlaybackStartupGuard? _startupGuard;
    private readonly AudioTrack? _processedTrack;
    private readonly int _sampleRate;
    private readonly int _channels;
    private readonly int _listeningMinDurationMs;
    private readonly float _listeningMinRms;
    private readonly object _lock = new();
    private readonly DeferredSpeakingSegment[] _deferredSegments = new DeferredSpeakingSegment[DeferredSpeakingSegmentCapacity];

    private int _deferredHead;
    private int _deferredCount;
    private RecognitionSession? _directSession;
    private long _directEpoch;
    private long _directUtteranceId;
    private long _utteranceId;
    private bool _inSpeech;
    private bool _currentSpeechStartedOnReplay;
    private long _currentSpeechDetectionSample;
    private long _speechAdmissionEpoch;
    private long _pendingSpeechStartUtteranceId;
    private long _settledSpeechStartUtteranceId;
    private int _speechAudioDrainScheduled;
    private int _captureDiscontinuityPending;
    private long _authorizedWakeupReplayEpoch = -1;
    private int _authorizedWakeupReplayThreadId;
    private string? _authorizedWakeupReplayUserId;
    private long _pendingWakeupFollowUpEpoch = -1;
    private WakeupFollowUp _pendingWakeupFollowUp;
    private long _pendingOnsetRecoveryUtteranceId;
    private long _pendingOnsetRecoveryOriginalStart;
    private long _pendingOnsetRecoveryStart;
    private long _nextWakeupReplayToken;
    private long _mutedUntilWakeupReplayToken;

    public SpeechBoundaryIngress(
        ControlMailbox mailbox,
        ITurnStateView turnState,
        int listeningMinDurationMs,
        float listeningMinRms,
        NearEndCoordinator? nearEnd,
        VadSpeakerGate speakerGate,
        PlaybackStartupGuard? startupGuard = null,
        AudioTrack? processedTrack = null,
        int sampleRate = 0,
        int channels = 0)
    {
        _mailbox = mailbox ?? throw new ArgumentNullException(nameof(mailbox));
        _turnState = turnState ?? throw new ArgumentNullException(nameof(turnState));
        _listeningMinDurationMs = listeningMinDurationMs;
        _listeningMinRms = listeningMinRms;
        _nearEnd = nearEnd;
        _speakerGate = speakerGate ?? throw new ArgumentNullException(nameof(speakerGate));
        _startupGuard = startupGuard;
        _processedTrack = processedTrack;
        _sampleRate = sampleRate;
        _channels = channels;
    }

    public long AdmissionEpoch => Volatile.Read(ref _speechAdmissionEpoch);

    public bool IsInSpeech
    {
        get { lock (_lock) return _inSpeech; }
    }

    public bool IsInSpeechAtOrBefore(long deadlineSample)
    {
        lock (_lock)
            return _inSpeech && (_currentSpeechStartedOnReplay || _currentSpeechDetectionSample <= deadlineSample);
    }

    public bool HasPendingListeningProjection => Volatile.Read(ref _pendingSpeechStartUtteranceId) > Volatile.Read(ref _settledSpeechStartUtteranceId);

    public void BeginWakeupReplay(string? wakeupReplayUserId = null, WakeupFollowUp wakeupFollowUp = default)
        => _ = TryBeginWakeupReplay(expectedReplayToken: 0, authorizeReplay: true, wakeupReplayUserId, wakeupFollowUp, out _);

    public bool IsWakeupReplayTokenCurrent(long replayToken)
    {
        if (replayToken <= 0)
            return true;

        lock (_lock)
            return _mutedUntilWakeupReplayToken == replayToken;
    }

    public bool TryBeginWakeupReplay(
        long expectedReplayToken,
        bool authorizeReplay,
        string? wakeupReplayUserId,
        WakeupFollowUp wakeupFollowUp,
        out WakeupFollowUp boundFollowUp)
    {
        lock (_lock)
        {
            if (expectedReplayToken != 0 && _mutedUntilWakeupReplayToken != expectedReplayToken)
            {
                boundFollowUp = default;
                return false;
            }

            Volatile.Write(ref _mutedUntilWakeupReplayToken, 0);
            if (authorizeReplay)
            {
                _authorizedWakeupReplayEpoch = _speechAdmissionEpoch;
                _authorizedWakeupReplayThreadId = Environment.CurrentManagedThreadId;
                _authorizedWakeupReplayUserId = wakeupReplayUserId;
            }
            if (wakeupFollowUp.IsValid)
            {
                boundFollowUp = wakeupFollowUp with { AdmissionEpoch = _speechAdmissionEpoch };
                _pendingWakeupFollowUpEpoch = _speechAdmissionEpoch;
                _pendingWakeupFollowUp = boundFollowUp;
            }
            else
            {
                boundFollowUp = default;
                _pendingWakeupFollowUpEpoch = -1;
                _pendingWakeupFollowUp = default;
            }
            return true;
        }
    }

    public void ResetForVadReset()
    {
        lock (_lock)
        {
            _inSpeech = false;
            _currentSpeechStartedOnReplay = false;
            _currentSpeechDetectionSample = 0;
            _directSession = null;
            ClearPendingOnsetRecoveryLocked();
        }
    }

    public void ClearWakeupFollowUp(long followUpId = 0)
    {
        lock (_lock)
        {
            if (followUpId == 0 || _pendingWakeupFollowUp.Id == followUpId)
            {
                _pendingWakeupFollowUpEpoch = -1;
                _pendingWakeupFollowUp = default;
            }
        }
    }

    public void ReleaseWakeupReplayMute(long expectedReplayToken = 0)
    {
        lock (_lock)
        {
            if (expectedReplayToken == 0 || _mutedUntilWakeupReplayToken == expectedReplayToken)
                Volatile.Write(ref _mutedUntilWakeupReplayToken, 0);
        }
    }

    public void EndWakeupReplay()
    {
        lock (_lock)
        {
            _authorizedWakeupReplayEpoch = -1;
            _authorizedWakeupReplayThreadId = 0;
            _authorizedWakeupReplayUserId = null;
        }
    }

    public void OnSpeechStarted(object? sender, VadSpeechEventArgs e)
    {
        TurnState current = _turnState.Snapshot;
        AssistantState currentState = current.ConversationState;
        bool activeCapture = _nearEnd?.HasActiveCapture == true;
        bool shouldProjectListening = false;
        long admissionEpoch;
        long utteranceId;
        bool wakeupReplayAuthorized;
        string? wakeupReplayUserId = null;
        WakeupFollowUp? wakeupFollowUp = null;
        bool shouldAttemptOnsetRecovery = false;
        WakeupFollowUp recoveryFollowUp = default;
        lock (_lock)
        {
            if (_mutedUntilWakeupReplayToken != 0)
                return;

            admissionEpoch = _speechAdmissionEpoch;
            utteranceId = ++_utteranceId;
            _inSpeech = true;
            _directSession = null;
            ClearPendingOnsetRecoveryLocked();
            bool onReplayThread = _authorizedWakeupReplayEpoch == admissionEpoch && _authorizedWakeupReplayThreadId == Environment.CurrentManagedThreadId;
            _currentSpeechStartedOnReplay = onReplayThread;
            _currentSpeechDetectionSample = e.SpeechSegment.EndSampleExclusive;
            wakeupReplayAuthorized = onReplayThread;
            if (onReplayThread)
            {
                wakeupReplayUserId = _authorizedWakeupReplayUserId;
                _authorizedWakeupReplayEpoch = -1;
                _authorizedWakeupReplayThreadId = 0;
                _authorizedWakeupReplayUserId = null;
            }

            if (_pendingWakeupFollowUpEpoch == admissionEpoch && _pendingWakeupFollowUp.IsValid)
            {
                WakeupFollowUp pending = _pendingWakeupFollowUp;
                bool sameEpoch = e.SpeechSegment.StreamEpoch == pending.StreamEpoch;
                // Use EndSampleExclusive (VAD onset + MinSpeechFrame) rather than StartSample because VAD
                // PreSpeechPaddingMs pulls StartSample back into pre-speech silence by up to 300ms.
                long speechDetectionSample = e.SpeechSegment.EndSampleExclusive;
                bool withinFollowUpWindow = onReplayThread || (sameEpoch && speechDetectionSample <= pending.DeadlineSample);
                if (withinFollowUpWindow)
                {
                    // Keep _pendingWakeupFollowUp armed until control plane actually consumes it (StartListeningTurn /
                    // HandleWakeupFollowUpExpired / denial) so a discarded brief breath does not strip follow-up auth
                    // from a real command starting right after inside the same window.
                    wakeupFollowUp = pending;
                    if (!wakeupReplayAuthorized && sameEpoch && speechDetectionSample <= pending.SeamlessAuthEndSample)
                    {
                        wakeupReplayAuthorized = true;
                        wakeupReplayUserId = pending.UserId;
                    }

                    if (!activeCapture
                        && currentState == AssistantState.Idle
                        && sameEpoch
                        && pending.ReplayStartSample > 0
                        && e.SpeechSegment.StartSample == pending.ReplayStartSample)
                    {
                        shouldAttemptOnsetRecovery = true;
                        recoveryFollowUp = pending;
                    }
                }
                else
                {
                    _pendingWakeupFollowUp = default;
                    _pendingWakeupFollowUpEpoch = -1;
                }
            }

            shouldProjectListening = currentState == AssistantState.Idle
                && _listeningMinDurationMs == 0
                && _listeningMinRms == 0
                && !activeCapture
                && _startupGuard?.IsActive != true
                && (current.WakeMode != AssistantWakeMode.WaitingForWakeWord || wakeupReplayAuthorized);
            if (shouldProjectListening)
                MarkPendingSpeechStart(utteranceId);
        }

        AudioSegment effectiveSpeechSegment = e.SpeechSegment;
        if (shouldAttemptOnsetRecovery && _processedTrack is not null)
        {
            long recoveredStart = WakeupOnsetRecovery.RecoverStartSample(_processedTrack, in recoveryFollowUp, e.SpeechSegment, _sampleRate, _channels);
            if (recoveredStart < e.SpeechSegment.StartSample)
            {
                lock (_lock)
                {
                    if (_mutedUntilWakeupReplayToken == 0 && _speechAdmissionEpoch == admissionEpoch && _utteranceId == utteranceId && _inSpeech)
                    {
                        _pendingOnsetRecoveryUtteranceId = utteranceId;
                        _pendingOnsetRecoveryOriginalStart = e.SpeechSegment.StartSample;
                        _pendingOnsetRecoveryStart = recoveredStart;
                        effectiveSpeechSegment = new AudioSegment(e.SpeechSegment.StreamEpoch, recoveredStart, e.SpeechSegment.EndSampleExclusive);
                    }
                }
            }
        }

        if (currentState == AssistantState.Speaking || activeCapture)
            _nearEnd?.ObserveEndpointSpeechStarted(effectiveSpeechSegment);

        bool accepted = _mailbox.TryEnqueueCritical(
            ControlMessage.SpeechStarted(activeCapture, admissionEpoch, wakeupReplayAuthorized, utteranceId, wakeupReplayUserId, wakeupFollowUp));
        if (!accepted && shouldProjectListening)
            SettlePendingSpeechStart(utteranceId);
    }

    public void OnSpeaking(object? sender, VadSpeechEventArgs e)
    {
        AudioSegment segment = e.ChunkSegment;
        if (!segment.IsNonEmpty || Volatile.Read(ref _mutedUntilWakeupReplayToken) != 0)
            return;

        bool activeNearEndCapture = _nearEnd?.HasActiveCapture == true;
        if (_turnState.ConversationState == AssistantState.Speaking || activeNearEndCapture)
            _nearEnd?.ObserveEndpointSpeechSegment(in segment);

        if (activeNearEndCapture)
            return;

        RecognitionSession? directSession = null;
        bool directFed = false;
        bool directOverflow = false;
        bool deferredOverflow = false;
        bool scheduleDrain = false;

        lock (_lock)
        {
            if (_mutedUntilWakeupReplayToken != 0)
                return;

            if (_pendingOnsetRecoveryUtteranceId != 0)
            {
                if (_pendingOnsetRecoveryUtteranceId == _utteranceId
                    && segment.StartSample == _pendingOnsetRecoveryOriginalStart
                    && _pendingOnsetRecoveryStart < segment.StartSample)
                {
                    segment = new AudioSegment(segment.StreamEpoch, _pendingOnsetRecoveryStart, segment.EndSampleExclusive);
                }

                ClearPendingOnsetRecoveryLocked();
            }

            long admissionEpoch = _speechAdmissionEpoch;
            if (_directSession is { } session && _directEpoch == admissionEpoch && _directUtteranceId == _utteranceId && _inSpeech)
            {
                directSession = session;
                directFed = true;
                directOverflow = !session.TryAdvanceAudio(in segment);
            }
            else if (_deferredCount < DeferredSpeakingSegmentCapacity)
            {
                EnqueueDeferredLocked(new DeferredSpeakingSegment(admissionEpoch, _utteranceId, segment));
                scheduleDrain = true;
            }
            else
            {
                deferredOverflow = true;
            }
        }

        if (directOverflow)
        {
            ReportRecognitionOverflow(directSession!);
            return;
        }

        if (directFed)
            return;

        if (deferredOverflow)
            _mailbox.TryTerminate(new AssistantFailure("VBX-CTRL-007", "capacity", "speech-audio-data-plane", "deferred-speaking-overflow"));

        if (scheduleDrain)
            ScheduleDeferredSpeakingDrain();
    }

    public void OnSpeechEnded(object? sender, VadSpeechEventArgs e)
    {
        TimeSpan duration = e.Duration;
        long admissionEpoch;
        long utteranceId;
        lock (_lock)
        {
            if (_mutedUntilWakeupReplayToken != 0)
                return;

            admissionEpoch = _speechAdmissionEpoch;
            utteranceId = _utteranceId;
            _inSpeech = false;
            _currentSpeechStartedOnReplay = false;
            _currentSpeechDetectionSample = 0;
            _directSession = null;
            ClearPendingOnsetRecoveryLocked();
        }

        bool endpointObservationApplied = _nearEnd?.HasActiveCapture == true;
        if (endpointObservationApplied)
        {
            _nearEnd!.ObserveEndpointSpeechEnded();
            if (_speakerGate.HasActiveCandidate)
                _ = _mailbox.TryEnqueueCritical(ControlMessage.SpeechEnded(duration, endpointObservationApplied: true, admissionEpoch, utteranceId));
            return;
        }

        _nearEnd?.ObserveUnownedEndpointSpeechEnded();
        _ = _mailbox.TryEnqueueCritical(ControlMessage.SpeechEnded(duration, endpointObservationApplied: false, admissionEpoch, utteranceId));
    }

    /// <summary>
    /// Atomically drains any pre-admission segments for (<paramref name="admissionEpoch"/>, <paramref name="utteranceId"/>)
    /// into <paramref name="session"/> and attaches <paramref name="session"/> as the direct audio target while this
    /// utterance remains active. Reports VBX-CTRL-020 on channel overflow and returns false.
    /// </summary>
    public bool AttachDirectSession(RecognitionSession session, long admissionEpoch, long utteranceId)
    {
        ArgumentNullException.ThrowIfNull(session);
        if (session.IsClosing)
            return true;

        bool overflow = false;
        lock (_lock)
        {
            while (TryPeekDeferredLocked(out DeferredSpeakingSegment head))
            {
                if (head.AdmissionEpoch != admissionEpoch || head.UtteranceId < utteranceId)
                {
                    DequeueDeferredLocked();
                    continue;
                }

                if (head.UtteranceId > utteranceId)
                    break;

                DequeueDeferredLocked();
                AudioSegment segment = head.Segment;
                if (!session.TryAdvanceAudio(in segment))
                {
                    overflow = true;
                    break;
                }
            }

            if (!overflow && !session.IsClosing && _speechAdmissionEpoch == admissionEpoch && _utteranceId == utteranceId && _inSpeech)
            {
                _directSession = session;
                _directEpoch = admissionEpoch;
                _directUtteranceId = utteranceId;
            }
        }

        if (overflow)
        {
            ReportRecognitionOverflow(session);
            return false;
        }

        return true;
    }

    public void ClearDirectSession(long turnId = 0)
    {
        lock (_lock)
        {
            if (turnId == 0 || _directSession?.TurnId == turnId)
                _directSession = null;
        }
    }

    public bool TryReadAdmittedSegment(long maxUtteranceId, out AudioSegment segment)
    {
        lock (_lock)
        {
            long currentEpoch = _speechAdmissionEpoch;
            while (TryPeekDeferredLocked(out DeferredSpeakingSegment head))
            {
                if (head.AdmissionEpoch != currentEpoch)
                {
                    DequeueDeferredLocked();
                    continue;
                }

                if (head.UtteranceId > maxUtteranceId)
                    break;

                DequeueDeferredLocked();
                segment = head.Segment;
                return true;
            }
        }

        segment = AudioSegment.Empty;
        return false;
    }

    public bool HasDeferredSpeakingAudioFor(long maxUtteranceId)
    {
        lock (_lock)
        {
            return TryPeekDeferredLocked(out DeferredSpeakingSegment head) &&
                head.AdmissionEpoch == _speechAdmissionEpoch &&
                head.UtteranceId <= maxUtteranceId;
        }
    }

    public void ReleaseAudioDrainSchedule() => Interlocked.Exchange(ref _speechAudioDrainScheduled, 0);

    public void ScheduleDeferredSpeakingDrain()
    {
        if (Interlocked.Exchange(ref _speechAudioDrainScheduled, 1) != 0)
            return;

        if (!_mailbox.TryEnqueueCritical(ControlMessage.SpeechAudioAvailable()))
            Interlocked.Exchange(ref _speechAudioDrainScheduled, 0);
    }

    public bool IsCurrentAdmissionEpoch(long admissionEpoch) => admissionEpoch == AdmissionEpoch;

    public void SettlePendingSpeechStart(long utteranceId) => AdvanceMonotonic(ref _settledSpeechStartUtteranceId, utteranceId);

    public long ResetAfterWakeupInterrupt(bool muteUntilWakeupReplay = false)
    {
        lock (_lock)
        {
            _directSession = null;
            _inSpeech = false;
            _currentSpeechStartedOnReplay = false;
            _currentSpeechDetectionSample = 0;
            ClearPendingOnsetRecoveryLocked();
            ClearDeferredLocked();
            _authorizedWakeupReplayEpoch = -1;
            _authorizedWakeupReplayThreadId = 0;
            _authorizedWakeupReplayUserId = null;
            _pendingWakeupFollowUpEpoch = -1;
            _pendingWakeupFollowUp = default;
            AdvanceMonotonic(ref _settledSpeechStartUtteranceId, _utteranceId);
            Interlocked.Increment(ref _speechAdmissionEpoch);
            long token = ++_nextWakeupReplayToken;
            Volatile.Write(ref _mutedUntilWakeupReplayToken, muteUntilWakeupReplay ? token : 0);
            return token;
        }
    }

    public bool ResetForCaptureDiscontinuity()
    {
        lock (_lock)
        {
            // A newer in-session wakeup interrupt is already muted and waiting for its queued replay;
            // do not unmute stale pre-wakeup frames or invalidate the pending wakeup replay token.
            if (_mutedUntilWakeupReplayToken != 0)
                return false;

            _directSession = null;
            _inSpeech = false;
            _currentSpeechStartedOnReplay = false;
            _currentSpeechDetectionSample = 0;
            ClearPendingOnsetRecoveryLocked();
            ClearDeferredLocked();
            _authorizedWakeupReplayEpoch = -1;
            _authorizedWakeupReplayThreadId = 0;
            _authorizedWakeupReplayUserId = null;
            _pendingWakeupFollowUpEpoch = -1;
            _pendingWakeupFollowUp = default;
            AdvanceMonotonic(ref _settledSpeechStartUtteranceId, _utteranceId);
            Interlocked.Increment(ref _speechAdmissionEpoch);
        }

        return Interlocked.Exchange(ref _captureDiscontinuityPending, 1) == 0;
    }

    public void ReleaseCaptureDiscontinuitySchedule() => Interlocked.Exchange(ref _captureDiscontinuityPending, 0);

    private void EnqueueDeferredLocked(in DeferredSpeakingSegment item)
    {
        int tail = (_deferredHead + _deferredCount) % DeferredSpeakingSegmentCapacity;
        _deferredSegments[tail] = item;
        _deferredCount++;
    }

    private bool TryPeekDeferredLocked(out DeferredSpeakingSegment head)
    {
        if (_deferredCount == 0)
        {
            head = default;
            return false;
        }

        head = _deferredSegments[_deferredHead];
        return true;
    }

    private void DequeueDeferredLocked()
    {
        _deferredHead = (_deferredHead + 1) % DeferredSpeakingSegmentCapacity;
        _deferredCount--;
        if (_deferredCount == 0)
            _deferredHead = 0;
    }

    private void ClearDeferredLocked()
    {
        _deferredHead = 0;
        _deferredCount = 0;
    }

    private void ClearPendingOnsetRecoveryLocked()
    {
        _pendingOnsetRecoveryUtteranceId = 0;
        _pendingOnsetRecoveryOriginalStart = 0;
        _pendingOnsetRecoveryStart = 0;
    }

    private void ReportRecognitionOverflow(RecognitionSession session)
    {
        string reason = session.IsAcceptedByControl ? "asr-feed-queue-overflow" : "asr-pending-queue-overflow";
        _mailbox.TryTerminate(new AssistantFailure("VBX-CTRL-020", "capacity", "recognition-audio-data-plane", reason));
    }

    private void MarkPendingSpeechStart(long utteranceId) => AdvanceMonotonic(ref _pendingSpeechStartUtteranceId, utteranceId);

    private static void AdvanceMonotonic(ref long target, long value)
    {
        long observed = Volatile.Read(ref target);
        while (observed < value)
        {
            long replaced = Interlocked.CompareExchange(ref target, value, observed);
            if (replaced == observed)
                return;
            observed = replaced;
        }
    }

    private readonly record struct DeferredSpeakingSegment(long AdmissionEpoch, long UtteranceId, AudioSegment Segment);
}
