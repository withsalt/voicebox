using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.Speaker.Contracts;
using VoiceBox.Assistant.Modules.Speaker.Controllers;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Wakeup.Adapters;
using VoiceBox.Assistant.Modules.Wakeup.Models;
using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.WakeupService;
using VoiceBox.Core.Services.WakeupService.Models;

namespace VoiceBox.Assistant.Modules.Wakeup.Controllers;

/// <summary>
/// Wake-word session gate. Coordinates <see cref="WakeupModeState"/>, <see cref="WakeupPreRollTimeline"/>,
/// <see cref="SpeakerCandidateSession"/>, and <see cref="WakeupDetectorAdapter"/> behind one state lock,
/// so a mode change plus its pre-roll re-anchoring is a single atomic step. Emits pure
/// <see cref="AudioSegment"/> replay coordinates against <c>AudioBuffer.Processed</c> without copying PCM.
/// </summary>
internal sealed class WakeupSessionGate : IDisposable
{
    public const int DefaultSpeakerLeadInMs = 400;
    // 60ms clears trailing wake-word decay on FireRedVAD while preserving short 1-char one-shot commands;
    // WakeupOnsetRecovery recovers any clipped onset back across the guard when speech is already active here.
    public const int DefaultPostWakeTailGuardMs = 60;
    // Includes post-wake tail guard (60ms) + FireRedVAD confirmation delay (~110ms) + natural follow-up pause (~530ms).
    public const int DefaultFollowUpWindowMs = 700;
    // Includes post-wake tail guard (60ms) + FireRedVAD confirmation delay (~110ms) + brief pause (~330ms) for short commands.
    public const int DefaultSeamlessAuthWindowMs = 500;
    public const int DefaultStrongScoreMargin = 15;
    public const int DefaultPostTriggerEvidenceMs = 300;

    private readonly WakeupModeState _modeState;
    private readonly WakeupPreRollTimeline _timeline;
    private readonly SpeakerCandidateSession? _speakerSession;
    private readonly WakeupDetectorAdapter _detector;
    private readonly TimeSpan _idleTimeout;
    private readonly int _sampleRate;
    private readonly int _channels;
    private readonly int _wakeupStrongScoreMargin;
    private readonly int _postTriggerEvidenceSamples;
    private readonly long _followUpWindowSamples;
    private readonly long _seamlessAuthWindowSamples;
    private readonly Action<SpeakerVerificationResult>? _onSpeakerRejected;
    private readonly ILogger _logger;
    private readonly object _lock = new();

    private WakeupEventArgs? _pendingWakeup;
    // Capture position at which the pending candidate was last evaluated and found Waiting. The
    // gate consults the authorization up to three times per frame (before advance, after advance,
    // after the detector feed); the same position is never evaluated twice.
    private long _waitingEvaluatedCaptureEnd = -1;
    private long _detectorEpoch;
    private long _acceptedWakeupGeneration;
    private bool _started;
    private bool _disposed;

    public WakeupSessionGate(
        IWakeupService wakeup,
        int preRollSamples,
        TimeSpan idleTimeout,
        int sampleRate,
        int channels,
        int speakerLeadInMs,
        ISpeakerVerifier? speakerEvidence,
        TimeProvider? timeProvider = null,
        int wakeupStrongScoreMargin = DefaultStrongScoreMargin,
        int postTriggerEvidenceSamples = 0,
        ILogger? logger = null,
        Action<SpeakerVerificationResult>? onSpeakerRejected = null,
        int postWakeTailGuardMs = DefaultPostWakeTailGuardMs,
        int followUpWindowMs = DefaultFollowUpWindowMs,
        int seamlessAuthWindowMs = DefaultSeamlessAuthWindowMs)
    {
        ArgumentNullException.ThrowIfNull(wakeup);
        if (preRollSamples < 0)
            throw new ArgumentOutOfRangeException(nameof(preRollSamples));
        if (idleTimeout < TimeSpan.Zero)
            throw new ArgumentOutOfRangeException(nameof(idleTimeout));
        if (sampleRate <= 0)
            throw new ArgumentOutOfRangeException(nameof(sampleRate));
        if (channels <= 0)
            throw new ArgumentOutOfRangeException(nameof(channels));
        if (speakerLeadInMs < 0)
            throw new ArgumentOutOfRangeException(nameof(speakerLeadInMs));
        if (wakeupStrongScoreMargin is < 0 or > 100)
            throw new ArgumentOutOfRangeException(nameof(wakeupStrongScoreMargin));
        if (postTriggerEvidenceSamples < 0)
            throw new ArgumentOutOfRangeException(nameof(postTriggerEvidenceSamples));
        if (postWakeTailGuardMs < 0)
            throw new ArgumentOutOfRangeException(nameof(postWakeTailGuardMs));
        if (followUpWindowMs < 0)
            throw new ArgumentOutOfRangeException(nameof(followUpWindowMs));
        if (seamlessAuthWindowMs < 0)
            throw new ArgumentOutOfRangeException(nameof(seamlessAuthWindowMs));

        TimeProvider clock = timeProvider ?? TimeProvider.System;
        _idleTimeout = idleTimeout;
        _sampleRate = sampleRate;
        _channels = channels;
        _wakeupStrongScoreMargin = wakeupStrongScoreMargin;
        _postTriggerEvidenceSamples = postTriggerEvidenceSamples;
        _followUpWindowSamples = (long)followUpWindowMs * sampleRate * channels / 1000;
        _seamlessAuthWindowSamples = (long)seamlessAuthWindowMs * sampleRate * channels / 1000;
        _onSpeakerRejected = onSpeakerRejected;
        _logger = logger ?? NullLogger<WakeupSessionGate>.Instance;
        _modeState = new WakeupModeState(clock);
        _timeline = new WakeupPreRollTimeline(preRollSamples, sampleRate, channels, speakerLeadInMs, postWakeTailGuardMs);
        _speakerSession = speakerEvidence is null ? null : new SpeakerCandidateSession(speakerEvidence, clock);
        _detector = new WakeupDetectorAdapter(wakeup);
        _detector.Subscribe(OnWakeup);
    }

    public static WakeupSessionGate Create(
        IWakeupService wakeup,
        AssistantAudioFormat audioFormat,
        VoiceAssistantOptions options,
        ISpeakerVerifier? speakerEvidence,
        TimeProvider timeProvider,
        ILogger logger,
        Action<SpeakerVerificationResult>? onSpeakerRejected = null)
    {
        ArgumentNullException.ThrowIfNull(wakeup);
        ArgumentNullException.ThrowIfNull(audioFormat);
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(timeProvider);
        ArgumentNullException.ThrowIfNull(logger);
        int wakeupPreRollMs = checked((int)Math.Round(options.Wakeup.PreRoll.TotalMilliseconds));
        int preRollSamples = wakeupPreRollMs <= 0
            ? 0
            : audioFormat.SamplesFromMillisecondsToInt32(wakeupPreRollMs, audioFormat.WakeupSampleRate, audioFormat.WakeupChannels);
        return new WakeupSessionGate(
            wakeup,
            preRollSamples,
            options.Wakeup.IdleTimeout,
            audioFormat.WakeupSampleRate,
            audioFormat.WakeupChannels,
            DefaultSpeakerLeadInMs,
            speakerEvidence,
            timeProvider,
            DefaultStrongScoreMargin,
            audioFormat.SamplesFromMillisecondsToInt32(DefaultPostTriggerEvidenceMs, audioFormat.WakeupSampleRate, audioFormat.WakeupChannels),
            logger,
            onSpeakerRejected);
    }

    public AssistantWakeMode Mode
    {
        get { lock (_lock) return _modeState.Mode; }
    }

    public long FollowUpWindowSamples => _followUpWindowSamples;

    public long SeamlessAuthWindowSamples => _seamlessAuthWindowSamples;

    public void Start()
    {
        long startEpoch;
        lock (_lock)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            _started = true;
            _modeState.ResetToWaitingForWakeWord();
            _pendingWakeup = null;
            _timeline.ResetOrigin();
            startEpoch = AdvanceDetectorEpochLocked(gateActive: true);
        }
        _speakerSession?.Reset();
        _detector.StartIfCurrent(startEpoch);
    }

    public void Stop()
    {
        long stopEpoch;
        lock (_lock)
        {
            _started = false;
            _pendingWakeup = null;
            _timeline.ResetOrigin();
            stopEpoch = AdvanceDetectorEpochLocked(gateActive: false);
        }
        _speakerSession?.Reset();
        _detector.StopIfCurrent(stopEpoch, requireGateState: false);
    }

    public WakeupAudioDecision OnAudio(in ProcessedCaptureFrame frame)
    {
        ReadOnlySpan<float> audio = frame.Audio.Span;
        if (audio.IsEmpty)
        {
            AssistantWakeMode mode = Mode;
            return new WakeupAudioDecision(
                WakeupAudioRoute.WakeDetectorOnly,
                AudioSegment.Empty,
                AudioSegment.Empty,
                null,
                WakeupTriggerKind.None,
                mode,
                mode,
                false);
        }
        if (frame.SampleRate != _sampleRate || frame.Channels != _channels || !frame.SourceRange.IsValid || frame.SourceRange.Length != audio.Length)
            throw new InvalidOperationException("Wakeup audio does not match its capture timeline or configured format.");

        bool restartForDiscontinuity = false;
        long restartEpoch = 0;
        CaptureRange sourceRange = frame.SourceRange;
        lock (_lock)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (!_started)
                return CreateStoppedDecisionLocked();

            if (_timeline.OriginPending)
            {
                _timeline.SetOrigin(in sourceRange);
            }
            else if (frame.HasDiscontinuity
                || sourceRange.StreamEpoch != _timeline.WakeDetectorStreamEpoch
                || sourceRange.StartSample != _timeline.ExpectedNextSample)
            {
                _pendingWakeup = null;
                _timeline.ClearForDiscontinuity(in sourceRange);
                restartForDiscontinuity = true;
                restartEpoch = AdvanceDetectorEpochLocked(gateActive: true);
            }
        }

        if (restartForDiscontinuity)
            _speakerSession?.Reset();

        // A wake event raised by the previous KWS feed is evaluated before the current block advances
        // the bounded pre-roll floor, preserving the full pre-roll prior to this frame plus this trailing frame.
        if (TryConsumePendingWakeup(
            sourceRange.StartSample,
            sourceRange.EndSampleExclusive,
            out WakeupAudioDecision beforeDecision,
            out long beforeEpoch,
            out bool stoppedBefore))
        {
            if (stoppedBefore)
                return beforeDecision;
            _detector.EnsureStartedFreshIfCurrent(beforeEpoch);
            return beforeDecision;
        }

        bool feedWakeDetector;
        long feedEpoch;
        lock (_lock)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (!_started)
                return CreateStoppedDecisionLocked();

            if (_timeline.OriginPending)
            {
                // A concurrent mode transition (e.g. ReturnToWakeWord / idle timeout) reset the
                // detector and timeline origin while this frame was outside _lock. Drop this frame
                // from the restarted detector so the next frame establishes detector sample 0 and
                // the timeline origin together without a one-frame offset.
                WakeupAudioRoute resetRoute = _modeState.Mode == AssistantWakeMode.ContinuousConversation
                    ? WakeupAudioRoute.Conversation
                    : WakeupAudioRoute.WakeDetectorOnly;
                return new WakeupAudioDecision(
                    resetRoute,
                    AudioSegment.Empty,
                    AudioSegment.Empty,
                    null,
                    WakeupTriggerKind.None,
                    _modeState.Mode,
                    _modeState.Mode,
                    false);
            }

            if (_modeState.IsListeningForWakeWordOrInSession)
                _timeline.AdvancePreRollFloor(sourceRange.EndSampleExclusive);
            _timeline.AdvanceObservedEnd(sourceRange.EndSampleExclusive);

            feedWakeDetector = _pendingWakeup is null && _modeState.IsListeningForWakeWordOrInSession;
            feedEpoch = _detectorEpoch;
        }

        if (TryConsumePendingWakeup(
            sourceRange.EndSampleExclusive,
            sourceRange.EndSampleExclusive,
            out WakeupAudioDecision pendingDecision,
            out long pendingEpoch,
            out bool stoppedPending))
        {
            if (stoppedPending)
                return pendingDecision;
            _detector.EnsureStartedFreshIfCurrent(pendingEpoch);
            return pendingDecision;
        }

        if (restartForDiscontinuity)
            _detector.RestartIfCurrent(restartEpoch);
        if (feedWakeDetector)
            _detector.FeedIfActive(audio, feedEpoch);

        if (TryConsumePendingWakeup(
            sourceRange.EndSampleExclusive,
            sourceRange.EndSampleExclusive,
            out WakeupAudioDecision afterDecision,
            out long afterEpoch,
            out bool stoppedAfter))
        {
            if (stoppedAfter)
                return afterDecision;
            _detector.EnsureStartedFreshIfCurrent(afterEpoch);
            return afterDecision;
        }

        lock (_lock)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (!_started)
                return CreateStoppedDecisionLocked();

            WakeupAudioRoute route = _modeState.Mode == AssistantWakeMode.ContinuousConversation
                ? WakeupAudioRoute.Conversation
                : WakeupAudioRoute.WakeDetectorOnly;
            return new WakeupAudioDecision(
                route,
                AudioSegment.Empty,
                AudioSegment.Empty,
                null,
                WakeupTriggerKind.None,
                _modeState.Mode,
                _modeState.Mode,
                false);
        }
    }

    public WakeupTimeoutDecision CheckIdleTimeout()
    {
        if (_idleTimeout == TimeSpan.Zero || !_modeState.CouldIdleTimeoutBeElapsed(_idleTimeout))
            return default;

        WakeupTimeoutDecision decision;
        long restartEpoch;
        lock (_lock)
        {
            if (!_modeState.IsIdleTimeoutElapsed(_idleTimeout))
                return default;

            if (!_modeState.TryLeaveConversation(out AssistantWakeMode old))
                return default;
            ResetWakeDetectorStateLocked();
            restartEpoch = AdvanceDetectorEpochLocked(gateActive: true);
            decision = new WakeupTimeoutDecision(old, _modeState.Mode, true);
        }
        _speakerSession?.Reset();
        _detector.RestartIfCurrent(restartEpoch);
        return decision;
    }

    public WakeupTimeoutDecision ReturnToWakeWord()
    {
        WakeupTimeoutDecision decision;
        long restartEpoch;
        lock (_lock)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (!_modeState.TryLeaveConversation(out AssistantWakeMode old))
                return default;

            ResetWakeDetectorStateLocked();
            restartEpoch = AdvanceDetectorEpochLocked(gateActive: true);
            decision = new WakeupTimeoutDecision(old, _modeState.Mode, true);
        }
        _speakerSession?.Reset();
        _detector.RestartIfCurrent(restartEpoch);
        return decision;
    }

    public void MarkUserActivity()
    {
        lock (_lock)
            _modeState.TouchActivityIfInConversation();
    }

    private bool TryConsumePendingWakeup(
        long preRollReferenceEndSample,
        long captureEndSample,
        out WakeupAudioDecision decision,
        out long completedEpoch,
        out bool stopped)
    {
        decision = default;
        completedEpoch = 0;
        stopped = false;

        WakeupEventArgs? wakeup;
        bool hasSpeakerAnchor = false;
        SpeakerCandidateSession.Anchor anchor = default;
        SpeakerVerificationStatus precomputedStatus = SpeakerVerificationStatus.Match;
        SpeakerVerificationResult evidence = default;

        lock (_lock)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (!_started)
            {
                decision = CreateStoppedDecisionLocked();
                stopped = true;
                return true;
            }

            if (_pendingWakeup is null || _waitingEvaluatedCaptureEnd == captureEndSample)
                return false;

            wakeup = _pendingWakeup;
            if (_speakerSession is not null)
            {
                if (TryBuildSpeakerAnchorLocked(wakeup, captureEndSample, out anchor))
                    hasSpeakerAnchor = true;
                else
                    precomputedStatus = SpeakerVerificationStatus.Unavailable;
            }
        }

        // Evaluate speaker verification strictly outside _lock to avoid nesting WakeupSessionGate._lock
        // over SpeakerCandidateSession._evaluationGate / _lock and SpeakerVerifier timeline/cache locks.
        SpeakerVerificationStatus status = precomputedStatus;
        if (hasSpeakerAnchor && _speakerSession is not null)
        {
            long generation = _speakerSession.UpsertAnchored(in anchor);
            if (_speakerSession.TryEvaluate(generation, out SpeakerCandidateSession.Evaluation evaluation, enforceCompleteBudget: true))
            {
                evidence = evaluation.Result;
                status = evaluation.Result.Status;
            }
            else
            {
                status = SpeakerVerificationStatus.Unavailable;
            }
        }

        bool resetSpeaker = false;
        bool speakerRejected = false;
        lock (_lock)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (!_started)
            {
                decision = CreateStoppedDecisionLocked();
                stopped = true;
                return true;
            }

            if (!ReferenceEquals(_pendingWakeup, wakeup))
                return false;

            if (status == SpeakerVerificationStatus.Pending)
            {
                _waitingEvaluatedCaptureEnd = captureEndSample;
                return false;
            }

            _waitingEvaluatedCaptureEnd = -1;
            if (status != SpeakerVerificationStatus.Match)
            {
                _logger.LogDebug(
                    "唤醒词命中但未通过声纹门控: keyword={Keyword}, score={Score}, threshold={Threshold}, "
                    + "speakerStatus={SpeakerStatus}, speakerReason={SpeakerReason}, observed={Observed}, matched={Matched}/{Required}, mode={Mode}.",
                    wakeup.Keyword,
                    wakeup.Score,
                    wakeup.Threshold,
                    status,
                    evidence.Reason,
                    evidence.ObservedWindows,
                    evidence.MatchedWindows,
                    evidence.RequiredMatches,
                    _modeState.Mode);
                decision = RejectPendingWakeupLocked(captureEndSample);
                resetSpeaker = true;
                speakerRejected = _speakerSession is not null;
            }
            else
            {
                _logger.LogDebug(
                    "唤醒词命中并通过唤醒门: keyword={Keyword}, score={Score}, threshold={Threshold}, " +
                    "speakerAuthorization={SpeakerAuthorization}, user={UserId}, mode={Mode}.",
                    wakeup.Keyword,
                    wakeup.Score,
                    wakeup.Threshold,
                    _speakerSession is null ? "disabled" : "authorized",
                    evidence.MatchedUserId ?? "default",
                    _modeState.Mode);
                AssistantWakeMode currentMode = _modeState.Mode;
                WakeupTriggerKind triggerKind = currentMode == AssistantWakeMode.WaitingForWakeWord
                    ? WakeupTriggerKind.InitialWakeup
                    : WakeupTriggerKind.InSessionWakeup;
                // Compute replay bounds before mutating mode/pending state so arithmetic failure leaves gate intact.
                AudioSegment replaySegment = _timeline.ComputeReplaySegment(preRollReferenceEndSample, captureEndSample, wakeup);
                long wakeEndSample = _timeline.ComputeClampedWakeEndCaptureSample(wakeup, captureEndSample);
                AudioSegment wakeAnchor = AudioSegment.AnchorAt(_timeline.WakeDetectorStreamEpoch, captureEndSample);
                long wakeupGeneration = ++_acceptedWakeupGeneration;

                _pendingWakeup = null;
                AssistantWakeMode oldMode = _modeState.EnterConversation();
                _timeline.AnchorAt(captureEndSample);
                decision = TouchAcceptedWakeupLocked(new WakeupAudioDecision(
                    WakeupAudioRoute.Conversation,
                    replaySegment,
                    wakeAnchor,
                    wakeup,
                    triggerKind,
                    oldMode,
                    _modeState.Mode,
                    oldMode != _modeState.Mode,
                    _speakerSession is null ? null : evidence.MatchedUserId,
                    wakeEndSample,
                    wakeupGeneration));
                resetSpeaker = true;
            }

            completedEpoch = AdvanceDetectorEpochLocked(gateActive: true);
        }

        if (resetSpeaker)
            _speakerSession?.Reset();
        if (speakerRejected)
            _onSpeakerRejected?.Invoke(evidence);
        return true;
    }

    private bool TryBuildSpeakerAnchorLocked(WakeupEventArgs wakeup, long captureEndSample, out SpeakerCandidateSession.Anchor anchor)
    {
        anchor = default;
        long wakeStartSample;
        long wakeEndSample;
        long requiredEnd;
        try
        {
            wakeStartSample = _timeline.ComputeWakeStartCaptureSample(wakeup);
            if (wakeStartSample < _timeline.WakeDetectorStartCaptureSample)
                return false;
            wakeEndSample = _timeline.ComputeWakeEndCaptureSample(wakeStartSample, wakeup);
            requiredEnd = checked(wakeEndSample + _postTriggerEvidenceSamples);
        }
        catch (OverflowException)
        {
            return false;
        }

        if (requiredEnd <= wakeStartSample)
            requiredEnd = captureEndSample;
        long candidateStart = _timeline.ComputeCandidateStartCaptureSample(wakeStartSample);
        long candidateEnd = Math.Min(captureEndSample, requiredEnd);
        if (candidateEnd <= candidateStart)
            return false;

        bool inputComplete = captureEndSample >= requiredEnd;
        long focusEnd = Math.Min(wakeEndSample, captureEndSample);
        bool hasFocus = focusEnd > wakeStartSample;
        anchor = new SpeakerCandidateSession.Anchor(
            SpeakerVerificationPurpose.Wakeup,
            _timeline.WakeDetectorStreamEpoch,
            candidateStart,
            candidateEnd,
            InputComplete: inputComplete,
            FocusStartSample: hasFocus ? wakeStartSample : 0,
            FocusEndSampleExclusive: hasFocus ? focusEnd : 0,
            StrongUpstreamEvidence: (long)wakeup.Score - wakeup.Threshold >= _wakeupStrongScoreMargin);
        return true;
    }

    private WakeupAudioDecision RejectPendingWakeupLocked(long captureEndSample)
    {
        AssistantWakeMode mode = _modeState.Mode;
        _pendingWakeup = null;
        _timeline.AnchorAt(captureEndSample);
        WakeupAudioRoute route = mode == AssistantWakeMode.ContinuousConversation ? WakeupAudioRoute.Conversation : WakeupAudioRoute.WakeDetectorOnly;
        return new WakeupAudioDecision(route, AudioSegment.Empty, AudioSegment.Empty, null, WakeupTriggerKind.None, mode, mode, false);
    }

    private void ResetWakeDetectorStateLocked()
    {
        _pendingWakeup = null;
        _timeline.ResetOrigin();
    }

    private WakeupAudioDecision TouchAcceptedWakeupLocked(WakeupAudioDecision decision)
    {
        if (decision.Wakeup is not null)
            _modeState.TouchActivity();
        return decision;
    }

    private WakeupAudioDecision CreateStoppedDecisionLocked()
        => new(
            WakeupAudioRoute.WakeDetectorOnly,
            AudioSegment.Empty,
            AudioSegment.Empty,
            null,
            WakeupTriggerKind.None,
            _modeState.Mode,
            _modeState.Mode,
            false);

    private long AdvanceDetectorEpochLocked(bool gateActive)
    {
        long epoch = ++_detectorEpoch;
        _detector.SetGateState(epoch, gateActive);
        return epoch;
    }

    private void OnWakeup(object? sender, WakeupEventArgs e)
    {
        long stopEpoch;
        AssistantWakeMode mode;
        lock (_lock)
        {
            if (_disposed || !_started || _timeline.OriginPending || !_modeState.IsListeningForWakeWordOrInSession || _pendingWakeup is not null)
                return;

            _pendingWakeup = e;
            _waitingEvaluatedCaptureEnd = -1;
            stopEpoch = AdvanceDetectorEpochLocked(gateActive: true);
            mode = _modeState.Mode;
        }
        _speakerSession?.Reset();
        _logger.LogDebug(
            "唤醒词命中: keyword={Keyword}, score={Score}, threshold={Threshold}, durationMs={DurationMs}, startTimeMs={StartTimeMs}, "
            + "mode={Mode}, speakerVerification={SpeakerVerification}.",
            e.Keyword,
            e.Score,
            e.Threshold,
            e.DurationMs,
            e.StartTimeMs,
            mode,
            _speakerSession is null ? "disabled" : "pending");
        _detector.StopIfCurrent(stopEpoch, requireGateState: true);
    }

    public void Dispose()
    {
        bool wasStarted;
        long stopEpoch;
        lock (_lock)
        {
            if (_disposed)
                return;
            wasStarted = _started;
            _disposed = true;
            _started = false;
            _pendingWakeup = null;
            stopEpoch = AdvanceDetectorEpochLocked(gateActive: false);
        }
        _speakerSession?.Reset();
        _detector.Unsubscribe(OnWakeup);
        if (wasStarted)
            _detector.StopIfCurrent(stopEpoch, requireGateState: false);
        _detector.Dispose();
    }
}
