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
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.WakeupService;
using VoiceBox.Core.Services.WakeupService.Models;

namespace VoiceBox.Assistant.Modules.Wakeup.Controllers;

/// <summary>
/// Wake-word session gate. Coordinates <see cref="WakeupModeState"/>, <see cref="WakeupPreRollTimeline"/>,
/// <see cref="SpeakerCandidateSession"/>, and <see cref="WakeupDetectorAdapter"/> behind one state lock,
/// so a mode change plus its pre-roll re-anchoring is a single atomic step. Speaker authorization is
/// evaluated against the same capture interval reported by KWS; it never appends a second copy of audio.
/// </summary>
internal sealed class WakeupSessionGate : IDisposable
{
    private readonly WakeupModeState _modeState;
    private readonly WakeupPreRollTimeline _timeline;
    private readonly SpeakerCandidateSession? _speakerSession;
    private readonly WakeupDetectorAdapter _detector;
    private readonly TimeSpan _idleTimeout;
    private readonly int _sampleRate;
    private readonly int _channels;
    private readonly int _wakeupStrongScoreMargin;
    private readonly int _postTriggerEvidenceSamples;
    private readonly ILogger _logger;
    private readonly object _lock = new();

    private WakeupEventArgs? _pendingWakeup;
    // Capture position at which the pending candidate was last evaluated and found Waiting. The
    // gate consults the authorization up to three times per frame (before append, after append,
    // after the detector feed); the same position is never evaluated twice.
    private long _waitingEvaluatedCaptureEnd = -1;
    private long _detectorEpoch;
    private bool _started;
    private bool _disposed;

    public WakeupSessionGate(
        IWakeupService wakeup,
        int preRollSamples,
        TimeSpan idleTimeout,
        int sampleRate,
        int channels,
        int replayLeadInMs,
        ISpeakerVerifier? speakerEvidence,
        TimeProvider? timeProvider = null,
        int wakeupStrongScoreMargin = 15,
        int postTriggerEvidenceSamples = 0,
        ILogger? logger = null)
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
        if (replayLeadInMs < 0)
            throw new ArgumentOutOfRangeException(nameof(replayLeadInMs));
        if (wakeupStrongScoreMargin is < 0 or > 100)
            throw new ArgumentOutOfRangeException(nameof(wakeupStrongScoreMargin));
        if (postTriggerEvidenceSamples < 0)
            throw new ArgumentOutOfRangeException(nameof(postTriggerEvidenceSamples));

        TimeProvider clock = timeProvider ?? TimeProvider.System;
        _idleTimeout = idleTimeout;
        _sampleRate = sampleRate;
        _channels = channels;
        _wakeupStrongScoreMargin = wakeupStrongScoreMargin;
        _postTriggerEvidenceSamples = postTriggerEvidenceSamples;
        _logger = logger ?? NullLogger<WakeupSessionGate>.Instance;
        _modeState = new WakeupModeState(clock);
        _timeline = new WakeupPreRollTimeline(preRollSamples, sampleRate, channels, replayLeadInMs);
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
        ILogger logger)
    {
        ArgumentNullException.ThrowIfNull(wakeup);
        ArgumentNullException.ThrowIfNull(audioFormat);
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(timeProvider);
        ArgumentNullException.ThrowIfNull(logger);
        int preRollSamples = options.Wakeup.PreRollMs <= 0
            ? 0
            : audioFormat.SamplesFromMillisecondsToInt32(options.Wakeup.PreRollMs, audioFormat.WakeupSampleRate, audioFormat.WakeupChannels);
        return new WakeupSessionGate(
            wakeup,
            preRollSamples,
            options.Conversation.ContinuousConversationIdleTimeout,
            audioFormat.WakeupSampleRate,
            audioFormat.WakeupChannels,
            options.Wakeup.ReplayLeadInMs,
            speakerEvidence,
            timeProvider,
            options.Speaker.WakeupStrongScoreMargin,
            audioFormat.SamplesFromMillisecondsToInt32(options.Speaker.WakeupPostTriggerEvidenceMs, audioFormat.WakeupSampleRate, audioFormat.WakeupChannels),
            logger);
    }

    public AssistantWakeMode Mode
    {
        get { lock (_lock) return _modeState.Mode; }
    }

    public void Start()
    {
        long startEpoch;
        lock (_lock)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            _started = true;
            _modeState.ResetToWaitingForWakeWord();
            _pendingWakeup = null;
            _speakerSession?.Reset();
            _timeline.ResetOrigin();
            startEpoch = AdvanceDetectorEpochLocked(gateActive: true);
        }
        _detector.StartIfCurrent(startEpoch);
    }

    public void Stop()
    {
        long stopEpoch;
        lock (_lock)
        {
            _started = false;
            _pendingWakeup = null;
            _speakerSession?.Reset();
            _timeline.ResetOrigin();
            stopEpoch = AdvanceDetectorEpochLocked(gateActive: false);
        }
        _detector.StopIfCurrent(stopEpoch, requireGateState: false);
    }

    public WakeupAudioDecision OnAudio(in ProcessedCaptureFrame frame)
    {
        ReadOnlySpan<float> audio = frame.Audio.Span;
        if (audio.IsEmpty)
        {
            AssistantWakeMode mode = Mode;
            return new WakeupAudioDecision(WakeupAudioRoute.WakeDetectorOnly, null, null, WakeupTriggerKind.None, mode, mode, false);
        }
        if (frame.SampleRate != _sampleRate || frame.Channels != _channels || frame.SourceRange.Length != audio.Length)
            throw new InvalidOperationException("Wakeup audio does not match its capture timeline or configured format.");

        bool restartForDiscontinuity = false;
        long restartEpoch = 0;
        long completedBeforeEpoch = 0;
        bool feedWakeDetector = false;
        WakeupAudioRoute routeBeforeFeed = WakeupAudioRoute.WakeDetectorOnly;
        WakeupAudioDecision? completedBeforeFeed = null;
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
            else if (frame.HasDiscontinuity || frame.SourceRange.StreamEpoch != _timeline.WakeDetectorStreamEpoch)
            {
                _pendingWakeup = null;
                _speakerSession?.Reset();
                _timeline.ClearForDiscontinuity(in sourceRange);
                restartForDiscontinuity = true;
                restartEpoch = AdvanceDetectorEpochLocked(gateActive: true);
            }

            // A wake event raised by the previous KWS feed is evaluated before the
            // current block enters the bounded pre-roll. This preserves the entire
            // already-buffered wake word plus the current trailing block for replay.
            WakeupAudioDecision? beforeAppend = TryConsumeWakeupLocked(frame.SourceRange.EndSampleExclusive, audio);
            if (beforeAppend.HasValue)
            {
                completedBeforeFeed = TouchAcceptedWakeupLocked(beforeAppend.Value);
                completedBeforeEpoch = AdvanceDetectorEpochLocked(gateActive: true);
            }
            else
            {
                if (_modeState.IsListeningForWakeWordOrInSession)
                    _timeline.Append(audio, frame.SourceRange.EndSampleExclusive);

                WakeupAudioDecision? pending = TryConsumeWakeupLocked(frame.SourceRange.EndSampleExclusive);
                if (pending.HasValue)
                {
                    completedBeforeFeed = TouchAcceptedWakeupLocked(pending.Value);
                    completedBeforeEpoch = AdvanceDetectorEpochLocked(gateActive: true);
                }
                else
                {
                    feedWakeDetector = _pendingWakeup is null && _modeState.IsListeningForWakeWordOrInSession;
                    routeBeforeFeed = _modeState.Mode == AssistantWakeMode.ContinuousConversation ? WakeupAudioRoute.Conversation : WakeupAudioRoute.WakeDetectorOnly;
                }
            }
        }

        if (completedBeforeFeed.HasValue)
        {
            _detector.EnsureStartedFreshIfCurrent(completedBeforeEpoch);
            return completedBeforeFeed.Value;
        }
        if (restartForDiscontinuity)
            _detector.RestartIfCurrent(restartEpoch);
        if (feedWakeDetector)
            _detector.FeedIfActive(audio);

        WakeupAudioDecision? completedAfterFeed;
        WakeupAudioDecision noWakeupDecision;
        long completedAfterEpoch = 0;
        lock (_lock)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (!_started)
                return CreateStoppedDecisionLocked();
            completedAfterFeed = TryConsumeWakeupLocked(frame.SourceRange.EndSampleExclusive);
            if (completedAfterFeed.HasValue)
            {
                completedAfterFeed = TouchAcceptedWakeupLocked(completedAfterFeed.Value);
                completedAfterEpoch = AdvanceDetectorEpochLocked(gateActive: true);
            }

            WakeupAudioRoute route = _modeState.Mode == AssistantWakeMode.ContinuousConversation ? WakeupAudioRoute.Conversation : routeBeforeFeed;
            noWakeupDecision = new WakeupAudioDecision(route, null, null, WakeupTriggerKind.None, _modeState.Mode, _modeState.Mode, false);
        }

        if (!completedAfterFeed.HasValue)
            return noWakeupDecision;

        _detector.EnsureStartedFreshIfCurrent(completedAfterEpoch);
        return completedAfterFeed.Value;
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
        _detector.RestartIfCurrent(restartEpoch);
        return decision;
    }

    public void MarkUserActivity()
    {
        lock (_lock)
            _modeState.TouchActivityIfInConversation();
    }

    private WakeupAudioDecision? TryConsumeWakeupLocked(long captureEndSample, ReadOnlySpan<float> trailingAudio = default)
    {
        if (_pendingWakeup is null)
            return null;
        if (_waitingEvaluatedCaptureEnd == captureEndSample)
            return null;

        WakeupEventArgs wakeup = _pendingWakeup;
        SpeakerVerificationStatus status = AuthorizePendingWakeupLocked(wakeup, captureEndSample, out SpeakerVerificationResult evidence);
        if (status == SpeakerVerificationStatus.Pending)
        {
            _waitingEvaluatedCaptureEnd = captureEndSample;
            return null;
        }

        _waitingEvaluatedCaptureEnd = -1;
        if (status != SpeakerVerificationStatus.Match)
        {
            _logger.LogDebug(
                "唤醒词命中但未通过声纹门控: keyword={Keyword}, score={Score}, threshold={Threshold}, "
                + "speakerStatus={SpeakerStatus}, speakerReason={SpeakerReason}, observed={Observed}, matched={Matched}/{Required}, "
                + "invalid={Invalid}, missing={Missing}, mode={Mode}.",
                wakeup.Keyword,
                wakeup.Score,
                wakeup.Threshold,
                status,
                evidence.Reason,
                evidence.ObservedWindows,
                evidence.MatchedWindows,
                evidence.RequiredMatches,
                evidence.InvalidWindows,
                evidence.MissingWindows,
                _modeState.Mode);
            return RejectPendingWakeupLocked(captureEndSample);
        }

        _logger.LogDebug(
            "唤醒词命中并通过唤醒门: keyword={Keyword}, score={Score}, threshold={Threshold}, speakerAuthorization={SpeakerAuthorization}, mode={Mode}.",
            wakeup.Keyword,
            wakeup.Score,
            wakeup.Threshold,
            _speakerSession is null ? "disabled" : "authorized",
            _modeState.Mode);
        _pendingWakeup = null;
        _speakerSession?.Reset();
        AssistantWakeMode oldMode = _modeState.EnterConversation();
        WakeupTriggerKind triggerKind = oldMode == AssistantWakeMode.WaitingForWakeWord ? WakeupTriggerKind.InitialWakeup : WakeupTriggerKind.InSessionWakeup;
        float[] replayAudio = _timeline.TakeReplayAudio(trailingAudio, wakeup, triggerKind);
        _timeline.AnchorAt(captureEndSample);

        return new WakeupAudioDecision(WakeupAudioRoute.Conversation, replayAudio, wakeup, triggerKind, oldMode, _modeState.Mode, oldMode != _modeState.Mode);
    }

    private SpeakerVerificationStatus AuthorizePendingWakeupLocked(WakeupEventArgs wakeup, long captureEndSample, out SpeakerVerificationResult evidence)
    {
        evidence = default;
        if (_speakerSession is null)
            return SpeakerVerificationStatus.Match;

        long wakeStartSample;
        long wakeEndSample;
        long requiredEnd;
        try
        {
            wakeStartSample = _timeline.ComputeWakeStartCaptureSample(wakeup);
            if (wakeStartSample < _timeline.WakeDetectorStartCaptureSample)
                return SpeakerVerificationStatus.Unavailable;
            wakeEndSample = _timeline.ComputeWakeEndCaptureSample(wakeStartSample, wakeup);
            requiredEnd = checked(wakeEndSample + _postTriggerEvidenceSamples);
        }
        catch (OverflowException)
        {
            return SpeakerVerificationStatus.Unavailable;
        }

        // A detector that reports no keyword extent, with no post-trigger context configured, still
        // has to yield a candidate: the audio available now is its evidence.
        if (requiredEnd <= wakeStartSample)
            requiredEnd = captureEndSample;
        long candidateStart = _timeline.ComputeCandidateStartCaptureSample(wakeStartSample);
        long candidateEnd = Math.Min(captureEndSample, requiredEnd);
        if (candidateEnd <= candidateStart)
            return SpeakerVerificationStatus.Unavailable;

        bool inputComplete = captureEndSample >= requiredEnd;
        // A zero-duration KWS estimate carries no focus; windows then anchor on the candidate start.
        long focusEnd = Math.Min(wakeEndSample, captureEndSample);
        bool hasFocus = focusEnd > wakeStartSample;
        var anchor = new SpeakerCandidateAnchor(
            SpeakerVerificationPurpose.Wakeup,
            _timeline.WakeDetectorStreamEpoch,
            candidateStart,
            candidateEnd,
            InputComplete: inputComplete,
            FocusStartSample: hasFocus ? wakeStartSample : 0,
            FocusEndSampleExclusive: hasFocus ? focusEnd : 0,
            StrongUpstreamEvidence: (long)wakeup.Score - wakeup.Threshold >= _wakeupStrongScoreMargin);
        long generation = _speakerSession.UpsertAnchored(in anchor);
        if (!_speakerSession.TryEvaluate(generation, out SpeakerCandidateEvaluation evaluation, enforceCompleteBudget: true))
            return SpeakerVerificationStatus.Unavailable;

        evidence = evaluation.Result;
        return evaluation.Result.Status;
    }

    private WakeupAudioDecision RejectPendingWakeupLocked(long captureEndSample)
    {
        AssistantWakeMode mode = _modeState.Mode;
        _pendingWakeup = null;
        _speakerSession?.Reset();
        _timeline.Clear();
        _timeline.AnchorAt(captureEndSample);
        WakeupAudioRoute route = mode == AssistantWakeMode.ContinuousConversation ? WakeupAudioRoute.Conversation : WakeupAudioRoute.WakeDetectorOnly;
        return new WakeupAudioDecision(route, null, null, WakeupTriggerKind.None, mode, mode, false);
    }

    private void ResetWakeDetectorStateLocked()
    {
        _pendingWakeup = null;
        _speakerSession?.Reset();
        _timeline.ResetOrigin();
    }

    private WakeupAudioDecision TouchAcceptedWakeupLocked(WakeupAudioDecision decision)
    {
        if (decision.Wakeup != null)
            _modeState.TouchActivity();
        return decision;
    }

    private WakeupAudioDecision CreateStoppedDecisionLocked()
        => new(WakeupAudioRoute.WakeDetectorOnly, null, null, WakeupTriggerKind.None, _modeState.Mode, _modeState.Mode, false);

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
            if (_disposed || !_started || _timeline.OriginPending || !_modeState.IsListeningForWakeWordOrInSession || _pendingWakeup != null)
                return;

            _pendingWakeup = e;
            _waitingEvaluatedCaptureEnd = -1;
            _speakerSession?.Reset();
            stopEpoch = AdvanceDetectorEpochLocked(gateActive: true);
            mode = _modeState.Mode;
        }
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
            _speakerSession?.Reset();
            stopEpoch = AdvanceDetectorEpochLocked(gateActive: false);
        }
        _detector.Unsubscribe(OnWakeup);
        if (wasStarted)
            _detector.StopIfCurrent(stopEpoch, requireGateState: false);
        _detector.Dispose();
    }
}
