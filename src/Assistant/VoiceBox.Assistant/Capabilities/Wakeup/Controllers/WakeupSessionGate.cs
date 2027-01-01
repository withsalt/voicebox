using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Capabilities.Wakeup.Adapters;
using VoiceBox.Assistant.Capabilities.Wakeup.Contracts;
using VoiceBox.Assistant.Capabilities.Wakeup.Models;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.CoreDomain.Context;
using VoiceBox.Assistant.CoreDomain.Contracts;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.WakeupService;
using VoiceBox.Core.Services.WakeupService.Models;

namespace VoiceBox.Assistant.Capabilities.Wakeup.Controllers;

/// <summary>
/// 唤醒词会话门控：在单一状态锁下原子协调模式切换、时间轴重锚与检测器代次；
/// 稳态无挂起唤醒热路径通过 <see cref="Volatile"/> 合并锁（8 锁 → 1~2 锁/帧），
/// 启停严格对齐 <see cref="AssistantWakeMode.Disabled"/>（根治 BUG-13），仅依赖中性 <see cref="ISpeakerCandidateSession"/>。
/// </summary>
internal sealed class WakeupSessionGate : IDisposable
{
    public const int DefaultSpeakerLeadInMs = 400;
    public const int DefaultPostWakeTailGuardMs = 60;
    public const int DefaultFollowUpWindowMs = 700;
    public const int DefaultSeamlessAuthWindowMs = 500;
    public const int DefaultStrongScoreMargin = 15;
    public const int DefaultPostTriggerEvidenceMs = 300;

    private readonly WakeupModeState _modeState;
    private readonly WakeupPreRollTimeline _timeline;
    private readonly ISpeakerCandidateSession? _speakerSession;
    private readonly WakeupDetectorAdapter _detector;
    private readonly TimeSpan _idleTimeout;
    private readonly int _sampleRate;
    private readonly int _channels;
    private readonly int _wakeupStrongScoreMargin;
    private readonly int _postTriggerEvidenceSamples;
    private readonly long _followUpWindowSamples;
    private readonly long _seamlessAuthWindowSamples;
    private readonly IWakeupGateObserver? _observer;
    private readonly ILogger _logger;
    private readonly Lock _lock = new();

    private WakeupEventArgs? _pendingWakeup;
    private bool _wakeupClaiming;
    private long _waitingEvaluatedCaptureEnd = -1;
    private long _pendingPreRollReferenceEndSample = -1;
    private long _detectorEpoch;
    private long _acceptedWakeupGeneration;
    private int _started;
    private int _disposed;

    public WakeupSessionGate(
        AssistantContext context,
        IWakeupService wakeup,
        int preRollSamples,
        TimeSpan idleTimeout,
        int speakerLeadInMs = DefaultSpeakerLeadInMs,
        ISpeakerCandidateSession? speakerSession = null,
        int wakeupStrongScoreMargin = DefaultStrongScoreMargin,
        int postTriggerEvidenceSamples = 0,
        ILogger? logger = null,
        IWakeupGateObserver? observer = null,
        int postWakeTailGuardMs = DefaultPostWakeTailGuardMs,
        int followUpWindowMs = DefaultFollowUpWindowMs,
        int seamlessAuthWindowMs = DefaultSeamlessAuthWindowMs)
    {
        ArgumentNullException.ThrowIfNull(context);
        ArgumentNullException.ThrowIfNull(wakeup);
        PcmFormat format = context.AudioFormat;
        ArgumentOutOfRangeException.ThrowIfNegative(preRollSamples);
        if (idleTimeout < TimeSpan.Zero)
            throw new ArgumentOutOfRangeException(nameof(idleTimeout));
        ArgumentOutOfRangeException.ThrowIfNegative(speakerLeadInMs);
        if (wakeupStrongScoreMargin is < 0 or > 100)
            throw new ArgumentOutOfRangeException(nameof(wakeupStrongScoreMargin));
        ArgumentOutOfRangeException.ThrowIfNegative(postTriggerEvidenceSamples);
        ArgumentOutOfRangeException.ThrowIfNegative(postWakeTailGuardMs);
        ArgumentOutOfRangeException.ThrowIfNegative(followUpWindowMs);
        ArgumentOutOfRangeException.ThrowIfNegative(seamlessAuthWindowMs);

        _idleTimeout = idleTimeout;
        _sampleRate = format.SampleRate;
        _channels = format.Channels;
        _wakeupStrongScoreMargin = wakeupStrongScoreMargin;
        _postTriggerEvidenceSamples = postTriggerEvidenceSamples;
        _followUpWindowSamples = (long)followUpWindowMs * _sampleRate * _channels / 1000;
        _seamlessAuthWindowSamples = (long)seamlessAuthWindowMs * _sampleRate * _channels / 1000;
        _observer = observer;
        _logger = logger ?? context.Loggers.CreateLogger<WakeupSessionGate>();
        _modeState = new WakeupModeState(context.Time);
        _timeline = new WakeupPreRollTimeline(preRollSamples, _sampleRate, _channels, speakerLeadInMs, postWakeTailGuardMs);
        _speakerSession = speakerSession;
        _detector = new WakeupDetectorAdapter(wakeup);
        _detector.Subscribe(OnWakeup);
    }

    public AssistantWakeMode Mode => _modeState.Mode;

    public long FollowUpWindowSamples => _followUpWindowSamples;

    public long SeamlessAuthWindowSamples => _seamlessAuthWindowSamples;

    public void Start()
    {
        long startEpoch;
        lock (_lock)
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            _modeState.ResetToWaitingForWakeWord();
            Volatile.Write(ref _started, 1);
            Volatile.Write(ref _pendingWakeup, null);
            _waitingEvaluatedCaptureEnd = -1;
            _pendingPreRollReferenceEndSample = -1;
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
            _modeState.ResetToDisabled();
            Volatile.Write(ref _started, 0);
            Volatile.Write(ref _pendingWakeup, null);
            _waitingEvaluatedCaptureEnd = -1;
            _pendingPreRollReferenceEndSample = -1;
            _timeline.ResetOrigin();
            stopEpoch = AdvanceDetectorEpochLocked(gateActive: false);
        }

        _speakerSession?.Reset();
        _detector.StopIfCurrent(stopEpoch, requireGateState: false);
    }

    public WakeupAudioDecision OnAudio(in ProcessedCaptureHeader header, ReadOnlySpan<float> audio)
    {
        if (audio.IsEmpty)
        {
            AssistantWakeMode mode = Mode;
            return CreateNoWakeDecision(WakeupAudioRoute.WakeDetectorOnly, mode);
        }

        if (header.SampleRate != _sampleRate
            || header.Channels != _channels
            || !header.SourceRange.IsValid
            || header.SourceRange.Length != audio.Length)
        {
            throw new InvalidOperationException("Wakeup audio does not match its capture timeline or configured format.");
        }

        CaptureRange sourceRange = header.SourceRange;

        // 稳态热路径（99.99% 无挂起唤醒帧）：单锁合并时间轴建锚/推进与检测器入队决策，将每帧锁次数从 8 降至 1~2 次。
        if (Volatile.Read(ref _pendingWakeup) is null)
            return OnAudioNoPendingFastPath(in sourceRange, header.HasDiscontinuity, audio);

        return OnAudioWithPendingSlowPath(in sourceRange, header.HasDiscontinuity, audio);
    }

    public WakeupTimeoutDecision CheckIdleTimeout()
    {
        if (_idleTimeout == TimeSpan.Zero || !_modeState.IsIdleTimeoutElapsed(_idleTimeout))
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
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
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

    public void Dispose()
    {
        bool wasStarted;
        long stopEpoch;
        lock (_lock)
        {
            if (Volatile.Read(ref _disposed) != 0)
                return;

            wasStarted = Volatile.Read(ref _started) != 0;
            _modeState.ResetToDisabled();
            Volatile.Write(ref _disposed, 1);
            Volatile.Write(ref _started, 0);
            Volatile.Write(ref _pendingWakeup, null);
            _waitingEvaluatedCaptureEnd = -1;
            _pendingPreRollReferenceEndSample = -1;
            stopEpoch = AdvanceDetectorEpochLocked(gateActive: false);
        }

        _speakerSession?.Reset();
        _detector.Unsubscribe(OnWakeup);
        if (wasStarted)
            _detector.StopIfCurrent(stopEpoch, requireGateState: false);
        _detector.Dispose();
    }

    private WakeupAudioDecision OnAudioNoPendingFastPath(in CaptureRange sourceRange, bool hasDiscontinuity, ReadOnlySpan<float> audio)
    {
        bool restartForDiscontinuity = false;
        long restartEpoch = 0;
        bool feedWakeDetector;
        long feedEpoch;

        lock (_lock)
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            if (Volatile.Read(ref _started) == 0)
                return CreateNoWakeDecision(WakeupAudioRoute.WakeDetectorOnly, _modeState.Mode);

            if (Volatile.Read(ref _pendingWakeup) is not null)
                goto PendingFallback;

            if (_timeline.OriginPending)
            {
                if (_detector.StartedEpoch != _detectorEpoch)
                {
                    AssistantWakeMode modePendingRestart = _modeState.Mode;
                    WakeupAudioRoute pendingRoute = modePendingRestart == AssistantWakeMode.ContinuousConversation
                        ? WakeupAudioRoute.Conversation
                        : WakeupAudioRoute.WakeDetectorOnly;
                    return CreateNoWakeDecision(pendingRoute, modePendingRestart);
                }

                _timeline.SetOrigin(in sourceRange);
            }
            else if (hasDiscontinuity
                || sourceRange.StreamEpoch != _timeline.WakeDetectorStreamEpoch
                || sourceRange.StartSample != _timeline.ExpectedNextSample)
            {
                Volatile.Write(ref _pendingWakeup, null);
                _waitingEvaluatedCaptureEnd = -1;
                _pendingPreRollReferenceEndSample = -1;
                _timeline.ClearForDiscontinuity(in sourceRange);
                restartForDiscontinuity = true;
                restartEpoch = AdvanceDetectorEpochLocked(gateActive: true);
            }

            if (_modeState.IsListeningForWakeWordOrInSession && !_wakeupClaiming && Volatile.Read(ref _pendingWakeup) is null)
                _timeline.AdvancePreRollFloor(sourceRange.EndSampleExclusive);
            _timeline.AdvanceObservedEnd(sourceRange.EndSampleExclusive);

            feedWakeDetector = !_wakeupClaiming && _modeState.IsListeningForWakeWordOrInSession;
            feedEpoch = _detectorEpoch;
        }

        if (restartForDiscontinuity)
        {
            _speakerSession?.Reset();
            _detector.RestartIfCurrent(restartEpoch);
        }

        if (feedWakeDetector)
            _detector.FeedIfActive(audio, feedEpoch);

        if (Volatile.Read(ref _pendingWakeup) is not null
            && TryConsumePendingWakeup(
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

        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (Volatile.Read(ref _started) == 0)
            return CreateNoWakeDecision(WakeupAudioRoute.WakeDetectorOnly, AssistantWakeMode.Disabled);

        AssistantWakeMode currentMode = _modeState.Mode;
        WakeupAudioRoute route = currentMode == AssistantWakeMode.ContinuousConversation ? WakeupAudioRoute.Conversation : WakeupAudioRoute.WakeDetectorOnly;
        return CreateNoWakeDecision(route, currentMode);

        PendingFallback:
        return OnAudioWithPendingSlowPath(in sourceRange, hasDiscontinuity, audio);
    }

    private WakeupAudioDecision OnAudioWithPendingSlowPath(in CaptureRange sourceRange, bool hasDiscontinuity, ReadOnlySpan<float> audio)
    {
        bool restartForDiscontinuity = false;
        long restartEpoch = 0;
        lock (_lock)
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            if (Volatile.Read(ref _started) == 0)
                return CreateNoWakeDecision(WakeupAudioRoute.WakeDetectorOnly, _modeState.Mode);

            if (_timeline.OriginPending)
            {
                if (_detector.StartedEpoch != _detectorEpoch)
                {
                    AssistantWakeMode modePendingRestart = _modeState.Mode;
                    WakeupAudioRoute pendingRoute = modePendingRestart == AssistantWakeMode.ContinuousConversation
                        ? WakeupAudioRoute.Conversation
                        : WakeupAudioRoute.WakeDetectorOnly;
                    return CreateNoWakeDecision(pendingRoute, modePendingRestart);
                }

                _timeline.SetOrigin(in sourceRange);
            }
            else if (hasDiscontinuity
                || sourceRange.StreamEpoch != _timeline.WakeDetectorStreamEpoch
                || sourceRange.StartSample != _timeline.ExpectedNextSample)
            {
                Volatile.Write(ref _pendingWakeup, null);
                _waitingEvaluatedCaptureEnd = -1;
                _pendingPreRollReferenceEndSample = -1;
                _timeline.ClearForDiscontinuity(in sourceRange);
                restartForDiscontinuity = true;
                restartEpoch = AdvanceDetectorEpochLocked(gateActive: true);
            }
        }

        if (restartForDiscontinuity)
            _speakerSession?.Reset();

        // 上一帧触发的挂起唤醒必须在推进 pre-roll 下限前先行评估，保留完整 pre-roll 与当前尾随帧。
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
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            if (Volatile.Read(ref _started) == 0)
                return CreateNoWakeDecision(WakeupAudioRoute.WakeDetectorOnly, _modeState.Mode);

            if (_timeline.OriginPending)
            {
                // 在锁外声纹评估期间发生并发模式切换（如 ReturnToWakeWord），放弃本帧喂入以保持下一帧与检测器样本 0 严格对齐。
                AssistantWakeMode mode = _modeState.Mode;
                WakeupAudioRoute resetRoute = mode == AssistantWakeMode.ContinuousConversation
                    ? WakeupAudioRoute.Conversation
                    : WakeupAudioRoute.WakeDetectorOnly;
                return CreateNoWakeDecision(resetRoute, mode);
            }

            if (_modeState.IsListeningForWakeWordOrInSession && !_wakeupClaiming && Volatile.Read(ref _pendingWakeup) is null)
                _timeline.AdvancePreRollFloor(sourceRange.EndSampleExclusive);
            _timeline.AdvanceObservedEnd(sourceRange.EndSampleExclusive);

            feedWakeDetector = !_wakeupClaiming && Volatile.Read(ref _pendingWakeup) is null && _modeState.IsListeningForWakeWordOrInSession;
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
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            if (Volatile.Read(ref _started) == 0)
                return CreateNoWakeDecision(WakeupAudioRoute.WakeDetectorOnly, _modeState.Mode);

            AssistantWakeMode mode = _modeState.Mode;
            WakeupAudioRoute route = mode == AssistantWakeMode.ContinuousConversation ? WakeupAudioRoute.Conversation : WakeupAudioRoute.WakeDetectorOnly;
            return CreateNoWakeDecision(route, mode);
        }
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
        SpeakerCandidateAnchor anchor = default;
        SpeakerVerificationStatus precomputedStatus = SpeakerVerificationStatus.Match;
        SpeakerVerificationResult evidence = default;

        lock (_lock)
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            if (Volatile.Read(ref _started) == 0)
            {
                decision = CreateNoWakeDecision(WakeupAudioRoute.WakeDetectorOnly, _modeState.Mode);
                stopped = true;
                return true;
            }

            WakeupEventArgs? current = Volatile.Read(ref _pendingWakeup);
            if (current is null || _waitingEvaluatedCaptureEnd == captureEndSample)
                return false;

            wakeup = current;
            if (_speakerSession is not null)
            {
                if (TryBuildSpeakerAnchorLocked(wakeup, captureEndSample, out anchor))
                    hasSpeakerAnchor = true;
                else
                {
                    precomputedStatus = SpeakerVerificationStatus.Unavailable;
                    evidence = new SpeakerVerificationResult(
                        SpeakerVerificationStatus.Unavailable,
                        Score: 0f,
                        Threshold: 0f,
                        StreamEpoch: _timeline.WakeDetectorStreamEpoch,
                        EvidenceStartSample: 0,
                        EvidenceEndSampleExclusive: 0,
                        Reason: SpeakerVerificationReason.NotReady,
                        ObservedWindows: 0,
                        MatchedWindows: 0,
                        RequiredMatches: 0);
                }
            }
        }

        // 严格在锁外执行声纹评估，避免与 SpeakerCandidateSession 内部锁嵌套。
        SpeakerVerificationStatus status = precomputedStatus;
        if (hasSpeakerAnchor && _speakerSession is not null)
        {
            long generation = _speakerSession.UpsertAnchored(in anchor);
            if (_speakerSession.TryEvaluate(generation, out SpeakerCandidateEvaluation evaluation, enforceCompleteBudget: true))
            {
                evidence = evaluation.Result;
                status = evaluation.Result.Status;
            }
            else
            {
                status = SpeakerVerificationStatus.Unavailable;
                evidence = new SpeakerVerificationResult(
                    SpeakerVerificationStatus.Unavailable,
                    Score: 0f,
                    Threshold: 0f,
                    StreamEpoch: anchor.StreamEpoch,
                    EvidenceStartSample: anchor.StartSample,
                    EvidenceEndSampleExclusive: anchor.EndSampleExclusive,
                    Reason: SpeakerVerificationReason.NotReady,
                    ObservedWindows: 0,
                    MatchedWindows: 0,
                    RequiredMatches: 0);
            }
        }

        bool resetSpeaker = false;
        bool speakerRejected = false;
        bool acceptedWakeup = false;
        AssistantWakeMode modeAtOutcome = default;
        lock (_lock)
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            if (Volatile.Read(ref _started) == 0)
            {
                decision = CreateNoWakeDecision(WakeupAudioRoute.WakeDetectorOnly, _modeState.Mode);
                stopped = true;
                return true;
            }

            if (!ReferenceEquals(Volatile.Read(ref _pendingWakeup), wakeup))
                return false;

            if (status == SpeakerVerificationStatus.Pending)
            {
                _waitingEvaluatedCaptureEnd = captureEndSample;
                return false;
            }

            _waitingEvaluatedCaptureEnd = -1;
            modeAtOutcome = _modeState.Mode;
            bool authorizedIdentity = _speakerSession is null
                || (status == SpeakerVerificationStatus.Match
                    && !string.IsNullOrWhiteSpace(evidence.MatchedUserId)
                    && _speakerSession.IsEnrolledUser(evidence.MatchedUserId));
            if (status != SpeakerVerificationStatus.Match || !authorizedIdentity)
            {
                if (status == SpeakerVerificationStatus.Match && !authorizedIdentity)
                {
                    status = SpeakerVerificationStatus.Mismatch;
                    evidence = evidence with
                    {
                        Status = SpeakerVerificationStatus.Mismatch,
                        Reason = SpeakerVerificationReason.MajorityMismatch,
                        MatchedUserId = null,
                    };
                }

                decision = RejectPendingWakeupLocked(captureEndSample);
                resetSpeaker = true;
                speakerRejected = _speakerSession is not null;
            }
            else
            {
                WakeupTriggerKind triggerKind = modeAtOutcome == AssistantWakeMode.WaitingForWakeWord
                    ? WakeupTriggerKind.InitialWakeup
                    : WakeupTriggerKind.InSessionWakeup;
                long effectivePreRollReference = _pendingPreRollReferenceEndSample >= 0
                    ? Math.Min(preRollReferenceEndSample, _pendingPreRollReferenceEndSample)
                    : preRollReferenceEndSample;
                AudioSegment replaySegment = _timeline.ComputeReplaySegment(effectivePreRollReference, captureEndSample, wakeup);
                long wakeEndSample = _timeline.ComputeClampedWakeEndCaptureSample(wakeup, captureEndSample);
                long postWakeGuardEndSample = _timeline.ComputePostWakeGuardEndSample(wakeup, captureEndSample);
                AudioSegment wakeAnchor = AudioSegment.AnchorAt(_timeline.WakeDetectorStreamEpoch, captureEndSample);
                long wakeupGeneration = ++_acceptedWakeupGeneration;

                Volatile.Write(ref _pendingWakeup, null);
                _pendingPreRollReferenceEndSample = -1;
                AssistantWakeMode oldMode = _modeState.EnterConversation();
                _timeline.AnchorAt(captureEndSample);
                _modeState.TouchActivity();
                decision = new WakeupAudioDecision(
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
                    wakeupGeneration,
                    postWakeGuardEndSample);
                resetSpeaker = true;
                acceptedWakeup = true;
            }

            completedEpoch = AdvanceDetectorEpochLocked(gateActive: true);
        }

        if (acceptedWakeup)
        {
            _logger.LogDebug(
                "唤醒词命中并通过唤醒门: keyword={Keyword}, score={Score}, threshold={Threshold}, "
                + "speakerAuthorization={SpeakerAuthorization}, user={UserId}, mode={Mode}.",
                wakeup.Keyword,
                wakeup.Score,
                wakeup.Threshold,
                _speakerSession is null ? "disabled" : "authorized",
                evidence.MatchedUserId ?? "default",
                modeAtOutcome);
        }
        else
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
                modeAtOutcome);
        }

        if (resetSpeaker)
            _speakerSession?.Reset();
        if (speakerRejected)
            _observer?.OnSpeakerRejected(in evidence);
        return true;
    }

    private bool TryBuildSpeakerAnchorLocked(WakeupEventArgs wakeup, long captureEndSample, out SpeakerCandidateAnchor anchor)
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
        anchor = new SpeakerCandidateAnchor(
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
        Volatile.Write(ref _pendingWakeup, null);
        _pendingPreRollReferenceEndSample = -1;
        _timeline.AnchorAt(captureEndSample);
        WakeupAudioRoute route = mode == AssistantWakeMode.ContinuousConversation ? WakeupAudioRoute.Conversation : WakeupAudioRoute.WakeDetectorOnly;
        return CreateNoWakeDecision(route, mode);
    }

    private void ResetWakeDetectorStateLocked()
    {
        Volatile.Write(ref _pendingWakeup, null);
        _waitingEvaluatedCaptureEnd = -1;
        _pendingPreRollReferenceEndSample = -1;
        _timeline.ResetOrigin();
    }

    private static WakeupAudioDecision CreateNoWakeDecision(WakeupAudioRoute route, AssistantWakeMode mode)
        => new(route, AudioSegment.Empty, AudioSegment.Empty, null, WakeupTriggerKind.None, mode, mode, false);

    private long AdvanceDetectorEpochLocked(bool gateActive)
    {
        long epoch = ++_detectorEpoch;
        _detector.SetGateState(epoch, gateActive);
        return epoch;
    }

    private void OnWakeup(object? sender, WakeupEventArgs e)
    {
        long stopEpoch;
        long triggerObservedEnd;
        AssistantWakeMode mode;
        lock (_lock)
        {
            if (Volatile.Read(ref _disposed) != 0
                || Volatile.Read(ref _started) == 0
                || _timeline.OriginPending
                || !_modeState.IsListeningForWakeWordOrInSession
                || _wakeupClaiming
                || Volatile.Read(ref _pendingWakeup) is not null)
            {
                return;
            }

            _wakeupClaiming = true;
            triggerObservedEnd = _timeline.ExpectedNextSample;
            stopEpoch = AdvanceDetectorEpochLocked(gateActive: true);
            mode = _modeState.Mode;
        }

        // 先在锁外复位声纹候选会话，再发布 _pendingWakeup，彻底消除异步 OnWakeup 与 TryConsumePendingWakeup 的 Reset 竞态。
        bool resetCompleted = false;
        try
        {
            _speakerSession?.Reset();
            resetCompleted = true;
        }
        finally
        {
            lock (_lock)
            {
                _wakeupClaiming = false;
                if (resetCompleted
                    && Volatile.Read(ref _disposed) == 0
                    && Volatile.Read(ref _started) != 0
                    && _detectorEpoch == stopEpoch
                    && _modeState.IsListeningForWakeWordOrInSession)
                {
                    Volatile.Write(ref _pendingWakeup, e);
                    _waitingEvaluatedCaptureEnd = -1;
                    _pendingPreRollReferenceEndSample = triggerObservedEnd;
                }
            }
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
}
