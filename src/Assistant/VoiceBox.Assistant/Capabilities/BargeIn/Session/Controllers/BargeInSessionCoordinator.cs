using System.Diagnostics;
using System.Runtime.ExceptionServices;
using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Contracts;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Policies;
using VoiceBox.Assistant.Capabilities.BargeIn.Session.Contracts;
using VoiceBox.Assistant.Capabilities.BargeIn.Session.Models;
using VoiceBox.Assistant.Capabilities.BargeIn.Session.Policies;
using VoiceBox.Assistant.Capabilities.BargeIn.Session.State;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.CoreDomain.Configuration;
using VoiceBox.Assistant.CoreDomain.Context;
using VoiceBox.Assistant.CoreDomain.Contracts;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Assistant.CoreDomain.State;
using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Capabilities.BargeIn.Session.Controllers;

/// <summary>
/// 单主实时主动近端打断会话协调器（严守锁序：<see cref="_feedGate"/>(L2) -&gt; <see cref="_stateLock"/>(L3)）。
/// 合并原循环策略层与协调器为单主控制面，所有外部副作用（播放降音、控制面观察回调、ASR 直馈、声纹退役、计时器释放）
/// 严格通过栈分配意图在锁外执行；修复 BUG-15（严禁身份未授权入队 + 事务原子提交）。
/// </summary>
internal sealed class BargeInSessionCoordinator
{
    private const double DefaultPostStopFallbackMinRms = 0.01;
    private const int MinimumPostStopNoVadFallbackMaxMs = 1500;

    private readonly Lock _stateLock = new();
    private readonly Lock _feedGate = new();

    private readonly BargeInRuntimeOptions _options;
    private readonly AssistantContext _context;
    private readonly AudioTrack _processedTrack;
    private readonly PcmFormat _format;
    private readonly INearEndConversationState _conversation;
    private readonly IPlaybackBargeInDetector _decisions;
    private readonly IBargeInSessionObserver _observer;
    private readonly INearEndRecognitionFeed _recognition;
    private readonly PlaybackDuckingExecutor _duckingExecutor;
    private readonly ISpeakerCandidateSession? _speakerSession;
    private readonly ISpeakerConditioningLookup? _conditioningLookup;
    private readonly IRuntimeTaskTracker _taskTracker;
    private readonly TimeProvider _timeProvider;
    private readonly ILogger _logger;
    private readonly TimeSpan _cooldownDuration;
    private readonly TimeSpan _activeNearEndWindow;
    private readonly int _postStopNoVadFallbackMaxMs;

    // 受 _stateLock 独占保护的无锁内部协作者
    private readonly NearEndTimeline _timeline;
    private readonly NearEndCaptureState _capture;
    private readonly NearEndConfirmationJournal _journal;
    private readonly PlaybackDuckingPolicy? _duckingPolicy;
    private readonly NearEndSpeakerCandidate? _speakerCandidate;

    private string? _conditionedUserId;
    private Exception? _fatalDetectorFault;
    private long _cooldownStartTimestamp;
    private int _cooldownArmed;
    private int _dataPlaneFaultReported;

    private BargeInSessionCoordinator(
        BargeInRuntimeOptions options,
        AssistantContext context,
        AudioTrack processedTrack,
        INearEndConversationState conversation,
        IPlaybackBargeInDetector decisions,
        IBargeInSessionObserver observer,
        INearEndRecognitionFeed recognition,
        IPlaybackDucker playbackDucker,
        ISpeakerCandidateSession? speakerSession,
        ISpeakerConditioningLookup? conditioningLookup,
        string? initialConditionedUserId,
        ILogger? logger)
    {
        _options = options;
        _context = context;
        _processedTrack = processedTrack;
        _format = context.AudioFormat;
        _conversation = conversation;
        _decisions = decisions;
        _observer = observer;
        _recognition = recognition;
        _duckingExecutor = new PlaybackDuckingExecutor(playbackDucker);
        _speakerSession = speakerSession;
        _conditioningLookup = conditioningLookup;
        _conditionedUserId = initialConditionedUserId;
        _timeProvider = context.Time;
        _taskTracker = context.Tasks;
        _logger = logger ?? context.Loggers.CreateLogger<BargeInSessionCoordinator>();
        _cooldownDuration = TimeSpan.FromMilliseconds(Math.Max(0, options.ActiveNearEndCooldownMs));
        _activeNearEndWindow = TimeSpan.FromMilliseconds(options.ActiveNearEndWindowMs);
        _postStopNoVadFallbackMaxMs = (int)Math.Min(int.MaxValue, Math.Max((long)options.ActiveNearEndEndSilenceMs * 3L, MinimumPostStopNoVadFallbackMaxMs));

        bool identityRequired = speakerSession is not null;
        _timeline = new NearEndTimeline(processedTrack);
        _capture = new NearEndCaptureState();
        _journal = new NearEndConfirmationJournal();
        _duckingPolicy = !identityRequired || options.EnableSpeakerSpeculativeDucking ? new PlaybackDuckingPolicy() : null;
        _speakerCandidate = identityRequired ? new NearEndSpeakerCandidate() : null;
    }

    public static BargeInSessionCoordinator Create(
        VoiceAssistantBargeInOptions options,
        AssistantContext context,
        AudioTrack processedTrack,
        INearEndConversationState conversation,
        IPlaybackBargeInDetector decisions,
        IBargeInSessionObserver observer,
        INearEndRecognitionFeed recognition,
        IPlaybackDucker playbackDucker,
        ISpeakerCandidateSession? speakerSession = null,
        ISpeakerConditioningLookup? conditioningLookup = null,
        string? initialConditionedUserId = null,
        ILogger? logger = null,
        int minIdentityCandidateMs = 0,
        BargeInTuning? tuning = null,
        BargeInRuntimeOptions? runtimeOptions = null)
    {
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(context);
        ArgumentNullException.ThrowIfNull(processedTrack);
        ArgumentNullException.ThrowIfNull(conversation);
        ArgumentNullException.ThrowIfNull(decisions);
        ArgumentNullException.ThrowIfNull(observer);
        ArgumentNullException.ThrowIfNull(recognition);
        ArgumentNullException.ThrowIfNull(playbackDucker);

        BargeInRuntimeOptions effectiveRuntimeOptions = runtimeOptions ?? BargeInRuntimeOptions.From(
            options,
            context.AudioFormat,
            identityRequired: speakerSession is not null,
            minIdentityCandidateMs,
            tuning);
        return new BargeInSessionCoordinator(
            effectiveRuntimeOptions,
            context,
            processedTrack,
            conversation,
            decisions,
            observer,
            recognition,
            playbackDucker,
            speakerSession,
            conditioningLookup,
            initialConditionedUserId,
            logger);
    }

    public Exception? FatalDetectorFault => Volatile.Read(ref _fatalDetectorFault);

    public void ApplyActiveSpeakerConditioning(string? userId)
    {
        if (!_decisions.SupportsSpeakerConditioning)
            return;

        ReadOnlyMemory<float> embedding = ReadOnlyMemory<float>.Empty;
        bool hasEmbedding = false;
        if (_conditioningLookup is not null && !string.IsNullOrEmpty(userId))
        {
            try
            {
                hasEmbedding = _conditioningLookup.TryGetConditioningEmbedding(userId, out embedding) && !embedding.IsEmpty;
            }
            catch (ObjectDisposedException) when (_context.IsStopping)
            {
                return;
            }
            catch (Exception ex)
            {
                // BUG-18: 声纹条件向量查询异常仅降级告警并退回无条件态，绝不升级为 DTD 致命故障 VBX-CTRL-006。
                _logger.LogWarning(ex, "查询活跃说话人条件向量失败，已降级清除 DTD 条件态: userId={UserId}.", userId);
                hasEmbedding = false;
                embedding = ReadOnlyMemory<float>.Empty;
            }
        }

        try
        {
            if (hasEmbedding)
            {
                if (!string.Equals(Volatile.Read(ref _conditionedUserId), userId, StringComparison.Ordinal))
                {
                    _decisions.ApplySpeakerConditioning(embedding.Span);
                    Volatile.Write(ref _conditionedUserId, userId);
                }
                else
                {
                    _decisions.ResetSpeakerConditioningState();
                }

                return;
            }

            _decisions.ClearSpeakerConditioning();
            Volatile.Write(ref _conditionedUserId, null);
        }
        catch (ObjectDisposedException) when (_context.IsStopping)
        {
        }
        catch (Exception ex)
        {
            ReportFatalDetectorFault(ex);
        }
    }

    public void ResetDetectorDecisionState()
    {
        try
        {
            _decisions.ResetDecisionState();
        }
        catch (ObjectDisposedException) when (_context.IsStopping)
        {
        }
        catch (Exception ex)
        {
            ReportFatalDetectorFault(ex);
        }
    }

    public void ReportFatalDetectorFault(Exception exception)
    {
        ArgumentNullException.ThrowIfNull(exception);
        if (Interlocked.CompareExchange(ref _fatalDetectorFault, exception, null) is not null)
            return;

        _observer.NotifyDataPlaneFault(new AssistantFailure("VBX-CTRL-006", "runtime", "render-aware-dtd", "playback-detector-fault", exception));
    }

    internal BargeInRuntimeOptions RuntimeOptions => _options;

    private bool IdentityRequired => _speakerSession is not null;

    private bool IsStateLockHeld => _stateLock.IsHeldByCurrentThread;

    public bool HasActiveCapture => _capture.ReadActiveTurnIdVolatile() != 0;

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

    public ActiveNearEndProcessingState GetProcessingState()
    {
        lock (_stateLock)
            return new ActiveNearEndProcessingState(_capture.ActiveTurnId != 0, (_speakerCandidate?.Active ?? false) || _timeline.CandidateActive);
    }

    // ---------------------------------------------------------------------------------------
    // 双工 / 主采集 / 端点 VAD 入口
    // ---------------------------------------------------------------------------------------

    public void ObserveDuplexAudio(
        in DuplexAudioFrame frame,
        bool playbackStartupGuardActive,
        bool latestNearEndSpeech,
        bool acousticPathChangeGuardActive,
        out bool decisionEvaluated,
        out BargeInDecision decision,
        bool playbackTransportActive = true,
        bool hasPrecomputedDecision = false,
        BargeInDecision precomputedDecision = default)
    {
        decisionEvaluated = false;
        decision = default;
        if (playbackStartupGuardActive || _context.IsStopping)
        {
            RestoreDuckingOutsideLock();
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
                RestoreDuckingOutsideLock();
                return;
            }

            bool fallbackSpeechActive;
            if (playbackTransportActive)
            {
                decision = hasPrecomputedDecision ? precomputedDecision : GetRecentDecision();
                decisionEvaluated = true;
                fallbackSpeechActive = decision.LatestFrameAccepted;
            }
            else
            {
                fallbackSpeechActive = ComputePostStopSpeechActive(in frame, _options.MinRms);
            }

            double frameMs = BargeInCapturePlanner.ComputeFrameDurationMs(in frame);
            NearEndCaptureState.Finalization finalization;
            lock (_stateLock)
            {
                bool postStopWithoutVad = !playbackTransportActive && !_timeline.CaptureObserved;
                bool latestSpeechActive = _timeline.IsLatestSpeechActive(fallbackSpeechActive);
                finalization = _capture.ObserveAudioFrame(
                    activeTurnId,
                    frame.StreamEpoch,
                    frame.EndSampleExclusive,
                    frame.HasDiscontinuity,
                    frameMs,
                    latestSpeechActive,
                    _options.ActiveNearEndEndSilenceMs,
                    _options.DrainTimeoutSamples,
                    postStopWithoutVad,
                    _postStopNoVadFallbackMaxMs);
            }

            CompleteFinalization(in finalization);
            return;
        }

        if (IsInCooldown())
            return;
        if (!_conversation.IsSpeakingWithoutPendingCandidate)
        {
            HandleTriggerInactive("cleared:not-speaking");
            return;
        }

        if (!playbackTransportActive || !_duckingExecutor.IsPlaybackActive)
        {
            HandleTriggerInactive("cleared:playback-inactive");
            return;
        }

        if (ObserveQueuedDuplexFrame(in frame, latestNearEndSpeech && !acousticPathChangeGuardActive))
            return;

        if (acousticPathChangeGuardActive)
        {
            HandleTriggerInactive("cleared:acoustic-path-change-guard");
            return;
        }

        decision = hasPrecomputedDecision ? precomputedDecision : GetRecentDecision();
        decisionEvaluated = true;
        if (IdentityRequired)
            ProcessSpeakerTriggerFrame(in frame, in decision);
        else
            ProcessAcousticTriggerFrame(in frame, in decision);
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
                ClearCandidateAndAnchorLocked(out SpeakerCandidateRetirement retirement);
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
        string? dataPlaneFaultDetail = null;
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
                    DrainUnfedMainAudioBeforeFeed(ref pendingEnd, ref dataPlaneFaultDetail);
                    if (!pendingEnd.Claimed)
                        AdvanceFromRecognitionAudioCore(observation, ref pendingEnd, ref dataPlaneFaultDetail);
                }
                else
                {
                    ExecuteReservedFeed(in reserved, observation.TrackGeneration, ref pendingEnd, ref dataPlaneFaultDetail);
                }
            }
        }
        finally
        {
            if (dataPlaneFaultDetail is not null)
                ReportDataPlaneFault(dataPlaneFaultDetail);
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

    /// <summary>
    /// 原子裁决端点结束事件归属（修复 BUG-14(③) TOCTOU）：
    /// 在单次 <see cref="_stateLock"/> 内判定是否由当前活跃/挂起近端采集消费；
    /// 若未消费则同锁登记无主端点并触发声纹输入完成，返回 false。
    /// </summary>
    public bool TryObserveEndpointSpeechEnded()
    {
        bool consumedByActiveCapture;
        NearEndCaptureState.Finalization finalization = NearEndCaptureState.Finalization.None;
        bool markInputComplete = false;
        long streamEpoch = 0;
        long endSample = 0;

        lock (_stateLock)
        {
            if (_capture.ActiveTurnId != 0)
            {
                consumedByActiveCapture = true;
                finalization = ObserveEndpointEndedForActiveCaptureLocked(_timeline.EndSample);
            }
            else
            {
                consumedByActiveCapture = false;
                _timeline.RecordUnowned(_timeline.Generation, _timeline.StreamEpoch, _timeline.EndSample);
                if (_speakerCandidate is { Active: true, Authorized: false })
                {
                    markInputComplete = true;
                    streamEpoch = _timeline.StreamEpoch;
                    endSample = _timeline.EndSample;
                }
            }
        }

        if (consumedByActiveCapture)
            CompleteFinalization(in finalization);
        else if (markInputComplete)
            _speakerSession?.TryMarkInputComplete(streamEpoch, endSample);

        return consumedByActiveCapture;
    }

    public void ObserveEndpointSpeechEnded(bool captureCommittedAfterEndpoint = false)
    {
        NearEndCaptureState.Finalization finalization = NearEndCaptureState.Finalization.None;
        lock (_stateLock)
        {
            if (_capture.DirectFeed
                && captureCommittedAfterEndpoint
                && (!_timeline.UnownedObserved
                    || _timeline.UnownedProcessed
                    || _timeline.UnownedGeneration != _timeline.Generation
                    || _timeline.UnownedStreamEpoch != _timeline.StreamEpoch))
            {
                return;
            }

            long endpointSample = captureCommittedAfterEndpoint ? _timeline.UnownedEndSample : _timeline.EndSample;
            if (_capture.ActiveTurnId != 0)
            {
                finalization = ObserveEndpointEndedForActiveCaptureLocked(endpointSample);
            }
            else
            {
                _timeline.ClearCandidate();
                if (_timeline.IsCurrentUnowned)
                    _timeline.MarkUnownedProcessed();
            }
        }

        CompleteFinalization(in finalization);
    }

    private NearEndCaptureState.Finalization ObserveEndpointEndedForActiveCaptureLocked(long endpointSample)
    {
        if (_capture.EndpointPredatesSpeech(_timeline.StreamEpoch, endpointSample))
        {
            _timeline.ClearUnowned();
            _timeline.ClearCandidate();
            _timeline.ClearCaptureObservation();
            return NearEndCaptureState.Finalization.None;
        }

        _timeline.ClearCandidate();
        if (_capture.DirectFeed)
        {
            _timeline.MarkCaptureSpeechEnded();
            long activeTurnId = _capture.ActiveTurnId;
            _capture.BeginDrain(_timeline.StreamEpoch, _timeline.EndSample, hasDiscontinuity: false, _options.DrainTimeoutSamples);
            NearEndCaptureState.Finalization finalization = _capture.TryClaimEndFinalization(
                out TimeSpan speechDuration,
                out NearEndCaptureState.DrainOutcome drainOutcome)
                ? new NearEndCaptureState.Finalization(true, activeTurnId, speechDuration, drainOutcome)
                : NearEndCaptureState.Finalization.None;
            _timeline.ClearUnowned();
            return finalization;
        }

        if (_capture.Pending)
        {
            if (!_timeline.IsCurrentUnowned)
                _timeline.RecordUnowned(_timeline.Generation, _timeline.StreamEpoch, _timeline.EndSample);
            _timeline.MarkUnownedProcessed();
        }

        return NearEndCaptureState.Finalization.None;
    }

    // ---------------------------------------------------------------------------------------
    // 控制面两阶段确认租约生命周期（含 BUG-15 原子事务提交）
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
        if (lease.OwnerTurnId <= 0 || newTurnId <= 0 || _conversation.CurrentTurnId != newTurnId || lease.OwnerTurnId != expectedInterruptedTurnId)
            return false;

        // BUG-15 二次防线：需要身份校验的租约绝不允许在未真实授权或非注册用户时提交。
        if (lease.IdentityRequired && (!lease.IdentityAuthorized || !IsAuthorizedIdentity(lease.SpeakerResult)))
            return false;

        NearEndCleanupIntents commitCleanup = NearEndCleanupIntents.None;
        NearEndCleanupIntents activationCleanup = NearEndCleanupIntents.None;
        ITimer? supersededTimer = null;
        NearEndCaptureState.Finalization pendingEnd = default;
        string? dataPlaneFaultDetail = null;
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

                    // BUG-15 事务原子性：先只读校验租约与元数据并构建计划，确认全部状态迁移完成后再清除 _taken。
                    if (!_journal.TryPeekLeased(
                        in lease,
                        out committedLease,
                        out (long Generation, long StartSample)? locatedVadStart,
                        out long resumedSpeechEndSample))
                    {
                        return false;
                    }

                    if (committedLease.IdentityRequired && (!committedLease.IdentityAuthorized || !IsAuthorizedIdentity(committedLease.SpeakerResult)))
                        return false;

                    committedStreamEpoch = _timeline.StreamEpoch;
                    mainEndSample = _timeline.EndSample;
                    feedsInFlight = _capture.DirectFeedsInFlight;
                    intent = BargeInCapturePlanner.PlanCommit(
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

                    _capture.ClearEndDrain();
                    NearEndCaptureState.SpeechOrigin speechOrigin = intent.SpeechOrigin;
                    if (intent.IsPending)
                    {
                        NearEndCapturePlan pendingPlan = intent.PendingPlan;
                        _capture.BeginPending(newTurnId, in pendingPlan, in committedLease, intent.SpeechDurationMs, in speechOrigin);
                        commitCleanup = new NearEndCleanupIntents(
                            SpeakerCandidateRetirement.None,
                            _capture.TakePendingTimerForDispose(),
                            RestoreDuckingLocked());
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
                        commitCleanup = new NearEndCleanupIntents(SpeakerCandidateRetirement.None, PendingTimerToDispose: null, RestoreDuckingLocked());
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

                    _journal.CompleteCommit(in committedLease);
                }

                committed = true;
                Volatile.Write(ref _dataPlaneFaultReported, 0);
                if (intent.IsPending)
                {
                    long operationId = committedLease.OperationId;
                    TimeSpan budget = TimeSpan.FromMilliseconds(_format.SamplesToMilliseconds(_options.DrainTimeoutSamples));
                    ITimer timer = _timeProvider.CreateTimer(_ => ExpirePendingCapture(operationId), null, budget, Timeout.InfiniteTimeSpan);
                    lock (_stateLock)
                    {
                        supersededTimer = _capture.TryGetPending(out NearEndCaptureState.PendingCapture currentPending)
                            && currentPending.TurnId == newTurnId
                            && currentPending.Lease.OperationId == operationId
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
                    TryActivatePendingCaptureOrdered(ref pendingEnd, ref activationCleanup, ref dataPlaneFaultDetail);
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
                    NearEndDiagnosticsLog.LogCaptureStarted(_logger, _format, newTurnId, in selection);
                    DrainUnfedMainAudioBeforeFeed(ref pendingEnd, ref dataPlaneFaultDetail);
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
            if (dataPlaneFaultDetail is not null)
                ReportDataPlaneFault(dataPlaneFaultDetail);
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
                cleanup = new NearEndCleanupIntents(SpeakerCandidateRetirement.None, PendingTimerToDispose: null, RestoreDuckingLocked());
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

    public void Reset()
    {
        Volatile.Write(ref _dataPlaneFaultReported, 0);
        long turnId;
        NearEndCleanupIntents cleanup;
        lock (_feedGate)
        {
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
                ClearCandidateAndAnchorLocked(out SpeakerCandidateRetirement retirement);
                cleanup = new NearEndCleanupIntents(retirement, timerToDispose, restore);
            }
        }

        ExecuteCleanup(in cleanup);
        Debug.Assert(!IsStateLockHeld && !_feedGate.IsHeldByCurrentThread);
        if (turnId > 0)
            _recognition.ResetAudio(turnId);
        ClearAudioReservoirs();
    }

    public void ClearAudioReservoirs(long playbackTurnId = 0)
    {
        NearEndCleanupIntents cleanup;
        lock (_feedGate)
        {
            lock (_stateLock)
            {
                if (_capture.HasPendingCapture || _capture.ActiveTurnId != 0)
                    return;

                if (playbackTurnId > 0)
                {
                    bool sameOwner = (_speakerCandidate is { Active: true } sc && sc.OwnerTurnId == playbackTurnId)
                        || (_journal.TryPeekActive(out NearEndConfirmationLease queued) && queued.OwnerTurnId == playbackTurnId);
                    if (sameOwner)
                        return;
                }

                ClearCandidateAndAnchorLocked(out SpeakerCandidateRetirement retirement);
                PlaybackDuckingPolicy.Command restore = RestoreDuckingLocked();
                _timeline.Clear();
                _capture.ResetFeedWatermark();
                _journal.Clear();
                _timeline.ClearCandidate();
                _timeline.ClearUnowned();
                cleanup = new NearEndCleanupIntents(retirement, PendingTimerToDispose: null, restore);
            }
        }

        ExecuteCleanup(in cleanup);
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

    // ---------------------------------------------------------------------------------------
    // 统一无循环声学 / 声纹触发流程
    // ---------------------------------------------------------------------------------------

    private void ProcessAcousticTriggerFrame(in DuplexAudioFrame frame, in BargeInDecision decision)
    {
        long ownerTurnId = _conversation.CurrentTurnId;
        ApplyDuckingCommands(in frame, in decision, ownerTurnId, speakerCandidateGeneration: 0);
        if (decision.Action != BargeInAction.Interrupt)
            return;

        QueueAcousticConfirmation(ownerTurnId, in decision);
    }

    private void ProcessSpeakerTriggerFrame(in DuplexAudioFrame frame, in BargeInDecision decision)
    {
        ISpeakerCandidateSession session = _speakerSession!;
        bool strongNearEnd = NearEndDecisionRules.IsStrongNearEndDecision(in decision);
        ObserveSpeakerCandidateDecision(in decision, strongNearEnd, out bool candidateActive, out bool candidateAuthorized, out long generation);

        NearEndSpeakerGateAction gateAction = NearEndTriggerEvaluator.EvaluateSpeakerGate(
            in decision,
            candidateActive,
            candidateAuthorized,
            strongNearEnd,
            session.EnrolledUserCount);
        switch (gateAction)
        {
            case NearEndSpeakerGateAction.FastConfirm:
                if (TryFastConfirmSpeakerConditioned(in decision, in frame, candidateActive ? generation : 0))
                    return;
                break;
            case NearEndSpeakerGateAction.SuppressImpostor:
                RestoreDuckingOutsideLock();
                if (!candidateActive)
                    return;
                break;
            case NearEndSpeakerGateAction.SuppressNeutral:
                RestoreDuckingOutsideLock();
                return;
            case NearEndSpeakerGateAction.AlreadyAuthorized:
                QueueSpeakerConfirmation(generation);
                return;
        }

        if (!candidateActive && !TryBeginSpeakerCandidate(in decision, in frame, strongNearEnd, out generation))
        {
            RestoreDuckingOutsideLock();
            return;
        }

        if (!session.TryExtendRange(generation, frame.StreamEpoch, frame.EndSampleExclusive, frame.HasDiscontinuity, out bool invalidFrame))
            return;

        if (invalidFrame)
        {
            SpeakerEvidenceQuery empty = default;
            SpeakerVerificationResult invalid = SpeakerVerificationResult.Unavailable(0, in empty, SpeakerVerificationReason.TimelineGap);
            DenyCandidate(generation, in invalid);
            return;
        }

        Debug.Assert(!IsStateLockHeld);
        Task? update = session.EvidenceChanged;
        SpeakerCandidateEvaluation evaluation;
        try
        {
            if (!session.TryEvaluate(generation, out evaluation))
                return;
        }
        catch (ObjectDisposedException) when (_context.IsStopping)
        {
            return;
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "播放期声纹候选评估异常，已降级拒识（不影响 DTD 主链路）。");
            SpeakerEvidenceQuery empty = default;
            SpeakerVerificationResult unavailable = SpeakerVerificationResult.Unavailable(0, in empty, SpeakerVerificationReason.ProviderError);
            DenyCandidate(generation, in unavailable);
            return;
        }

        if (evaluation.Result.IsFinal)
        {
            SpeakerVerificationResult result = evaluation.Result;
            ApplySpeakerVerdict(generation, in result);
        }
        else
        {
            if (NearEndTriggerEvaluator.ShouldApplySpeculativeDucking(in decision))
                ApplyDuckingCommands(in frame, in decision, _conversation.CurrentTurnId, generation);
            else
                RestoreDuckingOutsideLock();

            if (update is not null)
                EnsureSpeakerWait(generation, evaluation.OwnerTurnId, update, evaluation.RemainingInferenceBudget);
        }
    }

    private void HandleTriggerInactive(string speakerClearOutcome)
    {
        if (IdentityRequired)
            ClearCandidateOnTriggerInactive(speakerClearOutcome);
        else
            RestoreDuckingOutsideLock();
    }

    private void ApplyDuckingCommands(in DuplexAudioFrame frame, in BargeInDecision decision, long ownerTurnId, long speakerCandidateGeneration)
    {
        PlaybackDuckingPolicy.CommandBatch commands;
        lock (_stateLock)
        {
            if (_duckingPolicy is null)
                return;
            if (IdentityRequired && (_speakerCandidate is not { Active: true, Authorized: false } sc || !sc.IsCurrent(speakerCandidateGeneration)))
                return;
            float duckGain = IdentityRequired ? _options.SpeakerSpeculativeDuckGain : BargeInTuning.PlaybackDuckGain;
            commands = _duckingPolicy.Update(
                in frame,
                in decision,
                _journal.HasPending,
                ownerTurnId,
                duckGain,
                BargeInTuning.PlaybackDuckReleaseMs,
                allowDuckOnInterrupt: IdentityRequired);
        }

        PlaybackDuckingPolicy.Command first = commands.First;
        PlaybackDuckingPolicy.Command second = commands.Second;
        ExecutePlaybackCommand(in first);
        ExecutePlaybackCommand(in second);
    }

    private void RestoreDuckingOutsideLock()
    {
        if (_duckingPolicy is null || !_duckingPolicy.IsDuckedVolatile)
            return;

        PlaybackDuckingPolicy.Command restore;
        lock (_stateLock)
            restore = RestoreDuckingLocked();

        if (restore.Kind == PlaybackDuckingPolicy.Kind.None)
            return;

        Debug.Assert(!IsStateLockHeld);
        _duckingExecutor.ExecuteRestore(in restore);
    }

    private void ExecutePlaybackCommand(in PlaybackDuckingPolicy.Command command)
    {
        if (command.Kind == PlaybackDuckingPolicy.Kind.None)
            return;

        Debug.Assert(!IsStateLockHeld);
        switch (command.Kind)
        {
            case PlaybackDuckingPolicy.Kind.Duck:
                if (!_duckingExecutor.ExecuteDuck(in command))
                {
                    lock (_stateLock)
                        _duckingPolicy?.RollbackDuck(command.Sequence);
                }

                return;
            case PlaybackDuckingPolicy.Kind.Restore:
                _duckingExecutor.ExecuteRestore(in command);
                return;
        }
    }

    private void ObserveSpeakerCandidateDecision(in BargeInDecision decision, bool strongNearEnd, out bool active, out bool authorized, out long generation)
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

    private bool TryBeginSpeakerCandidate(in BargeInDecision decision, in DuplexAudioFrame frame, bool strongNearEnd, out long generation)
    {
        generation = 0;
        if (!NearEndTriggerEvaluator.CanStartCandidateFromFrame(in decision, in frame))
            return false;

        lock (_stateLock)
        {
            if (!TryGetSpeakerCandidateAnchorLocked(in decision, frame.EndSampleExclusive, out _, out _))
                return false;
        }

        ISpeakerCandidateSession session = _speakerSession!;
        SpeakerCandidateId candidateId = session.NewCandidateId();
        long ownerTurnId = _conversation.CurrentTurnId;
        bool created = false;
        long mainStartSample = -1;
        string trigger = string.Empty;
        SpeakerCandidateRetirement retirement = SpeakerCandidateRetirement.None;
        lock (_stateLock)
        {
            if (_context.IsStopping || _speakerCandidate is not { } sc)
                return false;
            if (sc.Active)
            {
                generation = sc.BoundGeneration;
                return true;
            }

            if (!TryGetSpeakerCandidateAnchorLocked(in decision, frame.EndSampleExclusive, out long anchorSample, out trigger))
                return false;

            long maxEndSample = _options.PlaybackMaxCandidateMs > 0 ? BargeInCapturePlanner.SaturatingAdd(anchorSample, _options.MaxCandidateSamples) : 0;
            var anchor = new SpeakerCandidateAnchor(
                SpeakerVerificationPurpose.BargeInCommand,
                decision.StreamEpoch,
                anchorSample,
                frame.EndSampleExclusive,
                MaxEndSampleExclusive: maxEndSample,
                StrongUpstreamEvidence: strongNearEnd,
                OwnerTurnId: ownerTurnId);
            generation = session.BeginDeferred(candidateId, in anchor, out retirement);
            sc.Begin(generation, candidateId.Value, ownerTurnId, decision.StreamEpoch, in decision);
            _journal.LastCandidateOutcome = "awaiting-speaker";
            mainStartSample = anchorSample;
            created = true;
        }

        session.ExecuteRetirement(in retirement);
        if (created)
            NearEndDiagnosticsLog.LogSpeakerCandidateCreated(_logger, candidateId, ownerTurnId, in decision, mainStartSample, strongNearEnd, trigger);
        return true;
    }

    private bool TryFastConfirmSpeakerConditioned(in BargeInDecision decision, in DuplexAudioFrame frame, long existingGeneration)
    {
        if (!NearEndTriggerEvaluator.CanStartCandidateFromFrame(in decision, in frame))
            return false;

        ISpeakerCandidateSession session = _speakerSession!;
        SpeakerCandidateId newCandidateId = existingGeneration == 0 ? session.NewCandidateId() : default;
        long generation = 0;
        long ownerTurnId = 0;
        long streamEpoch = 0;
        SpeakerVerificationResult verdict = default;
        SpeakerCandidateRetirement retirement = SpeakerCandidateRetirement.None;
        lock (_stateLock)
        {
            if (_context.IsStopping
                || _capture.ActiveTurnId != 0
                || _capture.HasPendingCapture
                || _journal.HasQueued
                || _speakerCandidate is not { } sc)
            {
                return false;
            }

            string? fastConfirmUserId = !string.IsNullOrWhiteSpace(_conversation.CurrentUserId)
                ? _conversation.CurrentUserId
                : session.EnrolledUserCount == 1 ? session.SingleEnrolledUserId : null;
            if (string.IsNullOrWhiteSpace(fastConfirmUserId) || !session.IsEnrolledUser(fastConfirmUserId))
                return false;

            if (sc.Active
                && existingGeneration != 0
                && sc.IsCurrent(existingGeneration)
                && !sc.Authorized
                && session.TryGetSnapshot(existingGeneration, out SpeakerCandidateSnapshot existingSnap))
            {
                generation = existingGeneration;
                ownerTurnId = existingSnap.OwnerTurnId;
                streamEpoch = existingSnap.StreamEpoch;
                verdict = CreateFastConfirmVerdict(in decision, streamEpoch, existingSnap.CandidateId, fastConfirmUserId);
                sc.Authorize(in decision, in verdict);
                _journal.LastCandidateOutcome = "command-authorized-speaker-dtd";
            }
            else if (sc.Active)
            {
                return false;
            }
            else
            {
                if (!TryGetSpeakerCandidateAnchorLocked(in decision, frame.EndSampleExclusive, out long anchorSample, out _))
                    return false;

                ownerTurnId = _conversation.CurrentTurnId;
                streamEpoch = decision.StreamEpoch;
                long maxEndSample = _options.PlaybackMaxCandidateMs > 0 ? BargeInCapturePlanner.SaturatingAdd(anchorSample, _options.MaxCandidateSamples) : 0;
                var anchor = new SpeakerCandidateAnchor(
                    SpeakerVerificationPurpose.BargeInCommand,
                    streamEpoch,
                    anchorSample,
                    frame.EndSampleExclusive,
                    MaxEndSampleExclusive: maxEndSample,
                    StrongUpstreamEvidence: true,
                    OwnerTurnId: ownerTurnId);
                generation = session.BeginDeferred(newCandidateId, in anchor, out retirement);
                sc.Begin(generation, newCandidateId.Value, ownerTurnId, streamEpoch, in decision);
                verdict = CreateFastConfirmVerdict(in decision, streamEpoch, newCandidateId, fastConfirmUserId);
                sc.Authorize(in decision, in verdict);
                _journal.LastCandidateOutcome = "command-authorized-speaker-dtd";
            }
        }

        session.ExecuteRetirement(in retirement);
        NearEndDiagnosticsLog.LogCommandAuthorized(_logger, ownerTurnId, streamEpoch, in verdict, in decision);
        QueueSpeakerConfirmation(generation);
        return true;
    }

    private SpeakerVerificationResult CreateFastConfirmVerdict(
        in BargeInDecision decision,
        long streamEpoch,
        SpeakerCandidateId candidateId,
        string matchedUserId)
        => new(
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
            CandidateId: candidateId,
            MatchedUserId: matchedUserId);

    private void ApplySpeakerVerdict(long generation, in SpeakerVerificationResult result)
    {
        // BUG-15：身份放行要求 Match、非空白 MatchedUserId 且为已注册授权用户；任一不满足一律拒识。
        if (!IsAuthorizedIdentity(in result))
        {
            DenyCandidate(generation, in result);
            return;
        }

        BargeInDecision decision;
        long ownerTurnId;
        long streamEpoch;
        lock (_stateLock)
        {
            if (_speakerCandidate is not { } sc
                || !sc.IsCurrent(generation)
                || sc.Authorized
                || _speakerSession is not { } ss
                || !ss.TryGetSnapshot(generation, out SpeakerCandidateSnapshot snapshot))
            {
                return;
            }

            BargeInDecision currentDecision = sc.Decision;
            sc.Authorize(in currentDecision, in result);
            _journal.LastCandidateOutcome = "command-authorized";
            decision = sc.AuthorizedDecision;
            ownerTurnId = snapshot.OwnerTurnId;
            streamEpoch = snapshot.StreamEpoch;
        }

        NearEndDiagnosticsLog.LogCommandAuthorized(_logger, ownerTurnId, streamEpoch, in result, in decision);
        QueueSpeakerConfirmation(generation);
    }

    private void DenyCandidate(long generation, in SpeakerVerificationResult verdict)
    {
        string outcome = NearEndTriggerEvaluator.ClassifyDenyOutcome(in verdict);
        long ownerTurnId;
        long candidateId;
        BargeInDecision decision;
        NearEndCleanupIntents cleanup;
        lock (_stateLock)
        {
            if (_speakerCandidate is not { } sc
                || !sc.IsCurrent(generation)
                || sc.Authorized
                || _speakerSession is not { } ss
                || !ss.TryGetSnapshot(generation, out SpeakerCandidateSnapshot snapshot))
            {
                return;
            }

            _journal.LastCandidateOutcome = outcome;
            ownerTurnId = snapshot.OwnerTurnId;
            candidateId = snapshot.CandidateId.Value;
            decision = sc.Decision;
            sc.RecordDeniedAnchor(snapshot.StreamEpoch, snapshot.StartSample, snapshot.EndSampleExclusive, in decision, in verdict);
            ClearCandidatePreservingAnchorLocked(out SpeakerCandidateRetirement retirement);
            cleanup = new NearEndCleanupIntents(retirement, PendingTimerToDispose: null, RestoreDuckingLocked());
        }

        NearEndDiagnosticsLog.LogCommandDenied(_logger, outcome, candidateId, ownerTurnId, in verdict, in decision);
        ExecuteCleanup(in cleanup);
        StartCooldown();
        _observer.NotifySpeakerRejected(in verdict);
    }

    private void EnsureSpeakerWait(long generation, long ownerTurnId, Task update, TimeSpan remaining)
    {
        if (_context.IsStopping)
            return;

        Debug.Assert(!IsStateLockHeld);
        if (!_speakerSession!.TryStartStreamingWait(generation, update, remaining, _context.StoppingToken, out Task<SpeakerCandidateEvaluation?> waitTask))
            return;

        Task observeTask = ObserveStreamingWaitAsync(generation, waitTask);
        _taskTracker.Track(observeTask, "active-near-end.speaker-wait", ownerTurnId);
    }

    private async Task ObserveStreamingWaitAsync(long generation, Task<SpeakerCandidateEvaluation?> waitTask)
    {
        try
        {
            SpeakerCandidateEvaluation? outcome = await waitTask.ConfigureAwait(false);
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

    private void QueueSpeakerConfirmation(long generation)
    {
        PreparedConfirmation prepared;
        BargeInDecision failedDecision = default;
        bool logCannotStart = false;
        string cannotStartOutcome = string.Empty;
        NearEndCleanupIntents cleanup = NearEndCleanupIntents.None;
        bool preparedOk;
        lock (_stateLock)
        {
            if (_speakerCandidate is not { Active: true, Authorized: true } sc
                || !sc.IsCurrent(generation)
                || _speakerSession is not { } ss
                || !ss.TryGetSnapshot(generation, out SpeakerCandidateSnapshot snapshot)
                || _capture.ActiveTurnId != 0)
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

    private void ClearCandidateOnTriggerInactive(string outcome)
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

            ClearCandidatePreservingAnchorLocked(out SpeakerCandidateRetirement retirement);
            cleanup = new NearEndCleanupIntents(retirement, PendingTimerToDispose: null, RestoreDuckingLocked());
        }

        ExecuteCleanup(in cleanup);
    }

    private void ExecuteCleanup(in NearEndCleanupIntents intents)
    {
        if (intents.IsEmpty)
            return;

        Debug.Assert(!IsStateLockHeld && !_feedGate.IsHeldByCurrentThread);
        SpeakerCandidateRetirement retirement = intents.SpeakerRetirement;
        PlaybackDuckingPolicy.Command restore = intents.PlaybackRestore;
        try
        {
            if (!retirement.IsEmpty)
                _speakerSession?.ExecuteRetirement(in retirement);
        }
        finally
        {
            try
            {
                intents.PendingTimerToDispose?.Dispose();
            }
            finally
            {
                _duckingExecutor.ExecuteRestore(in restore);
            }
        }
    }

    private bool IsAuthorizedIdentity(in SpeakerVerificationResult result)
        => result.Status == SpeakerVerificationStatus.Match
            && !string.IsNullOrWhiteSpace(result.MatchedUserId)
            && (_speakerSession?.IsEnrolledUser(result.MatchedUserId) ?? false);

    // ---------------------------------------------------------------------------------------
    // 内部协调与有序直馈辅助
    // ---------------------------------------------------------------------------------------

    private BargeInDecision GetRecentDecision() => _decisions.GetRecentDecision(_activeNearEndWindow, _options.MinDurationMs, _options.MinRms);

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

        double threshold = configuredMinRms > 0f ? configuredMinRms : DefaultPostStopFallbackMinRms;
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
        Debug.Assert(!IsStateLockHeld && !_feedGate.IsHeldByCurrentThread);

        // BUG-15：严格校验身份授权状态，禁止将 IdentityAuthorized 硬编码为 IdentityRequired。
        bool identityAuthorized = prepared.IdentityRequired && IsAuthorizedIdentity(prepared.SpeakerResult);
        if (prepared.IdentityRequired && !identityAuthorized)
        {
            NearEndCleanupIntents rejectCleanup = NearEndCleanupIntents.None;
            lock (_stateLock)
            {
                _journal.LastCandidateOutcome = "rejected:unverified-identity";
                PlaybackDuckingPolicy.Command restore = RestoreDuckingLocked();
                SpeakerCandidateRetirement retirement = SpeakerCandidateRetirement.None;
                if (_speakerCandidate is { } sc && sc.IsCurrent(prepared.Generation))
                {
                    sc.Clear();
                    retirement = _speakerSession!.ResetDeferred(cancelCandidate: true);
                }

                rejectCleanup = new NearEndCleanupIntents(retirement, PendingTimerToDispose: null, restore);
            }

            ExecuteCleanup(in rejectCleanup);
            return;
        }

        long operationId = _observer.NextOperationId();
        bool queued = false;
        long queuedCandidateId = 0;
        long queuedMainEnd = 0;
        lock (_stateLock)
        {
            if (!_journal.HasQueued
                && _capture.ActiveTurnId == 0
                && !_capture.HasPendingCapture
                && (!prepared.IdentityRequired || (_speakerCandidate is { } sc && sc.IsCurrent(prepared.Generation))))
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
                    identityAuthorized,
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
            bool admitted = _observer.TrySubmitBargeInConfirmed(operationId);
            if (!admitted)
            {
                NearEndCleanupIntents rollbackCleanup;
                lock (_stateLock)
                {
                    PlaybackDuckingPolicy.Command restore = RestoreDuckingLocked();
                    if (_journal.TryDiscardPending(operationId))
                        _journal.LastCandidateOutcome = "failed:confirmation-overflow";
                    rollbackCleanup = new NearEndCleanupIntents(SpeakerCandidateRetirement.None, PendingTimerToDispose: null, restore);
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
                    SpeakerCandidateRetirement retirement = _speakerSession!.ResetDeferred(cancelCandidate: cancelCandidate);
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
        string? dataPlaneFaultDetail = null;
        try
        {
            lock (_feedGate)
                TryActivatePendingCaptureOrdered(ref pendingEnd, ref cleanup, ref dataPlaneFaultDetail);
        }
        finally
        {
            ExecuteCleanup(in cleanup);
            if (dataPlaneFaultDetail is not null)
                ReportDataPlaneFault(dataPlaneFaultDetail);
            CompleteFinalization(in pendingEnd);
        }
    }

    private bool TryActivatePendingCaptureOrdered(
        ref NearEndCaptureState.Finalization pendingEnd,
        ref NearEndCleanupIntents cleanup,
        ref string? dataPlaneFaultDetail,
        bool allowVadFallback = false)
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
                    cleanup = new NearEndCleanupIntents(SpeakerCandidateRetirement.None, strayTimer, default);
                return false;
            }

            if (_capture.DirectFeedsInFlight != 0 || !_timeline.TryGetBounds(out long streamEpoch, out long retainedStart, out long endSample))
                return false;

            NearEndCapturePlan pendingPlan = pending.Plan;
            BargeInDecision pendingDecision = pending.Lease.Decision;
            intent = BargeInCapturePlanner.PlanActivation(
                in pendingPlan,
                in pendingDecision,
                streamEpoch,
                retainedStart,
                endSample,
                _timeline,
                _options.PreRollSamples,
                _options.MaxCandidateAgeSamples,
                allowVadFallback,
                _options.RecognitionAudioLimitSamples);
            if (!intent.CanActivate)
                return false;

            if (!_capture.ActivatePending(intent.StreamEpoch, intent.StartSample, intent.SpeechDurationMs))
            {
                cleanup = new NearEndCleanupIntents(SpeakerCandidateRetirement.None, _capture.TakePendingTimerForDispose(), default);
                return false;
            }

            NearEndCaptureState.SpeechOrigin speechOrigin = _capture.CurrentSpeechOrigin;
            if (_timeline.ReconcileOnCaptureActive(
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

            turnId = pending.TurnId;
            stepCleanup = new NearEndCleanupIntents(SpeakerCandidateRetirement.None, _capture.TakePendingTimerForDispose(), default);
        }

        cleanup = stepCleanup;
        NearEndDiagnosticsLog.LogPendingCaptureActivated(_logger, turnId, intent.StreamEpoch, intent.StartSample, intent.EndSampleExclusive, intent.Rebased);
        DrainUnfedMainAudioBeforeFeed(ref pendingEnd, ref dataPlaneFaultDetail);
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
        string? dataPlaneFaultDetail = null;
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

                if (TryActivatePendingCaptureOrdered(ref pendingEnd, ref activationCleanup, ref dataPlaneFaultDetail))
                    return;
                if (expired.Plan.PreferEndpointVadStart)
                {
                    // 超时后先按回退起点抢救排空已保留音频，再有意跌落至 BeginDrain 立即收尾，防止采集停摆时永久挂起。
                    TryActivatePendingCaptureOrdered(ref pendingEnd, ref activationCleanup, ref dataPlaneFaultDetail, allowVadFallback: true);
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
                        expiryCleanup = new NearEndCleanupIntents(SpeakerCandidateRetirement.None, _capture.TakePendingTimerForDispose(), default);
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
            if (dataPlaneFaultDetail is not null)
                ReportDataPlaneFault(dataPlaneFaultDetail);
            CompleteFinalization(in pendingEnd);
        }
    }

    private void DrainUnfedMainAudioBeforeFeed(ref NearEndCaptureState.Finalization pendingEnd, ref string? dataPlaneFaultDetail)
    {
        MainAudioObservation observation;
        lock (_stateLock)
        {
            if (_capture.ActiveTurnId == 0 || !_capture.DirectFeed)
                return;

            long startSample = _capture.DirectFeedNextSample;
            long endSample = _timeline.EndSample;
            if (endSample <= startSample
                || !_timeline.TryValidateRange(_timeline.StreamEpoch, startSample, endSample, out AudioSegment range, out long trackGen))
                return;

            observation = new MainAudioObservation(
                _timeline.Generation,
                trackGen,
                range.StreamEpoch,
                range.StartSample,
                range.EndSampleExclusive,
                HasDiscontinuity: false);
        }

        AdvanceFromRecognitionAudioCore(observation, ref pendingEnd, ref dataPlaneFaultDetail);
    }

    private void AdvanceFromRecognitionAudioCore(
        MainAudioObservation observation,
        ref NearEndCaptureState.Finalization pendingEnd,
        ref string? dataPlaneFaultDetail)
    {
        if (observation.EndSample <= observation.StartSample)
            return;

        NearEndCaptureState.FeedDecision feed;
        lock (_stateLock)
            feed = _capture.ReserveFeed(in observation, _timeline.Generation, _timeline.StreamEpoch);

        ExecuteReservedFeed(in feed, observation.TrackGeneration, ref pendingEnd, ref dataPlaneFaultDetail);
    }

    private void ExecuteReservedFeed(
        in NearEndCaptureState.FeedDecision feed,
        long expectedTrackGeneration,
        ref NearEndCaptureState.Finalization pendingEnd,
        ref string? dataPlaneFaultDetail)
    {
        if (!feed.Handled)
            return;

        if (feed.Reservation.IsValid)
        {
            NearEndCaptureState.FeedReservation reservation = feed.Reservation;
            var segment = new AudioSegment(reservation.StreamEpoch, reservation.StartSample, reservation.EndSampleExclusive);
            AudioTrackBounds bounds = _processedTrack.GetBounds();
            bool trackCompatible = bounds.HasData
                && bounds.StreamEpoch == segment.StreamEpoch
                && (expectedTrackGeneration == 0 || bounds.TimelineGeneration == expectedTrackGeneration)
                && segment.EndSampleExclusive <= bounds.EndSampleExclusive;
            if (!trackCompatible)
            {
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

                    dataPlaneFaultDetail ??= "asr-feed-buffer-overrun";
                    if (overrunFinalization.Claimed)
                        pendingEnd = overrunFinalization;
                    return;
                }
            }

            int length = 0;
            Exception? feedError = null;
            bool accepted = false;
            bool attached = false;
            try
            {
                length = checked((int)segment.Length);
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
                dataPlaneFaultDetail ??= attached ? "asr-feed-queue-overflow" : "asr-pending-queue-overflow";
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

        Debug.Assert(!IsStateLockHeld && !_feedGate.IsHeldByCurrentThread);
        if (!TryStopCaptureCore(finalization.TurnId, startCooldown: true, out ActiveCaptureAudioStats stats, out NearEndCleanupIntents cleanup))
            return;

        ExecuteCleanup(in cleanup);
        NearEndDiagnosticsLog.LogCaptureEnded(
            _logger,
            _format,
            finalization.TurnId,
            finalization.SpeechDuration,
            stats.PreRollSource,
            stats.PreRollSamples,
            stats.DirectFeedSamples,
            finalization.Outcome);
        _observer.NotifyNearEndSpeechEnded(finalization.TurnId, finalization.SpeechDuration);
    }

    private bool TryStopCaptureCore(long turnId, bool startCooldown, out ActiveCaptureAudioStats stats, out NearEndCleanupIntents cleanup)
    {
        stats = default;
        cleanup = NearEndCleanupIntents.None;
        lock (_feedGate)
        {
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
                ClearCandidateAndAnchorLocked(out SpeakerCandidateRetirement retirement);
                if (startCooldown)
                    StartCooldown();

                cleanup = new NearEndCleanupIntents(retirement, timerToDispose, PlaybackRestore: default);
                return true;
            }
        }
    }

    private void ReportDataPlaneFault(string detail)
    {
        if (Interlocked.Exchange(ref _dataPlaneFaultReported, 1) != 0)
            return;

        Debug.Assert(!IsStateLockHeld && !_feedGate.IsHeldByCurrentThread);
        _observer.NotifyDataPlaneFault(new AssistantFailure("VBX-CTRL-018", "capacity", "active-near-end-data-plane", detail));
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

        if (!BargeInCapturePlanner.TryBuildPlan(
            in decision,
            _timeline,
            candidateStreamEpoch,
            candidateMainStartSample,
            _options,
            _format,
            out NearEndCapturePlan plan))
        {
            cannotStartOutcome = "failed:missing-decision-timeline:terminal";
            logCannotStart = !string.Equals(_journal.LastCandidateOutcome, cannotStartOutcome, StringComparison.Ordinal);
            _journal.LastCandidateOutcome = cannotStartOutcome;
            ClearCandidatePreservingAnchorLocked(out SpeakerCandidateRetirement retirement);
            cleanup = new NearEndCleanupIntents(retirement, PendingTimerToDispose: null, RestoreDuckingLocked());
            return false;
        }

        ActiveNearEndPreRollSelection selection;
        AudioSegment initialSegment;
        long initialTrackGeneration;
        if (!plan.PreferEndpointVadStart
            && _capture.DirectFeedsInFlight == 0
            && BargeInCapturePlanner.TryResolvePlanSegment(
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
            selection = BargeInCapturePlanner.CreatePendingSelection(in plan, in decision);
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
        if (segment.StreamEpoch != _timeline.StreamEpoch
            || segment.EndSampleExclusive > _timeline.EndSample
            || (_timeline.CandidateStreamEpoch != 0 && _timeline.CandidateStreamEpoch != segment.StreamEpoch))
        {
            return;
        }

        _timeline.ExtendCandidate(segment.StreamEpoch, segment.StartSample, segment.EndSampleExclusive);
        if (_journal.TryPeekActive(out NearEndConfirmationLease lease) && lease.CapturePlan.PreferEndpointVadStart)
        {
            BargeInDecision leaseDecision = lease.Decision;
            if (_timeline.TryGetCandidateStart(in leaseDecision, _options.MaxCandidateAgeSamples, out _, out long onset, out _))
                _journal.RecordVadStart(_timeline.Generation, onset);
        }
    }

    private bool TryGetSpeakerCandidateAnchorLocked(in BargeInDecision decision, long frameEndSampleExclusive, out long anchorSample, out string trigger)
    {
        long deniedFloor = 0;
        bool hasDeniedFloor = _speakerCandidate is not null && _speakerCandidate.TryGetDeniedAnchorFloor(decision.StreamEpoch, out deniedFloor);

        bool dtdEvidence = NearEndDecisionRules.HasNearEndSpeechEvidence(in decision);
        bool vadEvidence = !_timeline.IsCurrentUnowned
            && _timeline.TryGetCandidateStart(in decision, _options.MaxCandidateAgeSamples, out _, out _, out _)
            && _timeline.CandidateEndSample > decision.StartSample
            && _timeline.CandidateStartSample < decision.EndSampleExclusive
            && (!hasDeniedFloor || _timeline.CandidateEndSample > deniedFloor);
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

    private void ClearCandidatePreservingAnchorLocked(out SpeakerCandidateRetirement retirement)
    {
        _speakerCandidate?.Clear();
        retirement = _speakerSession?.ResetDeferred() ?? SpeakerCandidateRetirement.None;
    }

    private void ClearCandidateAndAnchorLocked(out SpeakerCandidateRetirement retirement)
    {
        ClearCandidatePreservingAnchorLocked(out retirement);
        _speakerCandidate?.ClearDeniedAnchor();
    }

    private PlaybackDuckingPolicy.Command RestoreDuckingLocked() => _duckingPolicy?.Restore() ?? PlaybackDuckingPolicy.Command.None;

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