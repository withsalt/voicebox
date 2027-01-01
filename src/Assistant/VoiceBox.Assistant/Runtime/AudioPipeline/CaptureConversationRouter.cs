using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Capabilities.BargeIn.Session.Controllers;
using VoiceBox.Assistant.Capabilities.BargeIn.Session.Models;
using VoiceBox.Assistant.Capabilities.Playback.Controllers;
using VoiceBox.Assistant.Capabilities.Wakeup.Controllers;
using VoiceBox.Assistant.Capabilities.Wakeup.Models;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Assistant.CoreDomain.State;
using VoiceBox.Assistant.Runtime.Context;
using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.VadService;

namespace VoiceBox.Assistant.Runtime.AudioPipeline;

/// <summary>
/// 采集对话路由器：负责唤醒词门控、唤醒后实时段暂存/裁剪、以及基于 <see cref="SerializedVadExecutor"/> 的零拷贝串行 VAD 调度。
/// 彻底消除旧版双队列重复代码，修复启动前门控拦截（BUG-01）与无主播报静默复位卡死（BUG-06）。
/// </summary>
internal sealed class CaptureConversationRouter : IVadExecutionObserver
{
    private const int DefaultMaxDeferredSamples = 48_000 * 2 * 5;

    private readonly RuntimeContext _runtime;
    private readonly WakeupSessionGate? _wakeup;
    private readonly ActiveNearEndConversationView _conversation;
    private readonly PlaybackStartupGuard _playbackStartupGuard;
    private readonly VadIngressBridge _vadIngress;
    private readonly BargeInSessionCoordinator? _nearEnd;
    private readonly PlaybackCoordinator? _playback;
    private readonly SerializedVadExecutor _vadExecutor;
    private readonly ILogger _logger;
    private readonly int _maxDeferredSamples;
    private readonly Lock _wakeupSync = new();
    private readonly Queue<VadLiveSegment> _deferredAfterWakeup = new();

    private bool _hasObservedCaptureTrack;
    private long _nextWakeupSeq;
    private long _nextWakeupFollowUpId;
    private long _pendingInSessionWakeupSeq;
    private AudioSegment _pendingWakeupAnchor;
    private long _deferredAfterWakeupSamples;
    private WakeupFollowUp _activeWakeupFollowUp;
    private long _activeWakeupFollowUpId;
    private bool _hasPendingNearEndObservation;
    private MainAudioObservation _pendingNearEndObservation;

    public CaptureConversationRouter(
        RuntimeContext runtime,
        IVoiceActivityDetectionService vad,
        WakeupSessionGate? wakeup,
        ActiveNearEndConversationView conversation,
        PlaybackStartupGuard playbackStartupGuard,
        VadIngressBridge vadIngress,
        BargeInSessionCoordinator? nearEnd,
        ILogger logger,
        PlaybackCoordinator? playback = null,
        int maxDeferredSamples = 0)
    {
        _runtime = runtime ?? throw new ArgumentNullException(nameof(runtime));
        ArgumentNullException.ThrowIfNull(vad);
        _wakeup = wakeup;
        _conversation = conversation ?? throw new ArgumentNullException(nameof(conversation));
        _playbackStartupGuard = playbackStartupGuard ?? throw new ArgumentNullException(nameof(playbackStartupGuard));
        _vadIngress = vadIngress ?? throw new ArgumentNullException(nameof(vadIngress));
        _nearEnd = nearEnd;
        _playback = playback;
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));

        int halfTrackCapacity = Math.Max(1, runtime.AudioBuffer.Processed.CapacitySamples / 2);
        int configured = maxDeferredSamples > 0 ? maxDeferredSamples : DefaultMaxDeferredSamples;
        _maxDeferredSamples = Math.Min(configured, halfTrackCapacity);
        _vadExecutor = new SerializedVadExecutor(runtime.AudioBuffer, vad, runtime.Assistant, observer: this, maxQueuedLiveSamples: _maxDeferredSamples);
    }

    public void OnProcessedCapture(in ProcessedCaptureHeader header, ReadOnlySpan<float> audio, in AudioWriteResult written)
    {
        if (_runtime.IsStopping || !written.RetainedSegment.IsNonEmpty)
            return;

        bool hadObservedTrack = Volatile.Read(ref _hasObservedCaptureTrack);
        Volatile.Write(ref _hasObservedCaptureTrack, true);
        bool hasDiscontinuity = written.InputDiscontinuity || (written.TimelineReset && hadObservedTrack);

        try
        {
            // BUG-01: InputGate 初始关闭，在进入 Running 并打开门控前直接拦截唤醒词与 VAD 喂帧。
            bool gateOpen = _runtime.InputGate.IsOpen;
            AssistantSnapshot currentSnapshot = _runtime.State.Current;
            bool waitingForWakeWord = currentSnapshot.PublicWakeMode == AssistantWakeMode.WaitingForWakeWord
                || _wakeup?.Mode == AssistantWakeMode.WaitingForWakeWord;
            bool suppressWakeup = _playbackStartupGuard.IsActive
                || _playback?.IsUnownedPlaybackActive == true
                || (!gateOpen && currentSnapshot.Phase != LifecyclePhase.Running)
                || (!gateOpen && waitingForWakeWord);

            var live = new VadLiveSegment(written.RetainedSegment, written.TimelineGeneration, hasDiscontinuity);
            if (_wakeup is not null && !suppressWakeup)
            {
                if (gateOpen && _conversation.IsIdleWithoutCandidate && Volatile.Read(ref _activeWakeupFollowUpId) == 0)
                {
                    WakeupTimeoutDecision timeout = _wakeup.CheckIdleTimeout();
                    if (timeout.ModeChanged)
                    {
                        var timeoutDecision = new WakeupAudioDecision(
                            WakeupAudioRoute.WakeDetectorOnly,
                            AudioSegment.Empty,
                            AudioSegment.Empty,
                            null,
                            WakeupTriggerKind.None,
                            timeout.OldMode,
                            timeout.NewMode,
                            true);
                        _ = _runtime.Control.TryEnqueueCritical(ControlMessage.WakeupObserved(timeoutDecision));
                    }
                }

                WakeupAudioDecision decision = _wakeup.OnAudio(in header, audio);
                if (decision.TriggerKind == WakeupTriggerKind.InSessionWakeup)
                {
                    HandleInSessionWakeupDetected(decision, in live);
                    return;
                }

                if (decision.ModeChanged || decision.Wakeup is not null)
                {
                    if (!_runtime.Control.TryEnqueueCritical(ControlMessage.WakeupObserved(decision)))
                        return;
                }

                if (decision.Route != WakeupAudioRoute.Conversation)
                {
                    MarkNonConversationRoute();
                    return;
                }

                if (decision.TriggerKind == WakeupTriggerKind.InitialWakeup)
                {
                    WakeupFollowUp followUp = CreateWakeupFollowUp(decision, decision.WakeAnchor, decision.MatchedUserId);
                    RunOrEnqueueInitialWakeup(decision.ReplaySegment, decision.WakeAnchor, decision.MatchedUserId, followUp, decision.PostWakeGuardEndSample);
                    return;
                }
            }
            else if (_wakeup is not null && waitingForWakeWord && _playback?.IsUnownedPlaybackActive != true)
            {
                MarkNonConversationRoute();
                return;
            }

            bool deferred;
            lock (_wakeupSync)
            {
                if (_pendingInSessionWakeupSeq != 0)
                {
                    EnqueueDeferredAfterWakeupLocked(in live);
                    deferred = true;
                }
                else
                {
                    deferred = false;
                }
            }

            if (deferred)
                return;

            ReadOnlySpan<float> retainedDirect = written.TruncatedToCapacity ? audio.Slice(audio.Length - (int)written.RetainedSegment.Length) : audio;
            _vadExecutor.SubmitLiveSegment(in live, retainedDirect);
        }
        catch (ObjectDisposedException ex) when (_runtime.IsStopping)
        {
            _logger.LogDebug(ex, "忽略停止过程中的输入音频回调。");
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "输入音频处理失败, 已跳过当前音频块。");
        }
    }

    public void ResetVad() => _vadExecutor.SubmitReset(runInlineIfIdle: false, coalesceDuplicate: false);

    public void CompleteInSessionWakeup(
        long wakeupSequence,
        AudioSegment replaySegment,
        AudioSegment wakeAnchor,
        long replayToken = 0,
        string? wakeupUserId = null,
        string? wakeupKeyword = null,
        TimeSpan wakeupDuration = default,
        long wakeEndSample = 0,
        long wakeupGeneration = 0,
        long postWakeGuardEndSample = 0)
    {
        if (wakeupSequence <= 0)
        {
            if (replayToken != 0)
                _vadIngress.ReleaseWakeupReplayMute(replayToken);
            return;
        }

        bool releaseMute = false;
        bool scheduleBackgroundDrain = false;
        List<long>? droppedTokens = null;

        lock (_wakeupSync)
        {
            if (_pendingInSessionWakeupSeq != wakeupSequence)
            {
                releaseMute = replayToken != 0;
            }
            else
            {
                _pendingInSessionWakeupSeq = 0;
                AudioSegment effectiveAnchor = wakeAnchor.IsValid ? wakeAnchor : _pendingWakeupAnchor;
                _pendingWakeupAnchor = AudioSegment.Empty;

                if (_runtime.IsStopping)
                {
                    _deferredAfterWakeup.Clear();
                    _deferredAfterWakeupSamples = 0;
                    releaseMute = replayToken != 0;
                }
                else
                {
                    WakeupFollowUp followUp = CreateWakeupFollowUpLocked(
                        wakeupKeyword,
                        wakeupDuration,
                        wakeupUserId,
                        effectiveAnchor,
                        wakeEndSample,
                        wakeupGeneration);
                    VadLiveSegment[] trailing = [];
                    if (_deferredAfterWakeup.Count > 0)
                    {
                        trailing = _deferredAfterWakeup.ToArray();
                        _deferredAfterWakeup.Clear();
                        _deferredAfterWakeupSamples = 0;
                    }

                    // 在持有 _wakeupSync 期间完成纯内存原子入队，防止解锁后音频回调新帧插队至重放与尾随段之前引发乱序断层。
                    var request = new VadReplayRequest(replaySegment, effectiveAnchor, replayToken, wakeupUserId, followUp, postWakeGuardEndSample);
                    _vadExecutor.EnqueueReplayDeferred(in request, trailing, dropStaleQueuedWork: true, out scheduleBackgroundDrain, out droppedTokens);
                }
            }
        }

        if (releaseMute)
            _vadIngress.ReleaseWakeupReplayMute(replayToken);

        _vadExecutor.CompleteDeferredSubmission(scheduleBackgroundDrain, droppedTokens);
    }

    public void CancelPendingInSessionWakeup(long wakeupSequence)
    {
        if (wakeupSequence <= 0)
            return;

        bool scheduleBackgroundDrain = false;
        lock (_wakeupSync)
        {
            if (_pendingInSessionWakeupSeq != wakeupSequence)
                return;

            _pendingInSessionWakeupSeq = 0;
            _pendingWakeupAnchor = AudioSegment.Empty;
            if (_deferredAfterWakeup.Count > 0)
            {
                VadLiveSegment[] deferred = _deferredAfterWakeup.ToArray();
                _deferredAfterWakeup.Clear();
                _deferredAfterWakeupSamples = 0;
                _vadExecutor.EnqueueLiveSegmentsDeferred(deferred, out scheduleBackgroundDrain);
            }
        }

        _vadExecutor.CompleteDeferredSubmission(scheduleBackgroundDrain);
    }

    public void ResetState()
    {
        lock (_wakeupSync)
        {
            _pendingInSessionWakeupSeq = 0;
            _pendingWakeupAnchor = AudioSegment.Empty;
            _deferredAfterWakeup.Clear();
            _deferredAfterWakeupSamples = 0;
            Volatile.Write(ref _hasObservedCaptureTrack, false);
        }

        _vadExecutor.ResetState();
    }

    bool IVadExecutionObserver.IsReplayCurrent(long replayToken) => _vadIngress.IsWakeupReplayTokenCurrent(replayToken);

    void IVadExecutionObserver.OnBeforeVadReset()
    {
        ClearActiveWakeupFollowUp();
        _vadIngress.ResetForVadReset();
        _nearEnd?.ObserveEndpointVadReset();
    }

    void IVadExecutionObserver.OnDiscontinuityReset()
    {
        ClearActiveWakeupFollowUp();
        bool shouldNotifyControl = _vadIngress.ResetForCaptureDiscontinuity();
        if (shouldNotifyControl && !_runtime.Control.TryEnqueueCritical(ControlMessage.CaptureDiscontinuity()))
            _vadIngress.ReleaseCaptureDiscontinuitySchedule();

        _nearEnd?.ObserveEndpointVadReset();
    }

    bool IVadExecutionObserver.TryBeginReplay(in VadReplayRequest request, in AudioSegment effectiveReplay, out WakeupFollowUp boundFollowUp)
    {
        bool hasReplayAudio = effectiveReplay.IsNonEmpty;
        WakeupFollowUp followUp = request.FollowUp;
        if (followUp.IsValid)
        {
            long replayStartSample = hasReplayAudio
                ? effectiveReplay.StartSample
                : request.WakeAnchor.IsValid
                    ? Math.Max(request.WakeAnchor.EndSampleExclusive, request.PostWakeGuardEndSample)
                    : 0;
            followUp = followUp with { ReplayStartSample = replayStartSample };
        }

        return _vadIngress.TryBeginWakeupReplay(request.ReplayToken, authorizeReplay: hasReplayAudio, request.WakeupUserId, followUp, out boundFollowUp);
    }

    void IVadExecutionObserver.OnReplayFeedEnded(long replayToken) => _vadIngress.EndWakeupReplay();

    void IVadExecutionObserver.OnReplayCompleted(in VadReplayRequest request, in AudioSegment effectiveReplay, in WakeupFollowUp boundFollowUp)
    {
        if (effectiveReplay.IsNonEmpty)
            ArmActiveWakeupFollowUp(boundFollowUp, effectiveReplay.StreamEpoch, effectiveReplay.EndSampleExclusive);
        else if (request.WakeAnchor.IsValid)
            ArmActiveWakeupFollowUp(boundFollowUp, request.WakeAnchor.StreamEpoch, request.WakeAnchor.EndSampleExclusive);
        else if (boundFollowUp.IsValid)
            _vadIngress.ClearWakeupFollowUp(boundFollowUp.Id);
    }

    void IVadExecutionObserver.OnReplayDropped(long replayToken) => _vadIngress.ReleaseWakeupReplayMute(replayToken);

    VadLiveFeedDirective IVadExecutionObserver.EvaluateLiveFeed(in VadLiveSegment segment)
    {
        bool suppressedByStartupGuard = _playbackStartupGuard.IsActive;
        // BUG-06: 仅在非活跃播放期打断时由无主播报中断普通监听，严禁干扰已激活的 playback barge-in。
        bool activePlaybackBargeIn = _nearEnd?.HasActiveCapture == true || _runtime.State.Current.ActiveTurn.IsPlaybackBargeIn;
        bool suppressedByUnownedPlayback = !_runtime.IsStopping && _playback?.IsUnownedPlaybackActive == true && !activePlaybackBargeIn;

        // BUG-06: 无主播报抑制优先于 InputGate 关闸判断，确保 ASR 收尾阶段（InputGate 已关）仍可发送 CaptureInterrupted 终止卡死回合。
        if (suppressedByUnownedPlayback)
        {
            ClearActiveWakeupFollowUp();
            if (_nearEnd is not null && _runtime.InputGate.IsOpen)
            {
                AudioSegment suppressedSeg = segment.Segment;
                _ = _nearEnd.ObserveRecognitionAudio(in suppressedSeg, segment.TrackGeneration, segment.HasDiscontinuity);
            }

            return VadLiveFeedDirective.SkipAndInterruptCapture;
        }

        if (!_runtime.InputGate.IsOpen)
        {
            ClearActiveWakeupFollowUp();
            return segment.HasDiscontinuity ? VadLiveFeedDirective.SkipAndDiscontinuityReset : VadLiveFeedDirective.SkipAndResetVad;
        }

        if (suppressedByStartupGuard)
        {
            ClearActiveWakeupFollowUp();
            if (_nearEnd is not null)
            {
                AudioSegment suppressedSeg = segment.Segment;
                MainAudioObservation observation = _nearEnd.ObserveRecognitionAudio(in suppressedSeg, segment.TrackGeneration, segment.HasDiscontinuity);
                if (_nearEnd.HasActiveCapture)
                    _nearEnd.AdvanceFromRecognitionAudio(observation);
            }

            return segment.HasDiscontinuity ? VadLiveFeedDirective.SkipAndDiscontinuityReset : VadLiveFeedDirective.SkipAndResetVad;
        }

        if (_wakeup is not null && _wakeup.Mode == AssistantWakeMode.WaitingForWakeWord)
        {
            ClearActiveWakeupFollowUp();
            return segment.HasDiscontinuity ? VadLiveFeedDirective.SkipAndDiscontinuityReset : VadLiveFeedDirective.SkipAndResetVad;
        }

        return VadLiveFeedDirective.Feed;
    }

    void IVadExecutionObserver.OnCaptureInterruptedAfterReset()
    {
        ClearActiveWakeupFollowUp();
        _nearEnd?.ObserveEndpointVadReset();
        _vadIngress.ResetForUnownedPlaybackInterruption();
    }

    void IVadExecutionObserver.OnBeforeLiveFeed(in VadLiveSegment segment)
    {
        if (_nearEnd is null)
            return;

        _nearEnd.BeginEndpointObservation();
        try
        {
            AudioSegment audioSeg = segment.Segment;
            _pendingNearEndObservation = _nearEnd.ObserveRecognitionAudio(in audioSeg, segment.TrackGeneration, segment.HasDiscontinuity);
            _hasPendingNearEndObservation = true;
        }
        catch
        {
            _hasPendingNearEndObservation = false;
            _nearEnd.CompleteEndpointObservation();
            throw;
        }
    }

    void IVadExecutionObserver.OnAfterLiveFeed(in VadLiveSegment segment, bool fed)
    {
        if (_hasPendingNearEndObservation)
        {
            _hasPendingNearEndObservation = false;
            try
            {
                _nearEnd!.AdvanceFromRecognitionAudio(_pendingNearEndObservation);
            }
            finally
            {
                _nearEnd!.CompleteEndpointObservation();
            }
        }

        if (fed)
            TryExpireActiveWakeupFollowUp(segment.Segment.StreamEpoch, segment.Segment.EndSampleExclusive);
    }

    void IVadExecutionObserver.OnStateCleared()
    {
        ClearActiveWakeupFollowUp();
        _vadIngress.ResetForVadReset();
        _vadIngress.ClearWakeupFollowUp();
        _vadIngress.ReleaseWakeupReplayMute();
    }

    private void HandleInSessionWakeupDetected(WakeupAudioDecision decision, in VadLiveSegment triggerLive)
    {
        long wakeupSeq;
        lock (_wakeupSync)
        {
            wakeupSeq = ++_nextWakeupSeq;
            _pendingInSessionWakeupSeq = wakeupSeq;
            _pendingWakeupAnchor = decision.WakeAnchor;
            // 保留触发帧在暂存队列中：控制面拒收时完整恢复连续流，确认接纳时由 TryClipTrailingSegment 按 wakeAnchor 裁掉。
            EnqueueDeferredAfterWakeupLocked(in triggerLive);
        }

        if (!_runtime.Control.TryEnqueueCritical(ControlMessage.WakeupObserved(decision, wakeupSeq)))
            CancelPendingInSessionWakeup(wakeupSeq);
    }

    private void MarkNonConversationRoute()
    {
        lock (_wakeupSync)
        {
            if (_pendingInSessionWakeupSeq != 0)
                return;
        }

        _vadExecutor.SubmitReset(runInlineIfIdle: true, coalesceDuplicate: true);
    }

    private void RunOrEnqueueInitialWakeup(
        AudioSegment replaySegment,
        AudioSegment wakeAnchor,
        string? wakeupUserId,
        WakeupFollowUp followUp,
        long postWakeGuardEndSample)
    {
        lock (_wakeupSync)
        {
            _pendingInSessionWakeupSeq = 0;
            _pendingWakeupAnchor = AudioSegment.Empty;
            _deferredAfterWakeup.Clear();
            _deferredAfterWakeupSamples = 0;
        }

        var request = new VadReplayRequest(replaySegment, wakeAnchor, ReplayToken: 0, wakeupUserId, followUp, postWakeGuardEndSample);
        _vadExecutor.SubmitReplay(in request, trailingSegments: default, runInlineIfIdle: true, dropStaleQueuedWork: true);
    }

    private void EnqueueDeferredAfterWakeupLocked(in VadLiveSegment item)
    {
        _deferredAfterWakeup.Enqueue(item);
        _deferredAfterWakeupSamples += item.Segment.Length;
        while (_deferredAfterWakeupSamples > _maxDeferredSamples && _deferredAfterWakeup.Count > 1)
        {
            VadLiveSegment dropped = _deferredAfterWakeup.Dequeue();
            _deferredAfterWakeupSamples -= dropped.Segment.Length;
        }
    }

    private WakeupFollowUp CreateWakeupFollowUp(WakeupAudioDecision decision, AudioSegment anchor, string? wakeupUserId)
    {
        if (decision.Wakeup is not { } wakeup)
            return default;

        lock (_wakeupSync)
        {
            return CreateWakeupFollowUpLocked(
                wakeup.Keyword,
                TimeSpan.FromMilliseconds(Math.Max(0, wakeup.DurationMs)),
                wakeupUserId,
                anchor,
                decision.WakeEndSample,
                decision.WakeupGeneration);
        }
    }

    private WakeupFollowUp CreateWakeupFollowUpLocked(
        string? keyword,
        TimeSpan duration,
        string? userId,
        AudioSegment anchor,
        long wakeEndSample,
        long wakeupGeneration)
    {
        if (_wakeup is null || string.IsNullOrWhiteSpace(keyword) || !anchor.IsValid || _wakeup.FollowUpWindowSamples <= 0)
            return default;

        long id = ++_nextWakeupFollowUpId;
        long effectiveGeneration = wakeupGeneration > 0 ? wakeupGeneration : id;
        long effectiveWakeEnd = wakeEndSample > 0 ? Math.Min(wakeEndSample, anchor.EndSampleExclusive) : anchor.EndSampleExclusive;
        long deadline = checked(effectiveWakeEnd + _wakeup.FollowUpWindowSamples);
        long seamlessAuthEnd = checked(effectiveWakeEnd + _wakeup.SeamlessAuthWindowSamples);
        return new WakeupFollowUp(
            id,
            effectiveGeneration,
            AdmissionEpoch: 0,
            keyword,
            duration,
            userId,
            anchor.StreamEpoch,
            effectiveWakeEnd,
            deadline,
            seamlessAuthEnd);
    }

    private void ArmActiveWakeupFollowUp(WakeupFollowUp followUp, long currentStreamEpoch, long currentEndSampleExclusive)
    {
        if (!followUp.IsValid || _runtime.IsStopping)
            return;

        _activeWakeupFollowUp = followUp;
        Volatile.Write(ref _activeWakeupFollowUpId, followUp.Id);
        TryExpireActiveWakeupFollowUp(currentStreamEpoch, currentEndSampleExclusive);
    }

    private void ClearActiveWakeupFollowUp()
    {
        if (!_activeWakeupFollowUp.IsValid)
        {
            Volatile.Write(ref _activeWakeupFollowUpId, 0);
            return;
        }

        long id = _activeWakeupFollowUp.Id;
        _activeWakeupFollowUp = default;
        Volatile.Write(ref _activeWakeupFollowUpId, 0);
        _vadIngress.ClearWakeupFollowUp(id);
    }

    private void TryExpireActiveWakeupFollowUp(long streamEpoch, long endSampleExclusive)
    {
        if (!_activeWakeupFollowUp.IsValid)
            return;

        if (_activeWakeupFollowUp.StreamEpoch != streamEpoch)
        {
            ClearActiveWakeupFollowUp();
            return;
        }

        if (endSampleExclusive < _activeWakeupFollowUp.DeadlineSample)
            return;

        if (_vadIngress.IsInSpeechAtOrBefore(_activeWakeupFollowUp.DeadlineSample))
            return;

        WakeupFollowUp expired = _activeWakeupFollowUp;
        _activeWakeupFollowUp = default;
        Volatile.Write(ref _activeWakeupFollowUpId, 0);
        _vadIngress.ClearWakeupFollowUp(expired.Id);
        _ = _runtime.Control.TryEnqueueCritical(ControlMessage.WakeupFollowUpExpired(expired));
    }
}
