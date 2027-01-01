using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Capabilities.BargeIn.Session.Controllers;
using VoiceBox.Assistant.Capabilities.Recognition.Controllers;
using VoiceBox.Assistant.Capabilities.TurnBoundary.Buffering;
using VoiceBox.Assistant.Capabilities.TurnBoundary.Controllers;
using VoiceBox.Assistant.Capabilities.TurnBoundary.Models;
using VoiceBox.Assistant.Capabilities.Wakeup.Policies;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Assistant.CoreDomain.State;
using VoiceBox.Assistant.Runtime.Context;
using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.VadService.Models;

namespace VoiceBox.Assistant.Runtime.AudioPipeline;

/// <summary>
/// 音频回调侧回合边界桥接器：组合 <see cref="UtteranceSegmentBuffer"/> 与 <see cref="WakeupReplayGate"/>。
/// - 彻底删除 <c>HasPendingListeningProjection</c> 伪投影状态；
/// - <see cref="ResetForVadReset"/> 原子递增 <see cref="AdmissionEpoch"/> 并清空直通与缓存（修复 BUG-14(①)）；
/// - <see cref="OnSpeechEnded"/> 调用原子 <see cref="BargeInSessionCoordinator.TryObserveEndpointSpeechEnded"/> 根除 TOCTOU（修复 BUG-14(③)）；
/// - <see cref="ResetForUnownedPlaybackInterruption"/> 向控制通道上送 <see cref="ControlMessageKind.CaptureInterrupted"/>（修复 BUG-06）。
/// </summary>
internal sealed class VadIngressBridge
{
    private readonly ControlChannel _control;
    private readonly StateStore _stateStore;
    private readonly BargeInSessionCoordinator? _nearEnd;
    private readonly VadSpeakerGate _speakerGate;
    private readonly AudioTrack? _processedTrack;
    private readonly PcmFormat _audioFormat;
    private readonly UtteranceSegmentBuffer _buffer = new();
    private readonly WakeupReplayGate _replayGate = new();
    private readonly Lock _sync = new();

    private RecognitionSession? _attachedSession;
    private long _utteranceId;
    private bool _inSpeech;
    private bool _currentSpeechStartedOnReplay;
    private long _currentSpeechDetectionSample;
    private long _speechAdmissionEpoch;
    private long _pendingCaptureInterruptEpoch;
    private int _speechAudioDrainScheduled;
    private int _captureDiscontinuityPending;
    private long _pendingOnsetRecoveryUtteranceId;
    private long _pendingOnsetRecoveryOriginalStart;
    private long _pendingOnsetRecoveryStart;

    public VadIngressBridge(
        ControlChannel control,
        StateStore stateStore,
        BargeInSessionCoordinator? nearEnd,
        VadSpeakerGate speakerGate,
        AudioTrack? processedTrack = null,
        PcmFormat audioFormat = default)
    {
        _control = control ?? throw new ArgumentNullException(nameof(control));
        _stateStore = stateStore ?? throw new ArgumentNullException(nameof(stateStore));
        _nearEnd = nearEnd;
        _speakerGate = speakerGate ?? throw new ArgumentNullException(nameof(speakerGate));
        _processedTrack = processedTrack;
        _audioFormat = audioFormat;
    }

    public long AdmissionEpoch => Volatile.Read(ref _speechAdmissionEpoch);

    public bool IsInSpeech
    {
        get { lock (_sync) return _inSpeech; }
    }

    public bool IsInSpeechAtOrBefore(long deadlineSample)
    {
        lock (_sync)
            return _inSpeech && (_currentSpeechStartedOnReplay || _currentSpeechDetectionSample <= deadlineSample);
    }

    public void BeginWakeupReplay(string? wakeupReplayUserId = null, WakeupFollowUp wakeupFollowUp = default)
        => _ = TryBeginWakeupReplay(expectedReplayToken: 0, authorizeReplay: true, wakeupReplayUserId, wakeupFollowUp, out _);

    public bool IsWakeupReplayTokenCurrent(long replayToken)
    {
        if (replayToken <= 0)
            return true;

        lock (_sync)
            return _replayGate.IsTokenCurrent(replayToken);
    }

    public bool TryBeginWakeupReplay(
        long expectedReplayToken,
        bool authorizeReplay,
        string? wakeupReplayUserId,
        WakeupFollowUp wakeupFollowUp,
        out WakeupFollowUp boundFollowUp)
    {
        lock (_sync)
        {
            return _replayGate.TryBeginReplay(
                expectedReplayToken,
                _speechAdmissionEpoch,
                authorizeReplay,
                wakeupReplayUserId,
                in wakeupFollowUp,
                out boundFollowUp);
        }
    }

    /// <summary>
    /// VAD 重置时原子清除会话内语音态、直通挂接与滞留分段，并单调推进 <see cref="AdmissionEpoch"/>（修复 BUG-14(①)）。
    /// 不干扰待执行的新唤醒静音令牌。
    /// </summary>
    public void ResetForVadReset()
    {
        lock (_sync)
        {
            ResetLocalSpeechLocked();
            _buffer.ClearAll();
            Interlocked.Increment(ref _speechAdmissionEpoch);
        }
    }

    /// <summary>
    /// 无主播报（宿主主动播报等）重置 VAD 时原子推进代次，并在存在活跃采集/识别回合时通知控制面优雅收敛至 Idle（修复 BUG-06）。
    /// 连续受抑制帧在无新增采集态时不重复推进代次，避免覆盖尚未被控制面消费的 <see cref="ControlMessageKind.CaptureInterrupted"/>。
    /// </summary>
    public void ResetForUnownedPlaybackInterruption()
    {
        if (_nearEnd?.HasActiveCapture == true || _stateStore.Current.ActiveTurn.IsPlaybackBargeIn)
            return;

        long newEpoch;
        lock (_sync)
        {
            AssistantSnapshot snapshot = _stateStore.Current;
            if (snapshot.ActiveTurn.IsPlaybackBargeIn || _nearEnd?.HasActiveCapture == true)
                return;

            bool wasActiveCapture = _inSpeech || _buffer.HasDirectSink || _buffer.Count > 0;
            AssistantState state = snapshot.ConversationState;
            bool shouldNotifyControl = wasActiveCapture || state is AssistantState.Listening or AssistantState.Recognizing;
            if (!shouldNotifyControl)
                return;

            // Coalesce repeated suppressed frames while CaptureInterrupted for the current epoch is still in flight.
            if (!wasActiveCapture && _pendingCaptureInterruptEpoch == _speechAdmissionEpoch && _pendingCaptureInterruptEpoch > 0)
                return;

            ResetLocalSpeechLocked();
            _buffer.ClearAll();
            newEpoch = Interlocked.Increment(ref _speechAdmissionEpoch);
            _pendingCaptureInterruptEpoch = newEpoch;
        }

        if (!_control.TryEnqueueCritical(ControlMessage.CaptureInterrupted(newEpoch)))
            ReleaseCaptureInterruptSchedule(newEpoch);
    }

    public void ReleaseCaptureInterruptSchedule(long admissionEpoch)
    {
        lock (_sync)
        {
            if (admissionEpoch <= 0 || _pendingCaptureInterruptEpoch == admissionEpoch)
                _pendingCaptureInterruptEpoch = 0;
        }
    }

    public void ClearWakeupFollowUp(long followUpId = 0)
    {
        lock (_sync)
            _replayGate.ClearFollowUp(followUpId);
    }

    public void ReleaseWakeupReplayMute(long expectedReplayToken = 0)
    {
        lock (_sync)
            _replayGate.ReleaseMute(expectedReplayToken);
    }

    public void EndWakeupReplay()
    {
        lock (_sync)
            _replayGate.EndReplay();
    }

    public void OnSpeechStarted(object? sender, VadSpeechEventArgs e)
    {
        AssistantSnapshot current = _stateStore.Current;
        AssistantState currentState = current.ConversationState;
        bool activeCapture = _nearEnd?.HasActiveCapture == true;

        long admissionEpoch;
        long utteranceId;
        bool wakeupReplayAuthorized;
        string? wakeupReplayUserId;
        WakeupFollowUp? wakeupFollowUp;
        bool shouldAttemptOnsetRecovery = false;
        WakeupFollowUp recoveryFollowUp = default;

        lock (_sync)
        {
            if (_replayGate.IsMuted)
                return;

            admissionEpoch = _speechAdmissionEpoch;
            utteranceId = ++_utteranceId;
            _inSpeech = true;
            _attachedSession = null;
            _buffer.ClearDirectSink();
            ClearPendingOnsetRecoveryLocked();

            AudioSegment speechSeg = e.SpeechSegment;
            WakeupReplayAuthorization auth = _replayGate.EvaluateOnSpeechStarted(admissionEpoch, in speechSeg);
            _currentSpeechStartedOnReplay = auth.StartedOnReplay;
            // 以 VAD 检测端点样本判定随访窗，避免 pre-speech padding 将晚于截止线的语音起音拉回窗内误判。
            _currentSpeechDetectionSample = speechSeg.EndSampleExclusive;
            wakeupReplayAuthorized = auth.WakeupReplayAuthorized;
            wakeupReplayUserId = auth.AuthorizedUserId;
            wakeupFollowUp = auth.MatchedFollowUp;

            if (!activeCapture
                && currentState == AssistantState.Idle
                && wakeupFollowUp is { IsValid: true } pending
                && speechSeg.StreamEpoch == pending.StreamEpoch
                && pending.ReplayStartSample > 0
                && speechSeg.StartSample == pending.ReplayStartSample)
            {
                shouldAttemptOnsetRecovery = true;
                recoveryFollowUp = pending;
            }
        }

        AudioSegment effectiveSpeechSegment = e.SpeechSegment;
        if (shouldAttemptOnsetRecovery && _processedTrack is not null && _audioFormat.IsValid)
        {
            long recoveredStart = WakeupOnsetRecovery.RecoverStartSample(
                _processedTrack,
                in recoveryFollowUp,
                e.SpeechSegment,
                _audioFormat.SampleRate,
                _audioFormat.Channels);
            if (recoveredStart < e.SpeechSegment.StartSample)
            {
                lock (_sync)
                {
                    if (!_replayGate.IsMuted && _speechAdmissionEpoch == admissionEpoch && _utteranceId == utteranceId && _inSpeech)
                    {
                        _pendingOnsetRecoveryUtteranceId = utteranceId;
                        _pendingOnsetRecoveryOriginalStart = e.SpeechSegment.StartSample;
                        _pendingOnsetRecoveryStart = recoveredStart;
                        effectiveSpeechSegment = new AudioSegment(e.SpeechSegment.StreamEpoch, recoveredStart, e.SpeechSegment.EndSampleExclusive);
                    }
                }
            }
        }

        AssistantSnapshot latest = _stateStore.Current;
        bool activeCaptureNow = activeCapture || _nearEnd?.HasActiveCapture == true;
        bool handledByPlaybackBargeIn = activeCaptureNow || latest.ActiveTurn.IsPlaybackBargeIn;
        if (latest.ConversationState == AssistantState.Speaking || handledByPlaybackBargeIn)
        {
            try { _nearEnd?.ObserveEndpointSpeechStarted(effectiveSpeechSegment); }
            catch { }
        }

        _ = _control.TryEnqueueCritical(
            ControlMessage.SpeechStarted(handledByPlaybackBargeIn, admissionEpoch, wakeupReplayAuthorized, utteranceId, wakeupReplayUserId, wakeupFollowUp));
    }

    public void OnSpeaking(object? sender, VadSpeechEventArgs e)
    {
        AudioSegment segment = e.ChunkSegment;
        if (!segment.IsNonEmpty || _replayGate.IsMuted)
            return;

        AssistantSnapshot snapshot = _stateStore.Current;
        bool isPlaybackBargeIn = snapshot.ActiveTurn.IsPlaybackBargeIn;
        bool activeNearEndCapture = _nearEnd?.HasActiveCapture == true;
        if (snapshot.ConversationState == AssistantState.Speaking || isPlaybackBargeIn || activeNearEndCapture)
        {
            try { _nearEnd?.ObserveEndpointSpeechSegment(in segment); }
            catch { }
        }

        if (activeNearEndCapture || isPlaybackBargeIn)
            return;

        RecognitionSession? directSession = null;
        bool directAttempted;
        bool directOverflow;
        bool deferredOverflow;

        lock (_sync)
        {
            if (_replayGate.IsMuted)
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

            _ = _buffer.TryWriteOrBuffer(
                _speechAdmissionEpoch,
                _utteranceId,
                _inSpeech,
                in segment,
                out directAttempted,
                out directOverflow,
                out deferredOverflow,
                out _);
            if (directOverflow)
                directSession = _attachedSession;
        }

        if (directOverflow && directSession is not null)
        {
            ReportRecognitionOverflow(directSession);
            return;
        }

        if (directAttempted)
            return;

        if (deferredOverflow)
        {
            _control.TryTerminate(new AssistantFailure("VBX-CTRL-007", "capacity", "speech-audio-data-plane", "deferred-speaking-overflow"));
            return;
        }

        ScheduleDeferredSpeakingDrain();
    }

    public void OnSpeechEnded(object? sender, VadSpeechEventArgs e)
    {
        TimeSpan duration = e.Duration;
        long admissionEpoch;
        long utteranceId;
        lock (_sync)
        {
            if (_replayGate.IsMuted)
                return;

            admissionEpoch = _speechAdmissionEpoch;
            utteranceId = _utteranceId;
            ResetLocalSpeechLocked();
        }

        // BUG-14(③): 原子裁决端点归属（同锁判断活跃采集或登记无主端点），彻底消除竞态窗口并隔离回调异常。
        bool endpointObservationApplied = false;
        if (_nearEnd is not null)
        {
            try { endpointObservationApplied = _nearEnd.TryObserveEndpointSpeechEnded(); }
            catch { endpointObservationApplied = false; }
        }
        if (endpointObservationApplied)
        {
            if (_speakerGate.HasActiveCandidate)
                _ = _control.TryEnqueueCritical(ControlMessage.SpeechEnded(duration, endpointObservationApplied: true, admissionEpoch, utteranceId));
            return;
        }

        _ = _control.TryEnqueueCritical(ControlMessage.SpeechEnded(duration, endpointObservationApplied: false, admissionEpoch, utteranceId));
    }

    /// <summary>
    /// 原子排空指定 (<paramref name="admissionEpoch"/>, <paramref name="utteranceId"/>) 的预准入语段至识别会话，并切换为直通汇聚。
    /// 若通道溢出则上送 VBX-CTRL-020 并返回 false。
    /// </summary>
    public bool AttachDirectSession(RecognitionSession session, long admissionEpoch, long utteranceId)
    {
        ArgumentNullException.ThrowIfNull(session);
        if (session.IsClosing)
            return true;

        bool ok;
        lock (_sync)
        {
            ok = _buffer.AttachDirectSink(
                session,
                session.TurnId,
                admissionEpoch,
                utteranceId,
                _speechAdmissionEpoch,
                _utteranceId,
                _inSpeech,
                session.IsClosing);
            if (ok && _buffer.HasDirectSink && _buffer.DirectOwnerTurnId == session.TurnId)
                _attachedSession = session;
        }

        if (!ok)
        {
            ReportRecognitionOverflow(session);
            return false;
        }

        return true;
    }

    public void ClearDirectSession(long turnId = 0)
    {
        lock (_sync)
        {
            _buffer.ClearDirectSink(turnId);
            if (turnId == 0 || _attachedSession?.TurnId == turnId)
                _attachedSession = null;
        }
    }

    public bool TryReadAdmittedSegment(long maxUtteranceId, out AudioSegment segment)
    {
        lock (_sync)
            return _buffer.TryReadAdmitted(_speechAdmissionEpoch, maxUtteranceId, out segment);
    }

    public bool HasDeferredSpeakingAudioFor(long maxUtteranceId)
    {
        lock (_sync)
            return _buffer.HasDeferredFor(_speechAdmissionEpoch, maxUtteranceId);
    }

    public void ReleaseAudioDrainSchedule() => Interlocked.Exchange(ref _speechAudioDrainScheduled, 0);

    public void ScheduleDeferredSpeakingDrain()
    {
        if (Interlocked.Exchange(ref _speechAudioDrainScheduled, 1) != 0)
            return;

        if (!_control.TryEnqueueCritical(ControlMessage.SpeechAudioAvailable()))
            Interlocked.Exchange(ref _speechAudioDrainScheduled, 0);
    }

    public bool IsCurrentAdmissionEpoch(long admissionEpoch) => admissionEpoch == AdmissionEpoch;

    public long ResetAfterWakeupInterrupt(bool muteUntilWakeupReplay = false)
    {
        lock (_sync)
        {
            ResetLocalSpeechLocked();
            _buffer.ClearAll();
            Interlocked.Increment(ref _speechAdmissionEpoch);
            return _replayGate.ResetForWakeupInterrupt(muteUntilWakeupReplay);
        }
    }

    public bool ResetForCaptureDiscontinuity()
    {
        lock (_sync)
        {
            if (!_replayGate.TryResetForDiscontinuity())
                return false;

            ResetLocalSpeechLocked();
            _buffer.ClearAll();
            Interlocked.Increment(ref _speechAdmissionEpoch);
        }

        return Interlocked.Exchange(ref _captureDiscontinuityPending, 1) == 0;
    }

    public void ReleaseCaptureDiscontinuitySchedule() => Interlocked.Exchange(ref _captureDiscontinuityPending, 0);

    private void ResetLocalSpeechLocked()
    {
        _inSpeech = false;
        _currentSpeechStartedOnReplay = false;
        _currentSpeechDetectionSample = 0;
        _attachedSession = null;
        _buffer.ClearDirectSink();
        ClearPendingOnsetRecoveryLocked();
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
        _control.TryTerminate(new AssistantFailure("VBX-CTRL-020", "capacity", "recognition-audio-data-plane", reason));
    }
}
