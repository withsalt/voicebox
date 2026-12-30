using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Modules.AudioFrontend.Contracts;
using VoiceBox.Assistant.Modules.BargeIn.Controllers;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.Playback.Controllers;
using VoiceBox.Assistant.Modules.TurnBoundary.Controllers;
using VoiceBox.Assistant.Modules.Wakeup.Controllers;
using VoiceBox.Assistant.Modules.Wakeup.Models;
using VoiceBox.Assistant.Runtime.Contracts;
using VoiceBox.Assistant.Runtime.Control;
using VoiceBox.Assistant.Runtime.Control.Models;
using VoiceBox.Assistant.Runtime.Control.State;
using VoiceBox.Assistant.Runtime.Gates;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.VadService;

namespace VoiceBox.Assistant.Runtime.Pipelines;

/// <summary>
/// Wakeup-gated capture conversation path and exclusive serialized owner of VAD Reset/Replay/Predict.
/// Buffers post-wakeup frames while control-plane confirms an in-session wakeup so live frames never
/// overtake wakeup replay or get erased by a concurrent VAD reset, and cuts off VAD/candidates/ASR
/// cleanly on capture stream discontinuities.
/// </summary>
internal sealed class CaptureConversationPipeline : IProcessedCaptureFrameSink
{
    private const int MaxDeferredSamples = 48_000 * 2 * 5;

    private readonly WakeupSessionGate? _wakeup;
    private readonly InputGate _gate;
    private readonly IVoiceActivityDetectService _vad;
    private readonly ActiveNearEndConversationView _conversation;
    private readonly IRuntimeLivenessView _runtime;
    private readonly PlaybackStartupGuard _playbackStartupGuard;
    private readonly ControlMailbox _mailbox;
    private readonly SpeechBoundaryIngress _speechIngress;
    private readonly NearEndCoordinator? _nearEnd;
    private readonly SpeechPlaybackCoordinator? _playback;
    private readonly IRuntimeTaskTracker? _tasks;
    private readonly ILogger _logger;
    private readonly object _stateLock = new();
    private readonly Queue<VadWorkItem> _workQueue = new();
    private readonly Queue<DeferredLiveFrame> _deferredAfterWakeup = new();

    private bool _vadOwnerActive;
    private long _nextWakeupSeq;
    private long _pendingInSessionWakeupSeq;
    private long _pendingWakeupEpoch;
    private long _pendingWakeupEndSample;
    private bool _pendingWakeupHasValidRange;
    private int _deferredAfterWakeupSamples;
    private int _queuedLiveSamples;
    private bool _hasVadTimeline;
    private long _lastVadStreamEpoch;
    private long _lastVadEndSample;

    public CaptureConversationPipeline(
        WakeupSessionGate? wakeup,
        InputGate gate,
        IVoiceActivityDetectService vad,
        ActiveNearEndConversationView conversation,
        IRuntimeLivenessView runtime,
        PlaybackStartupGuard playbackStartupGuard,
        ControlMailbox mailbox,
        SpeechBoundaryIngress speechIngress,
        NearEndCoordinator? nearEnd,
        ILogger logger,
        IRuntimeTaskTracker? tasks = null,
        SpeechPlaybackCoordinator? playback = null)
    {
        _wakeup = wakeup;
        _gate = gate ?? throw new ArgumentNullException(nameof(gate));
        _vad = vad ?? throw new ArgumentNullException(nameof(vad));
        _conversation = conversation ?? throw new ArgumentNullException(nameof(conversation));
        _runtime = runtime ?? throw new ArgumentNullException(nameof(runtime));
        _playbackStartupGuard = playbackStartupGuard ?? throw new ArgumentNullException(nameof(playbackStartupGuard));
        _mailbox = mailbox ?? throw new ArgumentNullException(nameof(mailbox));
        _speechIngress = speechIngress ?? throw new ArgumentNullException(nameof(speechIngress));
        _nearEnd = nearEnd;
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
        _tasks = tasks;
        _playback = playback;
    }

    public void OnProcessedCapture(in ProcessedCaptureFrame frame)
    {
        ReadOnlySpan<float> raw = frame.Audio.Span;
        if (_runtime.IsStopping)
            return;
        if (raw.IsEmpty)
            return;

        try
        {
            // Suppress wakeup detection during active playback startup guard or unowned host speech so
            // TTS echo cannot falsely trigger wake words; still route live frame for timeline tracking.
            bool suppressWakeup = _playbackStartupGuard.IsActive || _playback?.IsUnownedPlaybackActive == true;
            if (_wakeup is not null && !suppressWakeup)
            {
                // 超时只在"真正空闲" (Idle 且无语音候选) 时判定: 回合进行中或候选累积期间
                // 切回待唤醒会把用户语音掐断在半截 (模式切换后音频只进 KWS, VAD 冻在 mid-speech)。
                if (_conversation.IsIdleWithoutCandidate)
                {
                    WakeupTimeoutDecision timeout = _wakeup.CheckIdleTimeout();
                    if (timeout.ModeChanged)
                    {
                        var timeoutDecision = new WakeupAudioDecision(
                            WakeupAudioRoute.WakeDetectorOnly,
                            null,
                            null,
                            WakeupTriggerKind.None,
                            timeout.OldMode,
                            timeout.NewMode,
                            true);
                        _ = _mailbox.TryEnqueueCritical(ControlMessage.WakeupObserved(timeoutDecision));
                    }
                }

                WakeupAudioDecision decision = _wakeup.OnAudio(in frame);
                if (decision.TriggerKind == WakeupTriggerKind.InSessionWakeup)
                {
                    HandleInSessionWakeupDetected(decision, frame.SourceRange);
                    return;
                }

                if (decision.ModeChanged || decision.Wakeup is not null)
                {
                    if (!_mailbox.TryEnqueueCritical(ControlMessage.WakeupObserved(decision)))
                        return;
                }

                if (decision.Route != WakeupAudioRoute.Conversation)
                {
                    MarkNonConversationRoute();
                    return;
                }

                if (decision.TriggerKind == WakeupTriggerKind.InitialWakeup)
                {
                    if (!_gate.IsOpen)
                        return;

                    RunOrEnqueueInitialWakeup(decision.ReplayAudio, frame.SourceRange);
                    return;
                }
            }

            RunOrEnqueueLiveFrame(raw, in frame);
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

    public void ResetVad()
    {
        if (_runtime.IsStopping)
            return;

        bool scheduleDrain = false;
        lock (_stateLock)
        {
            _workQueue.Enqueue(VadWorkItem.ForResetOnly());
            if (!_vadOwnerActive)
            {
                _vadOwnerActive = true;
                scheduleDrain = true;
            }
        }

        if (scheduleDrain)
            ScheduleBackgroundDrain();
    }

    public void CompleteInSessionWakeup(long wakeupSequence, float[]? replayAudio, long replayToken = 0)
    {
        if (wakeupSequence <= 0)
        {
            if (replayToken != 0)
                _speechIngress.ReleaseWakeupReplayMute(replayToken);
            return;
        }

        bool scheduleDrain = false;
        bool releaseMute = false;
        lock (_stateLock)
        {
            if (_pendingInSessionWakeupSeq != wakeupSequence)
            {
                releaseMute = replayToken != 0;
            }
            else
            {
                _pendingInSessionWakeupSeq = 0;
                bool hasValidRange = _pendingWakeupHasValidRange;
                long wakeupEpoch = _pendingWakeupEpoch;
                long wakeupEndSample = _pendingWakeupEndSample;
                _pendingWakeupHasValidRange = false;
                _pendingWakeupEpoch = 0;
                _pendingWakeupEndSample = 0;

                if (_runtime.IsStopping)
                {
                    _deferredAfterWakeup.Clear();
                    _deferredAfterWakeupSamples = 0;
                    releaseMute = replayToken != 0;
                }
                else
                {
                    _workQueue.Enqueue(VadWorkItem.ForWakeupReplay(replayAudio, hasValidRange, wakeupEpoch, wakeupEndSample, replayToken));
                    while (_deferredAfterWakeup.TryDequeue(out DeferredLiveFrame deferred))
                    {
                        _deferredAfterWakeupSamples -= deferred.Audio.Length;
                        if (TryClipDeferredFrame(deferred, hasValidRange, wakeupEpoch, wakeupEndSample, out DeferredLiveFrame clipped))
                            EnqueueLiveWorkLocked(clipped);
                    }
                    _deferredAfterWakeupSamples = 0;

                    if (!_vadOwnerActive)
                    {
                        _vadOwnerActive = true;
                        scheduleDrain = true;
                    }
                }
            }
        }

        if (releaseMute)
            _speechIngress.ReleaseWakeupReplayMute(replayToken);
        if (scheduleDrain)
            ScheduleBackgroundDrain();
    }

    public void CancelPendingInSessionWakeup(long wakeupSequence)
    {
        if (wakeupSequence <= 0)
            return;

        bool scheduleDrain = false;
        lock (_stateLock)
        {
            if (_pendingInSessionWakeupSeq != wakeupSequence)
                return;

            _pendingInSessionWakeupSeq = 0;
            _pendingWakeupHasValidRange = false;
            _pendingWakeupEpoch = 0;
            _pendingWakeupEndSample = 0;

            while (_deferredAfterWakeup.TryDequeue(out DeferredLiveFrame deferred))
            {
                _deferredAfterWakeupSamples -= deferred.Audio.Length;
                EnqueueLiveWorkLocked(deferred);
            }
            _deferredAfterWakeupSamples = 0;

            if (!_vadOwnerActive && _workQueue.Count > 0)
            {
                _vadOwnerActive = true;
                scheduleDrain = true;
            }
        }

        if (scheduleDrain)
            ScheduleBackgroundDrain();
    }

    public void ResetState()
    {
        lock (_stateLock)
        {
            _pendingInSessionWakeupSeq = 0;
            _pendingWakeupHasValidRange = false;
            _pendingWakeupEpoch = 0;
            _pendingWakeupEndSample = 0;
            _deferredAfterWakeup.Clear();
            _deferredAfterWakeupSamples = 0;
            _workQueue.Clear();
            _queuedLiveSamples = 0;
            if (!_vadOwnerActive)
            {
                _hasVadTimeline = false;
                _lastVadStreamEpoch = 0;
                _lastVadEndSample = 0;
            }
        }

        _speechIngress.ReleaseWakeupReplayMute();
    }

    private void ScheduleBackgroundDrain()
    {
        Task drainTask = Task.Run(DrainQueuedWork);
        _tasks?.Track(drainTask, "capture.vad-drain", ownerTurnId: null);
    }

    private void HandleInSessionWakeupDetected(WakeupAudioDecision decision, CaptureRange sourceRange)
    {
        long wakeupSeq;
        lock (_stateLock)
        {
            wakeupSeq = ++_nextWakeupSeq;
            _pendingInSessionWakeupSeq = wakeupSeq;
            _pendingWakeupHasValidRange = sourceRange.IsValid;
            _pendingWakeupEpoch = sourceRange.StreamEpoch;
            _pendingWakeupEndSample = sourceRange.EndSampleExclusive;
            _deferredAfterWakeup.Clear();
            _deferredAfterWakeupSamples = 0;
            DropStaleWorkForNewerWakeupLocked();
        }

        if (!_mailbox.TryEnqueueCritical(ControlMessage.WakeupObserved(decision, wakeupSeq)))
            CancelPendingInSessionWakeup(wakeupSeq);
    }

    private void MarkNonConversationRoute()
    {
        lock (_stateLock)
        {
            if (_pendingInSessionWakeupSeq == 0 && !_vadOwnerActive && _workQueue.Count == 0)
                _hasVadTimeline = false;
        }
    }

    private void RunOrEnqueueInitialWakeup(float[]? replayAudio, CaptureRange sourceRange)
    {
        bool runHere;
        lock (_stateLock)
        {
            // An initial wakeup is strictly newer than any stale pending in-session wakeup.
            _pendingInSessionWakeupSeq = 0;
            _pendingWakeupHasValidRange = false;
            _pendingWakeupEpoch = 0;
            _pendingWakeupEndSample = 0;
            _deferredAfterWakeup.Clear();
            _deferredAfterWakeupSamples = 0;
            DropStaleWorkForNewerWakeupLocked();

            if (_vadOwnerActive)
            {
                _workQueue.Enqueue(VadWorkItem.ForWakeupReplay(
                    replayAudio,
                    sourceRange.IsValid,
                    sourceRange.StreamEpoch,
                    sourceRange.EndSampleExclusive,
                    replayToken: 0));
                return;
            }

            _vadOwnerActive = true;
            runHere = true;
        }

        if (runHere)
        {
            try
            {
                ExecuteWakeupReplay(replayAudio, sourceRange.IsValid, sourceRange.StreamEpoch, sourceRange.EndSampleExclusive, replayToken: 0);
            }
            finally
            {
                DrainQueuedWork();
            }
        }
    }

    private void RunOrEnqueueLiveFrame(ReadOnlySpan<float> raw, in ProcessedCaptureFrame frame)
    {
        bool runHere = false;
        lock (_stateLock)
        {
            if (_pendingInSessionWakeupSeq != 0)
            {
                EnqueueDeferredAfterWakeupLocked(DeferredLiveFrame.CopyFrom(raw, in frame));
                return;
            }

            if (_vadOwnerActive || _workQueue.Count > 0)
            {
                EnqueueLiveWorkLocked(DeferredLiveFrame.CopyFrom(raw, in frame));
                return;
            }

            _vadOwnerActive = true;
            runHere = true;
        }

        if (runHere)
        {
            try
            {
                ExecuteLiveFrame(raw, in frame);
            }
            finally
            {
                DrainQueuedWork();
            }
        }
    }

    private void DrainQueuedWork()
    {
        while (true)
        {
            VadWorkItem item;
            lock (_stateLock)
            {
                if (_runtime.IsStopping)
                {
                    _workQueue.Clear();
                    _queuedLiveSamples = 0;
                    _deferredAfterWakeup.Clear();
                    _deferredAfterWakeupSamples = 0;
                    _pendingInSessionWakeupSeq = 0;
                    _hasVadTimeline = false;
                    _lastVadStreamEpoch = 0;
                    _lastVadEndSample = 0;
                    _vadOwnerActive = false;
                    _speechIngress.ReleaseWakeupReplayMute();
                    return;
                }

                if (!_workQueue.TryDequeue(out item))
                {
                    _vadOwnerActive = false;
                    return;
                }

                if (item.Kind == VadWorkKind.LiveFrame)
                    _queuedLiveSamples = Math.Max(0, _queuedLiveSamples - item.LiveFrame.Audio.Length);
            }

            try
            {
                switch (item.Kind)
                {
                    case VadWorkKind.ResetOnly:
                        ExecuteResetOnly();
                        break;
                    case VadWorkKind.WakeupReplay:
                        ExecuteWakeupReplay(item.ReplayAudio, item.HasValidRange, item.StreamEpoch, item.EndSampleExclusive, item.ReplayToken);
                        break;
                    case VadWorkKind.LiveFrame:
                        ProcessedCaptureFrame frame = item.LiveFrame.ToFrame();
                        ExecuteLiveFrame(item.LiveFrame.Audio, in frame);
                        break;
                }
            }
            catch (ObjectDisposedException ex) when (_runtime.IsStopping)
            {
                _logger.LogDebug(ex, "忽略停止过程中的 VAD 队列回调。");
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "VAD 串行处理失败, 已跳过当前项。");
            }
        }
    }

    private void ExecuteResetOnly()
    {
        if (_runtime.IsStopping)
            return;

        _nearEnd?.ObserveEndpointVadReset();
        _vad.Reset();
        _hasVadTimeline = false;
        _lastVadStreamEpoch = 0;
        _lastVadEndSample = 0;
    }

    private void ExecuteWakeupReplay(float[]? replay, bool hasValidRange, long streamEpoch, long endSampleExclusive, long replayToken)
    {
        if (_runtime.IsStopping)
        {
            if (replayToken != 0)
                _speechIngress.ReleaseWakeupReplayMute(replayToken);
            return;
        }

        if (replayToken != 0 && !_speechIngress.IsWakeupReplayTokenCurrent(replayToken))
            return;

        _nearEnd?.ObserveEndpointVadReset();
        try
        {
            _vad.Reset();
        }
        catch
        {
            if (replayToken != 0)
                _speechIngress.ReleaseWakeupReplayMute(replayToken);
            throw;
        }
        _hasVadTimeline = false;
        _lastVadStreamEpoch = 0;
        _lastVadEndSample = 0;

        bool hasReplayAudio = replay is { Length: > 0 };
        if (!_speechIngress.TryBeginWakeupReplay(replayToken, authorizeReplay: hasReplayAudio))
            return;

        if (hasReplayAudio)
        {
            try
            {
                _vad.Predict(replay!);
            }
            finally
            {
                _speechIngress.EndWakeupReplay();
            }
        }

        if (hasValidRange)
        {
            _hasVadTimeline = true;
            _lastVadStreamEpoch = streamEpoch;
            _lastVadEndSample = endSampleExclusive;
        }
        else if (hasReplayAudio)
        {
            _hasVadTimeline = true;
            _lastVadStreamEpoch = 0;
            _lastVadEndSample = 0;
        }
    }

    private void ExecuteLiveFrame(ReadOnlySpan<float> raw, in ProcessedCaptureFrame frame)
    {
        if (_runtime.IsStopping || raw.IsEmpty)
            return;

        if (!_gate.IsOpen)
        {
            if (frame.HasDiscontinuity)
                ResetVadForDiscontinuity();
            else
                _hasVadTimeline = false;
            return;
        }

        bool suppressedByStartupGuard = _playbackStartupGuard.IsActive;
        bool suppressedByUnownedPlayback = _playback?.IsUnownedPlaybackActive == true;
        if (suppressedByStartupGuard || suppressedByUnownedPlayback)
        {
            if (frame.HasDiscontinuity)
            {
                ResetVadForDiscontinuity();
            }
            else if (_hasVadTimeline)
            {
                // Reset VAD when entering suppression so stale RNN/pre-roll state never bridges the skipped gap.
                _nearEnd?.ObserveEndpointVadReset();
                _vad.Reset();
                _hasVadTimeline = false;
                _lastVadStreamEpoch = 0;
                _lastVadEndSample = 0;
            }

            if (_nearEnd is not null)
            {
                MainAudioObservation observation = _nearEnd.ObserveRecognitionAudio(in frame);
                // Keep feeding an already-active barge-in capture so ASR is not starved if unowned speech overlaps.
                if (suppressedByUnownedPlayback && !suppressedByStartupGuard && _nearEnd.HasActiveCapture)
                    _nearEnd.FeedFromRecognitionAudio(raw, observation);
            }
            return;
        }

        CaptureRange sourceRange = frame.SourceRange;
        bool discontinuity = _hasVadTimeline &&
            (frame.HasDiscontinuity ||
             (sourceRange.IsValid && (_lastVadStreamEpoch != sourceRange.StreamEpoch || _lastVadEndSample != sourceRange.StartSample)));
        if (discontinuity)
            ResetVadForDiscontinuity();

        if (_nearEnd is null)
        {
            _vad.Predict(raw);
        }
        else
        {
            // VAD may resume speech on the very frame that catches up to a pending endpoint.
            // Observe it before clipping the PCM, but hold finalization until both finish so
            // a synchronous endpoint (or a concurrent DTD callback) cannot outrun this feed.
            _nearEnd.BeginEndpointObservation();
            try
            {
                MainAudioObservation observation = _nearEnd.ObserveRecognitionAudio(in frame);
                try
                {
                    // DTD still owns authorization; VAD contributes onset/endpoint timing.
                    _vad.Predict(raw);
                }
                finally
                {
                    _nearEnd.FeedFromRecognitionAudio(raw, observation);
                }
            }
            finally
            {
                _nearEnd.CompleteEndpointObservation();
            }
        }

        _hasVadTimeline = true;
        if (sourceRange.IsValid)
        {
            _lastVadStreamEpoch = sourceRange.StreamEpoch;
            _lastVadEndSample = sourceRange.EndSampleExclusive;
        }
        else
        {
            _lastVadStreamEpoch = 0;
            _lastVadEndSample = 0;
        }
    }

    private void ResetVadForDiscontinuity()
    {
        bool shouldNotifyControl = _speechIngress.ResetForCaptureDiscontinuity();
        if (shouldNotifyControl && !_mailbox.TryEnqueueCritical(ControlMessage.CaptureDiscontinuity()))
            _speechIngress.ReleaseCaptureDiscontinuitySchedule();

        _nearEnd?.ObserveEndpointVadReset();
        _vad.Reset();
        _hasVadTimeline = false;
        _lastVadStreamEpoch = 0;
        _lastVadEndSample = 0;
    }

    private void EnqueueDeferredAfterWakeupLocked(DeferredLiveFrame frame)
    {
        _deferredAfterWakeup.Enqueue(frame);
        _deferredAfterWakeupSamples += frame.Audio.Length;
        while (_deferredAfterWakeupSamples > MaxDeferredSamples && _deferredAfterWakeup.Count > 1)
        {
            DeferredLiveFrame dropped = _deferredAfterWakeup.Dequeue();
            _deferredAfterWakeupSamples -= dropped.Audio.Length;
        }
    }

    private void EnqueueLiveWorkLocked(DeferredLiveFrame frame)
    {
        _workQueue.Enqueue(VadWorkItem.ForLiveFrame(frame));
        _queuedLiveSamples += frame.Audio.Length;
        if (_queuedLiveSamples <= MaxDeferredSamples || _workQueue.Count <= 1)
            return;

        // Bound queued live samples even when a ResetOnly/WakeupReplay sits at the head.
        int count = _workQueue.Count;
        for (int i = 0; i < count; i++)
        {
            VadWorkItem item = _workQueue.Dequeue();
            if (item.Kind == VadWorkKind.LiveFrame && _queuedLiveSamples > MaxDeferredSamples && count - i > 1)
            {
                _queuedLiveSamples = Math.Max(0, _queuedLiveSamples - item.LiveFrame.Audio.Length);
                continue;
            }

            _workQueue.Enqueue(item);
        }
    }

    private void DropStaleWorkForNewerWakeupLocked()
    {
        if (_workQueue.Count == 0)
            return;

        int remaining = _workQueue.Count;
        for (int i = 0; i < remaining; i++)
        {
            VadWorkItem item = _workQueue.Dequeue();
            if (item.Kind == VadWorkKind.LiveFrame)
            {
                _queuedLiveSamples = Math.Max(0, _queuedLiveSamples - item.LiveFrame.Audio.Length);
            }
            else if (item.Kind == VadWorkKind.WakeupReplay)
            {
                if (item.ReplayToken != 0)
                    _speechIngress.ReleaseWakeupReplayMute(item.ReplayToken);
            }
            else
            {
                _workQueue.Enqueue(item);
            }
        }
    }

    private static bool TryClipDeferredFrame(
        DeferredLiveFrame deferred,
        bool wakeupHasValidRange,
        long wakeupEpoch,
        long wakeupEndSample,
        out DeferredLiveFrame clipped)
    {
        clipped = deferred;
        if (!wakeupHasValidRange || !deferred.SourceRange.IsValid || deferred.SourceRange.StreamEpoch != wakeupEpoch)
            return true;

        if (deferred.SourceRange.EndSampleExclusive <= wakeupEndSample)
            return false;

        if (deferred.SourceRange.StartSample < wakeupEndSample)
        {
            long skip = wakeupEndSample - deferred.SourceRange.StartSample;
            if (skip >= deferred.Audio.Length)
                return false;

            float[] trimmed = deferred.Audio.AsSpan((int)skip).ToArray();
            CaptureRange trimmedRange = deferred.SourceRange with { StartSample = wakeupEndSample };
            clipped = deferred with
            {
                Audio = trimmed,
                SourceRange = trimmedRange,
            };
        }

        return true;
    }

    private enum VadWorkKind : byte
    {
        ResetOnly,
        WakeupReplay,
        LiveFrame,
    }

    private readonly record struct DeferredLiveFrame(
        float[] Audio,
        CaptureRange SourceRange,
        uint SampleRate,
        uint Channels,
        int DelaySamples,
        bool HasDiscontinuity)
    {
        public static DeferredLiveFrame CopyFrom(ReadOnlySpan<float> raw, in ProcessedCaptureFrame frame)
            => new(raw.ToArray(), frame.SourceRange, frame.SampleRate, frame.Channels, frame.DelaySamples, frame.HasDiscontinuity);

        public ProcessedCaptureFrame ToFrame() => new(SourceRange, SampleRate, Channels, Audio, DelaySamples, HasDiscontinuity);
    }

    private readonly record struct VadWorkItem(
        VadWorkKind Kind,
        float[]? ReplayAudio,
        bool HasValidRange,
        long StreamEpoch,
        long EndSampleExclusive,
        long ReplayToken,
        DeferredLiveFrame LiveFrame)
    {
        public static VadWorkItem ForResetOnly() => new(VadWorkKind.ResetOnly, null, false, 0, 0, 0, default);

        public static VadWorkItem ForWakeupReplay(float[]? replayAudio, bool hasValidRange, long streamEpoch, long endSampleExclusive, long replayToken)
            => new(VadWorkKind.WakeupReplay, replayAudio, hasValidRange, streamEpoch, endSampleExclusive, replayToken, default);

        public static VadWorkItem ForLiveFrame(DeferredLiveFrame frame) => new(VadWorkKind.LiveFrame, null, false, 0, 0, 0, frame);
    }
}
