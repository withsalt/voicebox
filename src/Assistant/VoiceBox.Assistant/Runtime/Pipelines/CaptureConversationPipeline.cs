using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Modules.BargeIn.Controllers;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.Playback.Controllers;
using VoiceBox.Assistant.Modules.TurnBoundary.Controllers;
using VoiceBox.Assistant.Modules.Wakeup.Controllers;
using VoiceBox.Assistant.Modules.Wakeup.Models;
using VoiceBox.Assistant.Realtime.Buffering;
using VoiceBox.Assistant.Runtime.Contracts;
using VoiceBox.Assistant.Runtime.Control;
using VoiceBox.Assistant.Runtime.Control.Models;
using VoiceBox.Assistant.Runtime.Control.State;
using VoiceBox.Assistant.Runtime.Gates;
using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.VadService;

namespace VoiceBox.Assistant.Runtime.Pipelines;

/// <summary>
/// Wakeup-gated capture conversation path and exclusive serialized owner of VAD Reset/Replay/FeedAudio.
/// Queues zero-copy <see cref="AudioSegment"/> work descriptors referencing <see cref="AudioBuffer.Processed"/>
/// so admission boundaries (WakeDetectorOnly, pending in-session wakeup, back-to-back wakeup, closed gate,
/// playback suppression) stay strictly intact while eliminating all cross-thread PCM copies.
/// </summary>
internal sealed class CaptureConversationPipeline
{
    private const int DefaultMaxDeferredSamples = 48_000 * 2 * 5;
    private const int ReadScratchSamples = 4096;

    private readonly AudioBuffer _audioBuffer;
    private readonly AudioTrackReader _vadReader;
    private readonly int _maxDeferredSamples;
    private readonly float[] _readScratch = new float[ReadScratchSamples];
    private readonly WakeupSessionGate? _wakeup;
    private readonly InputGate _gate;
    private readonly IVoiceActivityDetectionService _vad;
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
    private readonly Queue<DeferredLiveSegment> _deferredAfterWakeup = new();

    private bool _vadOwnerActive;
    private bool _nonConversationResetQueued;
    private bool _hasObservedCaptureTrack;
    private long _nextWakeupSeq;
    private long _nextWakeupFollowUpId;
    private long _pendingInSessionWakeupSeq;
    private AudioSegment _pendingWakeupAnchor;
    private long _deferredAfterWakeupSamples;
    private long _queuedLiveSamples;
    private bool _hasVadTimeline;
    private long _lastVadStreamEpoch;
    private long _lastVadEndSample;
    private WakeupFollowUp _activeWakeupFollowUp;
    private long _activeWakeupFollowUpId;

    public CaptureConversationPipeline(
        AudioBuffer audioBuffer,
        WakeupSessionGate? wakeup,
        InputGate gate,
        IVoiceActivityDetectionService vad,
        ActiveNearEndConversationView conversation,
        IRuntimeLivenessView runtime,
        PlaybackStartupGuard playbackStartupGuard,
        ControlMailbox mailbox,
        SpeechBoundaryIngress speechIngress,
        NearEndCoordinator? nearEnd,
        ILogger logger,
        IRuntimeTaskTracker? tasks = null,
        SpeechPlaybackCoordinator? playback = null,
        int maxDeferredSamples = 0)
    {
        _audioBuffer = audioBuffer ?? throw new ArgumentNullException(nameof(audioBuffer));
        _vadReader = new AudioTrackReader(_audioBuffer.Processed);
        int halfTrackCapacity = Math.Max(1, _audioBuffer.Processed.CapacitySamples / 2);
        int configuredDeferred = maxDeferredSamples > 0 ? maxDeferredSamples : DefaultMaxDeferredSamples;
        _maxDeferredSamples = Math.Min(configuredDeferred, halfTrackCapacity);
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

    public void OnProcessedCapture(in ProcessedCaptureFrame frame, in AudioWriteResult written)
    {
        if (_runtime.IsStopping || !written.RetainedSegment.IsNonEmpty)
            return;

        // First normal write on an empty/reset track establishes initial timeline without being a discontinuity.
        bool hadObservedTrack = Volatile.Read(ref _hasObservedCaptureTrack);
        Volatile.Write(ref _hasObservedCaptureTrack, true);
        bool hasDiscontinuity = written.InputDiscontinuity || (written.TimelineReset && hadObservedTrack);

        try
        {
            // Suppress wakeup detection during active playback startup guard, unowned host speech, or closed
            // input gate while sleeping (e.g. startup race before Gate.Open or public background playback).
            bool suppressWakeup = _playbackStartupGuard.IsActive
                || _playback?.IsUnownedPlaybackActive == true
                || (!_gate.IsOpen && _wakeup?.Mode == Api.Events.AssistantWakeMode.WaitingForWakeWord);
            if (_wakeup is not null && !suppressWakeup)
            {
                // 超时只在"真正空闲" (Idle、无语音候选且无活跃唤醒随访窗) 时判定: 回合进行中、候选累积期间
                // 或纯唤醒随访等待窗口内切回待唤醒会把用户语音/纯唤醒回合掐断在半截。
                if (_conversation.IsIdleWithoutCandidate && Volatile.Read(ref _activeWakeupFollowUpId) == 0)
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
                        _ = _mailbox.TryEnqueueCritical(ControlMessage.WakeupObserved(timeoutDecision));
                    }
                }

                WakeupAudioDecision decision = _wakeup.OnAudio(in frame);
                if (decision.TriggerKind == WakeupTriggerKind.InSessionWakeup)
                {
                    HandleInSessionWakeupDetected(decision);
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

                    WakeupFollowUp followUp = CreateWakeupFollowUp(decision, decision.WakeAnchor, decision.MatchedUserId);
                    RunOrEnqueueInitialWakeup(decision.ReplaySegment, decision.WakeAnchor, decision.MatchedUserId, followUp);
                    return;
                }
            }

            var live = new DeferredLiveSegment(written.RetainedSegment, written.TimelineGeneration, hasDiscontinuity);
            ReadOnlySpan<float> raw = frame.Audio.Span;
            ReadOnlySpan<float> retainedDirect = written.TruncatedToCapacity ? raw.Slice(raw.Length - (int)written.RetainedSegment.Length) : raw;
            RunOrEnqueueLiveSegment(in live, retainedDirect);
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

    public void CompleteInSessionWakeup(
        long wakeupSequence,
        AudioSegment replaySegment,
        AudioSegment wakeAnchor,
        long replayToken = 0,
        string? wakeupUserId = null,
        string? wakeupKeyword = null,
        TimeSpan wakeupDuration = default,
        long wakeEndSample = 0,
        long wakeupGeneration = 0)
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
                    WakeupFollowUp followUp = CreateWakeupFollowUpLocked(wakeupKeyword, wakeupDuration, wakeupUserId, effectiveAnchor, wakeEndSample, wakeupGeneration);
                    _workQueue.Enqueue(VadWorkItem.ForWakeupReplay(replaySegment, effectiveAnchor, replayToken, wakeupUserId, followUp));
                    while (_deferredAfterWakeup.TryDequeue(out DeferredLiveSegment deferred))
                    {
                        _deferredAfterWakeupSamples -= deferred.Segment.Length;
                        if (TryClipDeferredSegment(deferred, effectiveAnchor, out DeferredLiveSegment clipped))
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
            _pendingWakeupAnchor = AudioSegment.Empty;

            while (_deferredAfterWakeup.TryDequeue(out DeferredLiveSegment deferred))
            {
                _deferredAfterWakeupSamples -= deferred.Segment.Length;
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
            _pendingWakeupAnchor = AudioSegment.Empty;
            _deferredAfterWakeup.Clear();
            _deferredAfterWakeupSamples = 0;
            _workQueue.Clear();
            _queuedLiveSamples = 0;
            _nonConversationResetQueued = false;
            Volatile.Write(ref _hasObservedCaptureTrack, false);
            if (!_vadOwnerActive)
            {
                _hasVadTimeline = false;
                _lastVadStreamEpoch = 0;
                _lastVadEndSample = 0;
                _activeWakeupFollowUp = default;
                Volatile.Write(ref _activeWakeupFollowUpId, 0);
            }
        }

        _speechIngress.ResetForVadReset();
        _speechIngress.ClearWakeupFollowUp();
        _speechIngress.ReleaseWakeupReplayMute();
    }

    private void ScheduleBackgroundDrain()
    {
        Task drainTask = Task.Run(DrainQueuedWork);
        _tasks?.Track(drainTask, "capture.vad-drain", ownerTurnId: null);
    }

    private void HandleInSessionWakeupDetected(WakeupAudioDecision decision)
    {
        long wakeupSeq;
        lock (_stateLock)
        {
            wakeupSeq = ++_nextWakeupSeq;
            _pendingInSessionWakeupSeq = wakeupSeq;
            _pendingWakeupAnchor = decision.WakeAnchor;
            _deferredAfterWakeup.Clear();
            _deferredAfterWakeupSamples = 0;
            DropStaleWorkForNewerWakeupLocked();
        }

        if (!_mailbox.TryEnqueueCritical(ControlMessage.WakeupObserved(decision, wakeupSeq)))
            CancelPendingInSessionWakeup(wakeupSeq);
    }

    private void MarkNonConversationRoute()
    {
        bool runResetHere = false;
        lock (_stateLock)
        {
            if (_pendingInSessionWakeupSeq != 0)
                return;

            if (_vadOwnerActive || _workQueue.Count > 0)
            {
                if (!_nonConversationResetQueued)
                {
                    _workQueue.Enqueue(VadWorkItem.ForResetOnly());
                    _nonConversationResetQueued = true;
                }
                return;
            }

            if (_hasVadTimeline)
            {
                _vadOwnerActive = true;
                runResetHere = true;
            }
        }

        if (runResetHere)
        {
            try
            {
                ExecuteResetOnly();
            }
            finally
            {
                DrainQueuedWork();
            }
        }
    }

    private void RunOrEnqueueInitialWakeup(AudioSegment replaySegment, AudioSegment wakeAnchor, string? wakeupUserId, WakeupFollowUp followUp)
    {
        bool runHere;
        lock (_stateLock)
        {
            // An initial wakeup is strictly newer than any stale pending in-session wakeup.
            _pendingInSessionWakeupSeq = 0;
            _pendingWakeupAnchor = AudioSegment.Empty;
            _deferredAfterWakeup.Clear();
            _deferredAfterWakeupSamples = 0;
            DropStaleWorkForNewerWakeupLocked();

            if (_vadOwnerActive)
            {
                _workQueue.Enqueue(VadWorkItem.ForWakeupReplay(replaySegment, wakeAnchor, replayToken: 0, wakeupUserId, followUp));
                return;
            }

            _vadOwnerActive = true;
            runHere = true;
        }

        if (runHere)
        {
            try
            {
                ExecuteWakeupReplay(replaySegment, wakeAnchor, replayToken: 0, wakeupUserId, followUp);
            }
            finally
            {
                DrainQueuedWork();
            }
        }
    }

    private void RunOrEnqueueLiveSegment(in DeferredLiveSegment item, ReadOnlySpan<float> directAudio)
    {
        bool runHere = false;
        lock (_stateLock)
        {
            if (_pendingInSessionWakeupSeq != 0)
            {
                EnqueueDeferredAfterWakeupLocked(item);
                return;
            }

            if (_vadOwnerActive || _workQueue.Count > 0)
            {
                EnqueueLiveWorkLocked(item);
                return;
            }

            _vadOwnerActive = true;
            runHere = true;
        }

        if (runHere)
        {
            try
            {
                ExecuteLiveSegment(in item, directAudio);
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
                    _nonConversationResetQueued = false;
                    _deferredAfterWakeup.Clear();
                    _deferredAfterWakeupSamples = 0;
                    _pendingInSessionWakeupSeq = 0;
                    _pendingWakeupAnchor = AudioSegment.Empty;
                    _hasVadTimeline = false;
                    _lastVadStreamEpoch = 0;
                    _lastVadEndSample = 0;
                    _activeWakeupFollowUp = default;
                    Volatile.Write(ref _activeWakeupFollowUpId, 0);
                    _vadOwnerActive = false;
                    _speechIngress.ResetForVadReset();
                    _speechIngress.ClearWakeupFollowUp();
                    _speechIngress.ReleaseWakeupReplayMute();
                    return;
                }

                if (!_workQueue.TryDequeue(out item))
                {
                    _nonConversationResetQueued = false;
                    _vadOwnerActive = false;
                    return;
                }

                if (item.Kind == VadWorkKind.LiveSegment)
                    _queuedLiveSamples = Math.Max(0, _queuedLiveSamples - item.LiveSegment.Segment.Length);
                else if (item.Kind == VadWorkKind.ResetOnly)
                    _nonConversationResetQueued = false;
            }

            try
            {
                switch (item.Kind)
                {
                    case VadWorkKind.ResetOnly:
                        ExecuteResetOnly();
                        break;
                    case VadWorkKind.WakeupReplay:
                        ExecuteWakeupReplay(item.ReplaySegment, item.WakeAnchor, item.ReplayToken, item.WakeupUserId, item.WakeupFollowUp);
                        break;
                    case VadWorkKind.LiveSegment:
                        DeferredLiveSegment liveSegment = item.LiveSegment;
                        ExecuteLiveSegment(in liveSegment, ReadOnlySpan<float>.Empty);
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

        ClearActiveWakeupFollowUp();
        _speechIngress.ResetForVadReset();
        _nearEnd?.ObserveEndpointVadReset();
        _vad.Reset();
        _vadReader.Reset();
        _hasVadTimeline = false;
        _lastVadStreamEpoch = 0;
        _lastVadEndSample = 0;
    }

    private void ExecuteWakeupReplay(AudioSegment replaySegment, AudioSegment wakeAnchor, long replayToken, string? wakeupUserId, WakeupFollowUp followUp)
    {
        if (_runtime.IsStopping)
        {
            if (replayToken != 0)
                _speechIngress.ReleaseWakeupReplayMute(replayToken);
            return;
        }

        if (replayToken != 0 && !_speechIngress.IsWakeupReplayTokenCurrent(replayToken))
            return;

        ClearActiveWakeupFollowUp();
        _speechIngress.ResetForVadReset();
        _nearEnd?.ObserveEndpointVadReset();
        try
        {
            _vad.Reset();
            _vadReader.Reset();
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

        AudioSegment effectiveReplay = AudioSegment.Empty;
        if (replaySegment.IsNonEmpty)
        {
            AudioTrackBounds bounds = _audioBuffer.Processed.GetBounds();
            if (bounds.HasData && bounds.StreamEpoch == replaySegment.StreamEpoch)
            {
                long start = Math.Max(replaySegment.StartSample, bounds.RetainedStartSample);
                long end = Math.Min(replaySegment.EndSampleExclusive, bounds.EndSampleExclusive);
                if (end > start)
                    effectiveReplay = new AudioSegment(replaySegment.StreamEpoch, start, end);
            }
        }

        bool hasReplayAudio = effectiveReplay.IsNonEmpty;
        if (followUp.IsValid)
        {
            long replayStartSample = hasReplayAudio ? effectiveReplay.StartSample : (wakeAnchor.IsValid ? wakeAnchor.EndSampleExclusive : 0);
            followUp = followUp with { ReplayStartSample = replayStartSample };
        }

        if (!_speechIngress.TryBeginWakeupReplay(replayToken, authorizeReplay: hasReplayAudio, wakeupUserId, followUp, out WakeupFollowUp boundFollowUp))
            return;

        bool replayCompleted = false;
        if (hasReplayAudio)
        {
            bool predictFaulted = false;
            try
            {
                if (_vadReader.Seek(effectiveReplay.StreamEpoch, effectiveReplay.StartSample, out _) == AudioReadStatus.Ok)
                {
                    // Stop strictly at effectiveReplay.EndSampleExclusive so back-to-back in-session wakeups
                    // are never overtaken by an unbounded tail catch-up read.
                    while (_vadReader.NextSample < effectiveReplay.EndSampleExclusive)
                    {
                        if (_runtime.IsStopping)
                            break;

                        AudioReadStatus status = _vadReader.TryReadUpTo(effectiveReplay.EndSampleExclusive, _readScratch, out AudioSegment chunk, out int read);
                        if (status != AudioReadStatus.Ok || read <= 0)
                            break;

                        _vad.FeedAudio(_readScratch.AsSpan(0, read), in chunk);
                    }

                    replayCompleted = _vadReader.NextSample == effectiveReplay.EndSampleExclusive;
                }
            }
            catch
            {
                predictFaulted = true;
                throw;
            }
            finally
            {
                _speechIngress.EndWakeupReplay();
                if (predictFaulted && !_runtime.IsStopping)
                    ResetVadForDiscontinuity();
            }

            if (!replayCompleted)
            {
                if (!_runtime.IsStopping)
                    ResetVadForDiscontinuity();
                return;
            }

            _hasVadTimeline = true;
            _lastVadStreamEpoch = effectiveReplay.StreamEpoch;
            _lastVadEndSample = effectiveReplay.EndSampleExclusive;
            ArmActiveWakeupFollowUp(boundFollowUp, effectiveReplay.StreamEpoch, effectiveReplay.EndSampleExclusive);
            return;
        }

        if (wakeAnchor.IsValid)
        {
            _hasVadTimeline = true;
            _lastVadStreamEpoch = wakeAnchor.StreamEpoch;
            _lastVadEndSample = wakeAnchor.EndSampleExclusive;
            ArmActiveWakeupFollowUp(boundFollowUp, wakeAnchor.StreamEpoch, wakeAnchor.EndSampleExclusive);
        }
        else if (boundFollowUp.IsValid)
        {
            _speechIngress.ClearWakeupFollowUp(boundFollowUp.Id);
        }
    }

    private void ExecuteLiveSegment(in DeferredLiveSegment item, ReadOnlySpan<float> directAudio)
    {
        if (_runtime.IsStopping || !item.Segment.IsNonEmpty)
            return;

        if (!_gate.IsOpen)
        {
            ClearActiveWakeupFollowUp();
            if (item.HasDiscontinuity)
            {
                ResetVadForDiscontinuity();
            }
            else if (_hasVadTimeline)
            {
                // Reset VAD when skipping closed-gate frames so VAD does not fail-fast on gap after reopen.
                _speechIngress.ResetForVadReset();
                _nearEnd?.ObserveEndpointVadReset();
                _vad.Reset();
                _vadReader.Reset();
                _hasVadTimeline = false;
                _lastVadStreamEpoch = 0;
                _lastVadEndSample = 0;
            }
            return;
        }

        bool suppressedByStartupGuard = _playbackStartupGuard.IsActive;
        bool suppressedByUnownedPlayback = _playback?.IsUnownedPlaybackActive == true;
        if (suppressedByStartupGuard || suppressedByUnownedPlayback)
        {
            ClearActiveWakeupFollowUp();
            if (item.HasDiscontinuity)
            {
                ResetVadForDiscontinuity();
            }
            else if (_hasVadTimeline)
            {
                // Reset VAD when entering suppression so stale RNN/pre-roll state never bridges the skipped gap.
                _speechIngress.ResetForVadReset();
                _nearEnd?.ObserveEndpointVadReset();
                _vad.Reset();
                _vadReader.Reset();
                _hasVadTimeline = false;
                _lastVadStreamEpoch = 0;
                _lastVadEndSample = 0;
            }

            if (_nearEnd is not null)
            {
                AudioSegment suppressedSegment = item.Segment;
                MainAudioObservation observation = _nearEnd.ObserveRecognitionAudio(in suppressedSegment, item.TrackGeneration, item.HasDiscontinuity);
                // Keep advancing an already-active barge-in capture so ASR is not starved if unowned speech overlaps.
                if (suppressedByUnownedPlayback && !suppressedByStartupGuard && _nearEnd.HasActiveCapture)
                    _nearEnd.AdvanceFromRecognitionAudio(observation);
            }
            return;
        }

        AudioSegment segment = item.Segment;
        bool discontinuity = _hasVadTimeline &&
            (item.HasDiscontinuity || _lastVadStreamEpoch != segment.StreamEpoch || _lastVadEndSample != segment.StartSample);
        if (discontinuity)
            ResetVadForDiscontinuity();

        bool fed;
        if (_nearEnd is null)
        {
            fed = TryFeedSegment(in item, directAudio);
        }
        else
        {
            // VAD may resume speech on the very frame that catches up to a pending endpoint.
            // Observe it before advancing recognition audio, holding finalization until both finish so
            // a synchronous endpoint (or a concurrent DTD callback) cannot outrun this feed.
            _nearEnd.BeginEndpointObservation();
            try
            {
                MainAudioObservation observation = _nearEnd.ObserveRecognitionAudio(in segment, item.TrackGeneration, item.HasDiscontinuity);
                try
                {
                    // DTD still owns authorization; VAD contributes onset/endpoint timing.
                    fed = TryFeedSegment(in item, directAudio);
                }
                finally
                {
                    _nearEnd.AdvanceFromRecognitionAudio(observation);
                }
            }
            finally
            {
                _nearEnd.CompleteEndpointObservation();
            }
        }

        if (fed)
        {
            _hasVadTimeline = true;
            _lastVadStreamEpoch = segment.StreamEpoch;
            _lastVadEndSample = segment.EndSampleExclusive;
            TryExpireActiveWakeupFollowUp(segment.StreamEpoch, segment.EndSampleExclusive);
        }
    }

    private bool TryFeedSegment(in DeferredLiveSegment item, ReadOnlySpan<float> directAudio)
    {
        AudioSegment segment = item.Segment;
        try
        {
            if (!directAudio.IsEmpty)
            {
                _vad.FeedAudio(directAudio, in segment);
                return true;
            }

            long cursor = segment.StartSample;
            long end = segment.EndSampleExclusive;
            while (cursor < end)
            {
                int chunkLen = (int)Math.Min(_readScratch.Length, end - cursor);
                var sub = new AudioSegment(segment.StreamEpoch, cursor, cursor + chunkLen);
                AudioReadStatus status = _vadReader.TryReadExact(in sub, item.TrackGeneration, _readScratch.AsSpan(0, chunkLen), out int read);
                if (status != AudioReadStatus.Ok || read != chunkLen)
                {
                    ResetVadForDiscontinuity();
                    return false;
                }

                _vad.FeedAudio(_readScratch.AsSpan(0, read), in sub);
                cursor += chunkLen;
            }

            return true;
        }
        catch
        {
            // Keep VAD and pipeline timeline in lockstep if FeedAudio fails after partially advancing internal state.
            if (!_runtime.IsStopping)
                ResetVadForDiscontinuity();
            throw;
        }
    }

    private void ResetVadForDiscontinuity()
    {
        ClearActiveWakeupFollowUp();
        bool shouldNotifyControl = _speechIngress.ResetForCaptureDiscontinuity();
        if (shouldNotifyControl && !_mailbox.TryEnqueueCritical(ControlMessage.CaptureDiscontinuity()))
            _speechIngress.ReleaseCaptureDiscontinuitySchedule();

        _nearEnd?.ObserveEndpointVadReset();
        _vad.Reset();
        _vadReader.Reset();
        _hasVadTimeline = false;
        _lastVadStreamEpoch = 0;
        _lastVadEndSample = 0;
    }

    private void EnqueueDeferredAfterWakeupLocked(DeferredLiveSegment item)
    {
        _deferredAfterWakeup.Enqueue(item);
        _deferredAfterWakeupSamples += item.Segment.Length;
        while (_deferredAfterWakeupSamples > _maxDeferredSamples && _deferredAfterWakeup.Count > 1)
        {
            DeferredLiveSegment dropped = _deferredAfterWakeup.Dequeue();
            _deferredAfterWakeupSamples -= dropped.Segment.Length;
        }
    }

    private void EnqueueLiveWorkLocked(DeferredLiveSegment item)
    {
        _nonConversationResetQueued = false;
        _workQueue.Enqueue(VadWorkItem.ForLiveSegment(item));
        _queuedLiveSamples += item.Segment.Length;
        if (_queuedLiveSamples <= _maxDeferredSamples || _workQueue.Count <= 1)
            return;

        // Bound queued live samples even when a ResetOnly/WakeupReplay sits at the head.
        int count = _workQueue.Count;
        for (int i = 0; i < count; i++)
        {
            VadWorkItem entry = _workQueue.Dequeue();
            if (entry.Kind == VadWorkKind.LiveSegment && _queuedLiveSamples > _maxDeferredSamples && count - i > 1)
            {
                _queuedLiveSamples = Math.Max(0, _queuedLiveSamples - entry.LiveSegment.Segment.Length);
                continue;
            }

            _workQueue.Enqueue(entry);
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
            if (item.Kind == VadWorkKind.LiveSegment)
            {
                _queuedLiveSamples = Math.Max(0, _queuedLiveSamples - item.LiveSegment.Segment.Length);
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

    private static bool TryClipDeferredSegment(DeferredLiveSegment deferred, AudioSegment wakeAnchor, out DeferredLiveSegment clipped)
    {
        clipped = deferred;
        if (!wakeAnchor.IsValid || deferred.Segment.StreamEpoch != wakeAnchor.StreamEpoch)
            return true;

        AudioSegment trimmed = deferred.Segment.ClampStart(wakeAnchor.EndSampleExclusive);
        if (!trimmed.IsNonEmpty)
            return false;

        clipped = deferred with { Segment = trimmed };
        return true;
    }

    private enum VadWorkKind : byte
    {
        ResetOnly,
        WakeupReplay,
        LiveSegment,
    }

    private WakeupFollowUp CreateWakeupFollowUp(WakeupAudioDecision decision, AudioSegment anchor, string? wakeupUserId)
    {
        if (decision.Wakeup is not { } wakeup)
            return default;

        lock (_stateLock)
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
        return new WakeupFollowUp(id, effectiveGeneration, AdmissionEpoch: 0, keyword, duration, userId, anchor.StreamEpoch, effectiveWakeEnd, deadline, seamlessAuthEnd);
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
        _speechIngress.ClearWakeupFollowUp(id);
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

        // Hold expiration only when speech started within the follow-up window (or on replay) so a paused
        // one-shot command is never preempted mid-speech, while late speech starting after deadline cannot mask expiry.
        if (_speechIngress.IsInSpeechAtOrBefore(_activeWakeupFollowUp.DeadlineSample))
            return;

        WakeupFollowUp expired = _activeWakeupFollowUp;
        _activeWakeupFollowUp = default;
        Volatile.Write(ref _activeWakeupFollowUpId, 0);
        _speechIngress.ClearWakeupFollowUp(expired.Id);
        _ = _mailbox.TryEnqueueCritical(ControlMessage.WakeupFollowUpExpired(expired));
    }

    private readonly record struct DeferredLiveSegment(AudioSegment Segment, long TrackGeneration, bool HasDiscontinuity);

    private readonly record struct VadWorkItem(
        VadWorkKind Kind,
        AudioSegment ReplaySegment,
        AudioSegment WakeAnchor,
        long ReplayToken,
        DeferredLiveSegment LiveSegment,
        string? WakeupUserId = null,
        WakeupFollowUp WakeupFollowUp = default)
    {
        public static VadWorkItem ForResetOnly() => new(VadWorkKind.ResetOnly, AudioSegment.Empty, AudioSegment.Empty, 0, default);

        public static VadWorkItem ForWakeupReplay(
            AudioSegment replaySegment,
            AudioSegment wakeAnchor,
            long replayToken,
            string? wakeupUserId = null,
            WakeupFollowUp wakeupFollowUp = default)
            => new(VadWorkKind.WakeupReplay, replaySegment, wakeAnchor, replayToken, default, wakeupUserId, wakeupFollowUp);

        public static VadWorkItem ForLiveSegment(DeferredLiveSegment liveSegment)
            => new(VadWorkKind.LiveSegment, AudioSegment.Empty, AudioSegment.Empty, 0, liveSegment);
    }
}
