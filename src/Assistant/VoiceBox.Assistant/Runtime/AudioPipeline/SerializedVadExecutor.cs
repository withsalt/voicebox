using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.CoreDomain.Context;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.VadService;

namespace VoiceBox.Assistant.Runtime.AudioPipeline;

/// <summary>
/// 独占串行 VAD 执行器，统一拥有 <see cref="IVoiceActivityDetectionService"/> 的 <c>FeedAudio</c> / <c>Reset</c> / <c>Replay</c> 调度权。
/// 无竞争时直接在调用线程零拷贝执行实时帧；存在竞争或重放时入队轻量 <see cref="VadWorkItem"/> 并经预分配 4096 样本缓冲串行排空，
/// 积压超限时仅淘汰最旧的实时段并保留控制类工作项。
/// </summary>
internal sealed class SerializedVadExecutor
{
    private const int DefaultMaxQueuedLiveSamples = 48_000 * 2 * 5;
    private const int ReadScratchSamples = 4096;

    private readonly AudioBuffer _audioBuffer;
    private readonly AudioTrackReader _vadReader;
    private readonly IVoiceActivityDetectionService _vad;
    private readonly AssistantContext _context;
    private readonly IVadExecutionObserver? _observer;
    private readonly ILogger _logger;
    private readonly int _maxQueuedLiveSamples;
    private readonly float[] _readScratch = new float[ReadScratchSamples];
    private readonly Lock _stateLock = new();
    private readonly Queue<VadWorkItem> _workQueue = new();

    private bool _ownerActive;
    private bool _coalescedResetQueued;
    private bool _pendingStateClear;
    private long _queuedLiveSamples;
    private bool _hasVadTimeline;
    private long _lastVadStreamEpoch;
    private long _lastVadEndSample;
    private long _postWakeGuardStreamEpoch;
    private long _postWakeGuardEndSample;

    public SerializedVadExecutor(
        AudioBuffer audioBuffer,
        IVoiceActivityDetectionService vad,
        AssistantContext context,
        IVadExecutionObserver? observer = null,
        int maxQueuedLiveSamples = 0)
    {
        _audioBuffer = audioBuffer ?? throw new ArgumentNullException(nameof(audioBuffer));
        _vad = vad ?? throw new ArgumentNullException(nameof(vad));
        _context = context ?? throw new ArgumentNullException(nameof(context));
        _observer = observer;
        _logger = context.Loggers.CreateLogger<SerializedVadExecutor>();
        _vadReader = new AudioTrackReader(_audioBuffer.Processed);

        int halfTrackCapacity = Math.Max(1, _audioBuffer.Processed.CapacitySamples / 2);
        int configured = maxQueuedLiveSamples > 0 ? maxQueuedLiveSamples : DefaultMaxQueuedLiveSamples;
        _maxQueuedLiveSamples = Math.Min(configured, halfTrackCapacity);
    }

    public int MaxQueuedLiveSamples => _maxQueuedLiveSamples;

    /// <summary>提交一次实时采集帧：无竞争时同步零拷贝直通，否则入队等待当前持有者排空。</summary>
    public void SubmitLiveSegment(in VadLiveSegment item, ReadOnlySpan<float> directAudio)
    {
        if (!directAudio.IsEmpty && directAudio.Length != item.Segment.Length)
            throw new ArgumentException($"directAudio length ({directAudio.Length}) must match segment length ({item.Segment.Length}).", nameof(directAudio));

        if (_context.IsStopping || !item.Segment.IsNonEmpty)
            return;

        bool runHere = false;
        lock (_stateLock)
        {
            if (_ownerActive || _workQueue.Count > 0)
            {
                EnqueueLiveWorkLocked(in item);
                return;
            }

            _ownerActive = true;
            runHere = true;
        }

        if (runHere)
        {
            try
            {
                ExecuteLiveSegmentSafe(in item, directAudio);
            }
            finally
            {
                DrainQueuedWork();
            }
        }
    }

    /// <summary>在调用线程尝试执行同步重置；若当前已有活跃执行者则合并入队并异步排空。</summary>
    public void SubmitReset(bool runInlineIfIdle = false, bool coalesceDuplicate = false)
    {
        if (_context.IsStopping)
            return;

        bool runHere = false;
        bool scheduleDrain = false;
        lock (_stateLock)
        {
            if (_ownerActive || _workQueue.Count > 0)
            {
                if (!coalesceDuplicate || !_coalescedResetQueued)
                {
                    _workQueue.Enqueue(VadWorkItem.ForResetOnly());
                    if (coalesceDuplicate)
                        _coalescedResetQueued = true;
                }

                return;
            }

            if (runInlineIfIdle)
            {
                if (!_hasVadTimeline && coalesceDuplicate)
                    return;

                _ownerActive = true;
                runHere = true;
            }
            else
            {
                _workQueue.Enqueue(VadWorkItem.ForResetOnly());
                if (coalesceDuplicate)
                    _coalescedResetQueued = true;
                _ownerActive = true;
                scheduleDrain = true;
            }
        }

        if (runHere)
        {
            try
            {
                ExecuteResetOnlySafe();
            }
            finally
            {
                DrainQueuedWork();
            }
        }
        else if (scheduleDrain)
        {
            ScheduleBackgroundDrain();
        }
    }

    /// <summary>提交一次带严格边界的重放任务（可附带唤醒后累积的后续实时段，自动裁剪与唤醒锚点重叠的前缀）。</summary>
    public void SubmitReplay(
        in VadReplayRequest request,
        ReadOnlySpan<VadLiveSegment> trailingSegments = default,
        bool runInlineIfIdle = false,
        bool dropStaleQueuedWork = false)
    {
        if (_context.IsStopping)
        {
            if (request.ReplayToken != 0)
                NotifyReplayDroppedSafe(request.ReplayToken);
            return;
        }

        bool runHere = false;
        bool scheduleDrain = false;
        List<long>? droppedTokens = null;
        AudioSegment wakeAnchor = request.WakeAnchor;
        lock (_stateLock)
        {
            if (dropStaleQueuedWork)
                droppedTokens = DropStaleWorkLocked();

            // 重放位于队尾音频工作之后，解除前序尾部重置的去重合并标记，确保重放后再提交的 Reset 不会被误吞。
            _coalescedResetQueued = false;

            if (_ownerActive || (!runInlineIfIdle && _workQueue.Count > 0))
            {
                _workQueue.Enqueue(VadWorkItem.ForReplay(in request));
                EnqueueClippedTrailingSegmentsLocked(in wakeAnchor, trailingSegments);
                if (!_ownerActive)
                {
                    _ownerActive = true;
                    scheduleDrain = true;
                }
            }
            else if (runInlineIfIdle && _workQueue.Count == 0)
            {
                EnqueueClippedTrailingSegmentsLocked(in wakeAnchor, trailingSegments);
                _ownerActive = true;
                runHere = true;
            }
            else
            {
                _workQueue.Enqueue(VadWorkItem.ForReplay(in request));
                EnqueueClippedTrailingSegmentsLocked(in wakeAnchor, trailingSegments);
                _ownerActive = true;
                scheduleDrain = true;
            }
        }

        NotifyDroppedTokensSafe(droppedTokens);

        if (runHere)
        {
            try
            {
                ExecuteReplaySafe(in request);
            }
            finally
            {
                DrainQueuedWork();
            }
        }
        else if (scheduleDrain)
        {
            ScheduleBackgroundDrain();
        }
    }

    /// <summary>仅在队列锁内原子入队重放与尾随实时段，不执行内联 VAD 或外部回调；调用方在释放外层锁后须调用 <see cref="CompleteDeferredSubmission"/>。</summary>
    public void EnqueueReplayDeferred(
        in VadReplayRequest request,
        ReadOnlySpan<VadLiveSegment> trailingSegments,
        bool dropStaleQueuedWork,
        out bool scheduleBackgroundDrain,
        out List<long>? droppedTokens)
    {
        scheduleBackgroundDrain = false;
        droppedTokens = null;
        if (_context.IsStopping)
        {
            if (request.ReplayToken != 0)
                (droppedTokens = []).Add(request.ReplayToken);
            return;
        }

        AudioSegment wakeAnchor = request.WakeAnchor;
        lock (_stateLock)
        {
            if (dropStaleQueuedWork)
                droppedTokens = DropStaleWorkLocked();

            _coalescedResetQueued = false;
            _workQueue.Enqueue(VadWorkItem.ForReplay(in request));
            EnqueueClippedTrailingSegmentsLocked(in wakeAnchor, trailingSegments);
            if (!_ownerActive)
            {
                _ownerActive = true;
                scheduleBackgroundDrain = true;
            }
        }
    }

    /// <summary>仅在队列锁内原子批量入队实时段，不执行内联 VAD；调用方在释放外层锁后须调用 <see cref="CompleteDeferredSubmission"/>。</summary>
    public void EnqueueLiveSegmentsDeferred(ReadOnlySpan<VadLiveSegment> segments, out bool scheduleBackgroundDrain)
    {
        scheduleBackgroundDrain = false;
        if (_context.IsStopping || segments.IsEmpty)
            return;

        lock (_stateLock)
        {
            bool enqueuedAny = false;
            for (int i = 0; i < segments.Length; i++)
            {
                if (!segments[i].Segment.IsNonEmpty)
                    continue;

                EnqueueLiveWorkLocked(in segments[i]);
                enqueuedAny = true;
            }

            if (enqueuedAny && !_ownerActive)
            {
                _ownerActive = true;
                scheduleBackgroundDrain = true;
            }
        }
    }

    /// <summary>在调用方释放外部协调锁后完成延迟提交的通知与后台排空调度。</summary>
    public void CompleteDeferredSubmission(bool scheduleBackgroundDrain, List<long>? droppedTokens = null)
    {
        NotifyDroppedTokensSafe(droppedTokens);
        if (scheduleBackgroundDrain)
            ScheduleBackgroundDrain();
    }

    /// <summary>丢弃队列中过期的实时帧与待执行重放（保留 ResetOnly），用于连发唤醒抢占。</summary>
    public void DropStaleQueuedWork()
    {
        List<long>? droppedTokens;
        lock (_stateLock)
            droppedTokens = DropStaleWorkLocked();

        NotifyDroppedTokensSafe(droppedTokens);
    }

    /// <summary>
    /// 清空待执行队列并重置本地时间轴跟踪状态。
    /// 若当前已有活跃执行者，则延迟至当前工作项结束后由独占排空线程原子复位时间轴与 VAD 并发出 <c>OnStateCleared</c>，避免并发回调竞态。
    /// </summary>
    public void ResetState()
    {
        List<long>? droppedTokens = null;
        bool clearedImmediately;
        lock (_stateLock)
        {
            while (_workQueue.TryDequeue(out VadWorkItem entry))
            {
                if (entry.Kind == VadWorkKind.Replay && entry.Replay.ReplayToken != 0)
                    (droppedTokens ??= []).Add(entry.Replay.ReplayToken);
            }

            _queuedLiveSamples = 0;
            _coalescedResetQueued = false;
            if (!_ownerActive)
            {
                _pendingStateClear = false;
                ResetLocalTimelineState();
                clearedImmediately = true;
            }
            else
            {
                _pendingStateClear = true;
                clearedImmediately = false;
            }
        }

        NotifyDroppedTokensSafe(droppedTokens);
        if (clearedImmediately)
            NotifyStateClearedSafe();
    }

    private void ScheduleBackgroundDrain()
    {
        Task drainTask;
        try
        {
            drainTask = Task.Run(DrainQueuedWork);
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "调度 VAD 后台串行排空任务失败，已回退至当前线程排空以防队列卡死。");
            DrainQueuedWork();
            return;
        }

        try
        {
            _context.Tasks.Track(drainTask, "audio.vad-drain", ownerTurnId: null);
        }
        catch (Exception ex)
        {
            // DrainQueuedWork 已在后台启动并独占持有 _ownerActive，切勿误清导致并发重入。
            _logger.LogError(ex, "登记 VAD 后台串行排空任务失败。");
        }
    }

    private void DrainQueuedWork()
    {
        while (true)
        {
            VadWorkItem item = default;
            List<long>? droppedOnStop = null;
            bool stopping = false;
            bool runPendingClear = false;
            lock (_stateLock)
            {
                if (_context.IsStopping)
                {
                    while (_workQueue.TryDequeue(out VadWorkItem entry))
                    {
                        if (entry.Kind == VadWorkKind.Replay && entry.Replay.ReplayToken != 0)
                            (droppedOnStop ??= []).Add(entry.Replay.ReplayToken);
                    }

                    _queuedLiveSamples = 0;
                    _coalescedResetQueued = false;
                    _pendingStateClear = false;
                    ResetLocalTimelineState();
                    _ownerActive = false;
                    stopping = true;
                }
                else if (_pendingStateClear)
                {
                    _pendingStateClear = false;
                    runPendingClear = true;
                }
                else if (!_workQueue.TryDequeue(out item))
                {
                    _coalescedResetQueued = false;
                    _ownerActive = false;
                    return;
                }
                else
                {
                    if (item.Kind == VadWorkKind.LiveSegment)
                        _queuedLiveSamples = Math.Max(0, _queuedLiveSamples - item.Live.Segment.Length);
                    else if (item.Kind == VadWorkKind.ResetOnly)
                        _coalescedResetQueued = false;
                }
            }

            if (stopping)
            {
                NotifyDroppedTokensSafe(droppedOnStop);
                NotifyStateClearedSafe();
                return;
            }

            if (runPendingClear)
            {
                ExecuteDeferredStateClearSafe();
                continue;
            }

            switch (item.Kind)
            {
                case VadWorkKind.ResetOnly:
                    ExecuteResetOnlySafe();
                    break;
                case VadWorkKind.Replay:
                    VadReplayRequest replay = item.Replay;
                    ExecuteReplaySafe(in replay);
                    break;
                case VadWorkKind.LiveSegment:
                    VadLiveSegment live = item.Live;
                    ExecuteLiveSegmentSafe(in live, ReadOnlySpan<float>.Empty);
                    break;
            }
        }
    }

    private void ExecuteDeferredStateClearSafe()
    {
        ResetLocalTimelineState();
        try
        {
            if (!_context.IsStopping)
                _vad.Reset();
        }
        catch (ObjectDisposedException ex) when (_context.IsStopping)
        {
            _logger.LogDebug(ex, "忽略停机过程中的延迟 VAD 状态清理。");
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "延迟 VAD 状态清理失败。");
        }

        NotifyStateClearedSafe();
    }

    private void ExecuteResetOnlySafe()
    {
        try
        {
            if (_context.IsStopping)
                return;

            NotifyBeforeVadResetSafe();
            ResetLocalTimelineState();
            _vad.Reset();
        }
        catch (ObjectDisposedException ex) when (_context.IsStopping)
        {
            _logger.LogDebug(ex, "忽略停机过程中的 VAD Reset。");
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "VAD 串行重置失败。");
        }
    }

    private void ExecuteReplaySafe(in VadReplayRequest request)
    {
        try
        {
            ExecuteReplay(in request);
        }
        catch (ObjectDisposedException ex) when (_context.IsStopping)
        {
            _logger.LogDebug(ex, "忽略停机过程中的 VAD 重放。");
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "VAD 串行重放失败，已跳过当前重放段。");
        }
    }

    private void ExecuteReplay(in VadReplayRequest request)
    {
        if (_context.IsStopping)
        {
            if (request.ReplayToken != 0)
                NotifyReplayDroppedSafe(request.ReplayToken);
            return;
        }

        if (request.ReplayToken != 0 && _observer is not null && !IsReplayCurrentSafe(request.ReplayToken))
            return;

        NotifyBeforeVadResetSafe();
        ResetLocalTimelineState();
        try
        {
            _vad.Reset();
        }
        catch
        {
            if (request.ReplayToken != 0)
                NotifyReplayDroppedSafe(request.ReplayToken);
            throw;
        }

        AudioSegment effectiveReplay = ResolveEffectiveReplay(request.ReplaySegment);
        WakeupFollowUp boundFollowUp = request.FollowUp;
        if (_observer is not null && !TryBeginReplaySafe(in request, in effectiveReplay, out boundFollowUp))
            return;

        if (effectiveReplay.IsNonEmpty)
        {
            bool replayCompleted = false;
            bool predictFaulted = false;
            try
            {
                if (_vadReader.Seek(effectiveReplay.StreamEpoch, effectiveReplay.StartSample, out _) == AudioReadStatus.Ok)
                {
                    // 严格截止在 EndSampleExclusive，防止连发唤醒重放被无界尾追越界。
                    while (_vadReader.NextSample < effectiveReplay.EndSampleExclusive)
                    {
                        if (_context.IsStopping)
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
                NotifyReplayFeedEndedSafe(request.ReplayToken);
                if (predictFaulted && !_context.IsStopping)
                    ResetVadForDiscontinuity();
            }

            if (!replayCompleted)
            {
                if (!_context.IsStopping)
                    ResetVadForDiscontinuity();
                return;
            }

            _hasVadTimeline = true;
            _lastVadStreamEpoch = effectiveReplay.StreamEpoch;
            _lastVadEndSample = effectiveReplay.EndSampleExclusive;
            NotifyReplayCompletedSafe(in request, in effectiveReplay, in boundFollowUp);
            return;
        }

        if (request.WakeAnchor.IsValid)
        {
            _hasVadTimeline = true;
            _lastVadStreamEpoch = request.WakeAnchor.StreamEpoch;
            _lastVadEndSample = request.WakeAnchor.EndSampleExclusive;
            if (request.PostWakeGuardEndSample > request.WakeAnchor.EndSampleExclusive)
            {
                _postWakeGuardStreamEpoch = request.WakeAnchor.StreamEpoch;
                _postWakeGuardEndSample = request.PostWakeGuardEndSample;
            }
        }

        NotifyReplayCompletedSafe(in request, in effectiveReplay, in boundFollowUp);
    }

    private void ExecuteLiveSegmentSafe(in VadLiveSegment item, ReadOnlySpan<float> directAudio)
    {
        try
        {
            ExecuteLiveSegment(in item, directAudio);
        }
        catch (ObjectDisposedException ex) when (_context.IsStopping)
        {
            _logger.LogDebug(ex, "忽略停机过程中的 VAD 实时送帧。");
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "VAD 串行实时送帧失败，已自愈复位。");
        }
    }

    private void ExecuteLiveSegment(in VadLiveSegment item, ReadOnlySpan<float> directAudio)
    {
        if (_context.IsStopping || !item.Segment.IsNonEmpty)
            return;

        VadLiveFeedDirective directive = EvaluateLiveFeedSafe(in item);
        if (directive == VadLiveFeedDirective.SkipAndDiscontinuityReset)
        {
            ResetVadForDiscontinuity();
            return;
        }

        if (directive == VadLiveFeedDirective.SkipAndInterruptCapture)
        {
            try
            {
                if (_hasVadTimeline)
                {
                    ResetLocalTimelineState();
                    _vad.Reset();
                }
            }
            finally
            {
                NotifyCaptureInterruptedSafe();
            }

            return;
        }

        if (directive == VadLiveFeedDirective.SkipAndResetVad)
        {
            if (_hasVadTimeline)
            {
                NotifyBeforeVadResetSafe();
                ResetLocalTimelineState();
                _vad.Reset();
            }
            return;
        }

        AudioSegment segment = item.Segment;
        bool discontinuity = _hasVadTimeline
            && (item.HasDiscontinuity || _lastVadStreamEpoch != segment.StreamEpoch || _lastVadEndSample != segment.StartSample);
        if (discontinuity)
            ResetVadForDiscontinuity();

        VadLiveSegment feedItem = item;
        ReadOnlySpan<float> feedDirectAudio = directAudio;
        if (_postWakeGuardEndSample > 0)
        {
            if (segment.StreamEpoch != _postWakeGuardStreamEpoch || segment.StartSample >= _postWakeGuardEndSample)
            {
                _postWakeGuardStreamEpoch = 0;
                _postWakeGuardEndSample = 0;
            }
            else if (segment.EndSampleExclusive <= _postWakeGuardEndSample)
            {
                NotifyBeforeLiveFeedSafe(in item);
                try
                {
                    _hasVadTimeline = true;
                    _lastVadStreamEpoch = segment.StreamEpoch;
                    _lastVadEndSample = segment.EndSampleExclusive;
                    if (segment.EndSampleExclusive == _postWakeGuardEndSample)
                    {
                        _postWakeGuardStreamEpoch = 0;
                        _postWakeGuardEndSample = 0;
                    }
                }
                finally
                {
                    NotifyAfterLiveFeedSafe(in item, fed: true);
                }

                return;
            }
            else
            {
                AudioSegment clipped = segment.ClampStart(_postWakeGuardEndSample);
                feedItem = item with { Segment = clipped };
                feedDirectAudio = directAudio.IsEmpty
                    ? ReadOnlySpan<float>.Empty
                    : directAudio.Slice(checked((int)(_postWakeGuardEndSample - segment.StartSample)));
                _postWakeGuardStreamEpoch = 0;
                _postWakeGuardEndSample = 0;
            }
        }

        bool fed = false;
        NotifyBeforeLiveFeedSafe(in item);
        try
        {
            fed = TryFeedSegment(in feedItem, feedDirectAudio);
            if (fed)
            {
                _hasVadTimeline = true;
                _lastVadStreamEpoch = segment.StreamEpoch;
                _lastVadEndSample = segment.EndSampleExclusive;
            }
        }
        finally
        {
            NotifyAfterLiveFeedSafe(in item, fed);
        }
    }

    private bool TryFeedSegment(in VadLiveSegment item, ReadOnlySpan<float> directAudio)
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
            if (!_context.IsStopping)
                ResetVadForDiscontinuity();
            throw;
        }
    }

    private void ResetVadForDiscontinuity()
    {
        NotifyDiscontinuityResetSafe();
        ResetLocalTimelineState();
        _vad.Reset();
    }

    private void ResetLocalTimelineState()
    {
        _vadReader.Reset();
        _hasVadTimeline = false;
        _lastVadStreamEpoch = 0;
        _lastVadEndSample = 0;
        _postWakeGuardStreamEpoch = 0;
        _postWakeGuardEndSample = 0;
    }

    private AudioSegment ResolveEffectiveReplay(AudioSegment replaySegment)
    {
        if (!replaySegment.IsNonEmpty)
            return AudioSegment.Empty;

        AudioTrackBounds bounds = _audioBuffer.Processed.GetBounds();
        if (!bounds.HasData || bounds.StreamEpoch != replaySegment.StreamEpoch)
            return AudioSegment.Empty;

        long start = Math.Max(replaySegment.StartSample, bounds.RetainedStartSample);
        long end = Math.Min(replaySegment.EndSampleExclusive, bounds.EndSampleExclusive);
        return end > start ? new AudioSegment(replaySegment.StreamEpoch, start, end) : AudioSegment.Empty;
    }

    private void EnqueueClippedTrailingSegmentsLocked(in AudioSegment wakeAnchor, ReadOnlySpan<VadLiveSegment> trailingSegments)
    {
        for (int i = 0; i < trailingSegments.Length; i++)
        {
            if (TryClipTrailingSegment(in trailingSegments[i], in wakeAnchor, out VadLiveSegment clipped))
                EnqueueLiveWorkLocked(in clipped);
        }
    }

    private static bool TryClipTrailingSegment(in VadLiveSegment candidate, in AudioSegment wakeAnchor, out VadLiveSegment clipped)
    {
        clipped = candidate;
        if (!candidate.Segment.IsNonEmpty)
            return false;
        if (!wakeAnchor.IsValid || candidate.Segment.StreamEpoch != wakeAnchor.StreamEpoch)
            return true;

        AudioSegment trimmed = candidate.Segment.ClampStart(wakeAnchor.EndSampleExclusive);
        if (!trimmed.IsNonEmpty)
            return false;

        clipped = candidate with { Segment = trimmed };
        return true;
    }

    private void EnqueueLiveWorkLocked(in VadLiveSegment item)
    {
        // 有新音频段排在队列尾部后，取消前序尾部重置的去重标记，保证音频段之后的 Reset 不会被错误合并。
        _coalescedResetQueued = false;
        _workQueue.Enqueue(VadWorkItem.ForLiveSegment(in item));
        _queuedLiveSamples += item.Segment.Length;
        if (_queuedLiveSamples <= _maxQueuedLiveSamples || _workQueue.Count <= 1)
            return;

        // 即使队首是 ResetOnly / Replay，仍按上限淘汰最旧的实时段并保留所有控制项。
        int count = _workQueue.Count;
        for (int i = 0; i < count; i++)
        {
            VadWorkItem entry = _workQueue.Dequeue();
            if (entry.Kind == VadWorkKind.LiveSegment && _queuedLiveSamples > _maxQueuedLiveSamples && count - i > 1)
            {
                _queuedLiveSamples = Math.Max(0, _queuedLiveSamples - entry.Live.Segment.Length);
                continue;
            }

            _workQueue.Enqueue(entry);
        }
    }

    private List<long>? DropStaleWorkLocked()
    {
        if (_workQueue.Count == 0)
            return null;

        List<long>? droppedTokens = null;
        int remaining = _workQueue.Count;
        for (int i = 0; i < remaining; i++)
        {
            VadWorkItem item = _workQueue.Dequeue();
            if (item.Kind == VadWorkKind.LiveSegment)
            {
                _queuedLiveSamples = Math.Max(0, _queuedLiveSamples - item.Live.Segment.Length);
            }
            else if (item.Kind == VadWorkKind.Replay)
            {
                if (item.Replay.ReplayToken != 0)
                    (droppedTokens ??= []).Add(item.Replay.ReplayToken);
            }
            else
            {
                _workQueue.Enqueue(item);
            }
        }

        return droppedTokens;
    }

    private void NotifyDroppedTokensSafe(List<long>? droppedTokens)
    {
        if (droppedTokens is null || _observer is null)
            return;

        for (int i = 0; i < droppedTokens.Count; i++)
            NotifyReplayDroppedSafe(droppedTokens[i]);
    }

    private void NotifyReplayDroppedSafe(long replayToken)
    {
        if (_observer is null)
            return;
        try { _observer.OnReplayDropped(replayToken); }
        catch (Exception ex) { _logger.LogWarning(ex, "VAD 重放丢弃观测回调执行失败 (token={ReplayToken})。", replayToken); }
    }

    private void NotifyBeforeVadResetSafe()
    {
        if (_observer is null)
            return;
        try { _observer.OnBeforeVadReset(); }
        catch (Exception ex) { _logger.LogWarning(ex, "VAD 重置前置观测回调执行失败。"); }
    }

    private void NotifyDiscontinuityResetSafe()
    {
        if (_observer is null)
            return;
        try { _observer.OnDiscontinuityReset(); }
        catch (Exception ex) { _logger.LogWarning(ex, "VAD 不连续复位观测回调执行失败。"); }
    }

    private void NotifyStateClearedSafe()
    {
        if (_observer is null)
            return;
        try { _observer.OnStateCleared(); }
        catch (Exception ex) { _logger.LogWarning(ex, "VAD 状态清理观测回调执行失败。"); }
    }

    private VadLiveFeedDirective EvaluateLiveFeedSafe(in VadLiveSegment item)
    {
        if (_observer is null)
            return VadLiveFeedDirective.Feed;
        try { return _observer.EvaluateLiveFeed(in item); }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "VAD 实时送帧准入评估回调执行失败，已按跳过复位处理。");
            return item.HasDiscontinuity ? VadLiveFeedDirective.SkipAndDiscontinuityReset : VadLiveFeedDirective.SkipAndResetVad;
        }
    }

    private void NotifyCaptureInterruptedSafe()
    {
        if (_observer is null)
            return;
        try { _observer.OnCaptureInterruptedAfterReset(); }
        catch (Exception ex) { _logger.LogWarning(ex, "VAD 无主播报打断回调执行失败。"); }
    }

    private void NotifyBeforeLiveFeedSafe(in VadLiveSegment item)
    {
        if (_observer is null)
            return;
        try { _observer.OnBeforeLiveFeed(in item); }
        catch (Exception ex) { _logger.LogWarning(ex, "VAD 实时送帧前置回调执行失败。"); }
    }

    private void NotifyAfterLiveFeedSafe(in VadLiveSegment item, bool fed)
    {
        if (_observer is null)
            return;
        try { _observer.OnAfterLiveFeed(in item, fed); }
        catch (Exception ex) { _logger.LogWarning(ex, "VAD 实时送帧后置回调执行失败。"); }
    }

    private bool IsReplayCurrentSafe(long replayToken)
    {
        try { return _observer!.IsReplayCurrent(replayToken); }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "VAD 重放有效性校验回调失败，已按过期处理 (token={ReplayToken})。", replayToken);
            return false;
        }
    }

    private bool TryBeginReplaySafe(in VadReplayRequest request, in AudioSegment effectiveReplay, out WakeupFollowUp boundFollowUp)
    {
        boundFollowUp = request.FollowUp;
        try { return _observer!.TryBeginReplay(in request, in effectiveReplay, out boundFollowUp); }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "VAD 重放开始回调失败 (token={ReplayToken})。", request.ReplayToken);
            return false;
        }
    }

    private void NotifyReplayFeedEndedSafe(long replayToken)
    {
        if (_observer is null)
            return;
        try { _observer.OnReplayFeedEnded(replayToken); }
        catch (Exception ex) { _logger.LogWarning(ex, "VAD 重放结束回调执行失败 (token={ReplayToken})。", replayToken); }
    }

    private void NotifyReplayCompletedSafe(in VadReplayRequest request, in AudioSegment effectiveReplay, in WakeupFollowUp boundFollowUp)
    {
        if (_observer is null)
            return;
        try { _observer.OnReplayCompleted(in request, in effectiveReplay, in boundFollowUp); }
        catch (Exception ex) { _logger.LogWarning(ex, "VAD 重放完成回调执行失败 (token={ReplayToken})。", request.ReplayToken); }
    }
}
