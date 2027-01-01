using System.Buffers;
using System.Threading.Channels;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Capabilities.Recognition.Contracts;
using VoiceBox.Assistant.CoreDomain.Contracts;
using VoiceBox.Assistant.CoreDomain.Text;
using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.AsrService;
using VoiceBox.Core.Services.AsrService.Models;

namespace VoiceBox.Assistant.Capabilities.Recognition.Controllers;

/// <summary>
/// 持有单回合流式 ASR 会话的有界 <see cref="AudioSegment"/> 通道（实现 <see cref="IAudioSegmentSink"/>）、
/// 阶段状态机、叶锁预览闸门（<c>_previewLock</c>）、热缓存音频快照捕获以及 Dekker 无锁写者静默排空。
/// </summary>
internal sealed class RecognitionSession : IAudioSegmentSink
{
    public const int ChannelCapacity = 4096;
    public const int MaxInitialAudioSamples = 48_000 * 2 * 60;
    private const int FeedScratchSamples = 4096;

    private readonly Lock _stateLock = new();
    private readonly object _previewLock = new();
    private readonly AudioTrack _processedTrack;
    private readonly TimeProvider _timeProvider;
    private readonly RecognitionPipeline? _owner;
    private readonly Channel<QueuedSegment> _channel = Channel.CreateBounded<QueuedSegment>(new BoundedChannelOptions(ChannelCapacity)
    {
        SingleReader = false,
        SingleWriter = false,
        FullMode = BoundedChannelFullMode.Wait,
    });
    private readonly TaskCompletionSource _writersIdle = new(TaskCreationOptions.RunContinuationsAsynchronously);
    private IDisposable? _turnTokenLease;

    private SessionPhase _phase = SessionPhase.Opening;
    private ArrayBufferWriter<float>? _capturedAudio;
    private AudioSegment _initialSegment;
    private long _initialTrackGeneration;
    private string? _providerSessionId;
    private Task _feedTask = Task.CompletedTask;
    private Exception? _audioFeedFailure;
    private Exception? _streamFailure;
    private PreviewSnapshot? _latestPreview;
    private PreviewSnapshot? _lastPublishedPreview;
    private CancellationTokenSource? _streamReadCts;
    private TaskCompletionSource? _streamReaderCompleted;
    private TimeSpan _pendingSpeechDuration;
    private bool _speechEndedBeforeReady;
    private bool _feedStarted;
    private bool _streamReadCancelRequested;
    private int _activeCancelCalls;
    private bool _streamReaderClaimed;
    private bool _streamReaderExited;
    private int _admissionClosed;
    private int _cancelRequested;
    private int _inFlightWriters;
    private int _pendingClearGeneration;
    private bool _previewOpen;
    private bool _previewClosed;
    private bool _publishingPreview;
    private int _previewPublisherThreadId;
    private int _previewClosedFlag;

    public RecognitionSession(
        long turnId,
        long operationId,
        AudioTrack processedTrack,
        TimeProvider timeProvider,
        bool captureAudio = false,
        CancellationToken runToken = default,
        RecognitionPipeline? owner = null,
        IDisposable? turnTokenLease = null)
    {
        if (turnId <= 0)
            throw new ArgumentOutOfRangeException(nameof(turnId));
        if (operationId <= 0)
            throw new ArgumentOutOfRangeException(nameof(operationId));

        TurnId = turnId;
        OperationId = operationId;
        _processedTrack = processedTrack ?? throw new ArgumentNullException(nameof(processedTrack));
        _timeProvider = timeProvider ?? throw new ArgumentNullException(nameof(timeProvider));
        _owner = owner;
        _turnTokenLease = turnTokenLease;
        _capturedAudio = captureAudio ? new ArrayBufferWriter<float>() : null;
        _streamReadCts = runToken.CanBeCanceled ? CancellationTokenSource.CreateLinkedTokenSource(runToken) : new CancellationTokenSource();
    }

    public long TurnId { get; }

    public long OperationId { get; }

    public string? ProviderSessionId
    {
        get { lock (_stateLock) return _providerSessionId; }
    }

    internal bool IsAcceptedByControl
    {
        get { lock (_stateLock) return _phase is (SessionPhase.Ready or SessionPhase.Finishing); }
    }

    internal bool IsTerminal
    {
        get { lock (_stateLock) return _phase == SessionPhase.Terminal; }
    }

    internal bool IsCancelled => Volatile.Read(ref _cancelRequested) != 0;

    internal bool IsClosing => Volatile.Read(ref _admissionClosed) != 0 || IsCancelled || IsTerminal;

    internal Exception? AudioFeedFailure
    {
        get { lock (_stateLock) return _audioFeedFailure; }
    }

    internal Exception? StreamFailure
    {
        get { lock (_stateLock) return _streamFailure; }
    }

    public bool TryWriteSegment(in AudioSegment segment, long expectedTrackGeneration = 0) => TryAdvanceAudio(in segment, expectedTrackGeneration);

    public bool TryAttach(string providerSessionId)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(providerSessionId);
        lock (_stateLock)
        {
            if (_phase != SessionPhase.Opening || IsCancelled || _providerSessionId is not null)
                return false;

            _providerSessionId = providerSessionId;
            return true;
        }
    }

    internal bool TryAcceptStarted(string providerSessionId, out bool speechAlreadyEnded, out TimeSpan speechDuration)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(providerSessionId);
        speechAlreadyEnded = false;
        speechDuration = TimeSpan.Zero;
        bool closePreview = false;

        lock (_stateLock)
        {
            if (_phase != SessionPhase.Opening || IsCancelled || !StringComparer.Ordinal.Equals(_providerSessionId, providerSessionId))
                return false;

            speechAlreadyEnded = _speechEndedBeforeReady;
            speechDuration = _pendingSpeechDuration;
            _speechEndedBeforeReady = false;
            _pendingSpeechDuration = TimeSpan.Zero;
            if (speechAlreadyEnded)
            {
                _phase = SessionPhase.Finishing;
                Volatile.Write(ref _admissionClosed, 1);
                closePreview = true;
            }
            else
            {
                _phase = SessionPhase.Ready;
            }
        }

        if (closePreview)
            ClosePreviewPermanently();

        return true;
    }

    internal bool TryMarkSpeechEnded(TimeSpan duration, out string? readySessionId)
    {
        readySessionId = null;
        bool closePreview = false;
        bool handled = false;

        lock (_stateLock)
        {
            if (IsCancelled)
                return false;

            if (_phase == SessionPhase.Ready && _providerSessionId is { } sid)
            {
                _phase = SessionPhase.Finishing;
                Volatile.Write(ref _admissionClosed, 1);
                readySessionId = sid;
                closePreview = true;
                handled = true;
            }
            else if (_phase == SessionPhase.Opening && !_speechEndedBeforeReady)
            {
                Volatile.Write(ref _admissionClosed, 1);
                _speechEndedBeforeReady = true;
                _pendingSpeechDuration = duration;
                handled = true;
            }
        }

        if (closePreview)
            ClosePreviewPermanently();

        return handled;
    }

    internal string? Abandon()
    {
        ClosePreviewPermanently();
        Volatile.Write(ref _admissionClosed, 1);

        CancellationTokenSource? ctsToDispose = null;
        lock (_stateLock)
        {
            Volatile.Write(ref _cancelRequested, 1);
            _initialSegment = AudioSegment.Empty;
            _initialTrackGeneration = 0;
            _capturedAudio = null;
            if (_providerSessionId is { } sid)
                return sid;

            // provider 尚未绑定即放弃：直接收敛至 Terminal 并回收链接 CTS，杜绝长生命周期 runToken 回调泄漏。
            _phase = SessionPhase.Terminal;
            ctsToDispose = TryTakeStreamReadCtsForDisposalLocked();
        }

        ctsToDispose?.Dispose();
        _channel.Writer.TryComplete();
        DrainChannel();
        Interlocked.Exchange(ref _turnTokenLease, null)?.Dispose();
        return null;
    }

    internal bool TryAttachInitialSegment(in AudioSegment initialSegment, long expectedTrackGeneration = 0, int maxInitialAudioSamples = MaxInitialAudioSamples)
    {
        if (!initialSegment.IsNonEmpty)
            return true;

        if (initialSegment.Length > maxInitialAudioSamples)
            return false;

        lock (_stateLock)
        {
            if (_feedStarted || IsClosing || _initialSegment.IsNonEmpty)
                return false;

            _initialSegment = initialSegment;
            _initialTrackGeneration = expectedTrackGeneration;
            return true;
        }
    }

    public bool TryAdvanceAudio(in AudioSegment segment, long expectedTrackGeneration = 0)
    {
        if (!segment.IsNonEmpty)
            return true;

        Interlocked.Increment(ref _inFlightWriters);
        try
        {
            if (Volatile.Read(ref _admissionClosed) != 0)
                return true;

            var queued = new QueuedSegment(segment, expectedTrackGeneration, Volatile.Read(ref _pendingClearGeneration));
            if (_channel.Writer.TryWrite(queued))
                return true;

            return Volatile.Read(ref _admissionClosed) != 0;
        }
        finally
        {
            if (Interlocked.Decrement(ref _inFlightWriters) == 0 && Volatile.Read(ref _admissionClosed) != 0)
                _writersIdle.TrySetResult();
        }
    }

    internal bool TryStartFeeding(IStreamingAsrService provider)
    {
        string sessionId;
        var feedStarted = new TaskCompletionSource<Task>(TaskCreationOptions.RunContinuationsAsynchronously);
        lock (_stateLock)
        {
            if (_feedStarted || IsCancelled || _phase == SessionPhase.Terminal || _providerSessionId is null)
                return false;

            sessionId = _providerSessionId;
            _feedStarted = true;
            _feedTask = feedStarted.Task.Unwrap();
        }

        Task feedTask;
        try
        {
            feedTask = Task.Run(() => RunFeedLoopAsync(provider, sessionId));
        }
        catch
        {
            feedStarted.TrySetResult(Task.CompletedTask);
            throw;
        }

        feedStarted.TrySetResult(feedTask);
        lock (_stateLock)
            _feedTask = feedTask;

        _owner?.TrackFeedTask(this, feedTask);
        return true;
    }

    internal async Task BeginFinishAndDrainAsync(IStreamingAsrService provider, TimeSpan quiescenceTimeout, CancellationToken cancellationToken)
    {
        ClosePreviewPermanently();
        _ = TryStartFeeding(provider);

        await CloseAdmissionAndQuiesceWritersAsync(quiescenceTimeout).ConfigureAwait(false);
        _channel.Writer.TryComplete();

        Task feedTask;
        lock (_stateLock)
            feedTask = _feedTask;

        if (!feedTask.IsCompleted)
            await feedTask.WaitAsync(quiescenceTimeout, _timeProvider, cancellationToken).ConfigureAwait(false);
    }

    internal async Task BeginCancelAndDrainAsync(TimeSpan quiescenceTimeout, bool skipFeedDrainWait = false)
    {
        CancellationTokenSource? ctsToCancel;
        ClosePreviewPermanently();

        Volatile.Write(ref _cancelRequested, 1);
        Task quiesceTask = CloseAdmissionAndQuiesceWritersAsync(quiescenceTimeout);
        lock (_stateLock)
        {
            _initialSegment = AudioSegment.Empty;
            _initialTrackGeneration = 0;
            _capturedAudio = null;
            ctsToCancel = ClaimStreamReadCancelLocked();
        }

        ExecuteStreamReadCancel(ctsToCancel);
        await quiesceTask.ConfigureAwait(false);
        _channel.Writer.TryComplete();

        if (!skipFeedDrainWait)
        {
            Task feedTask;
            lock (_stateLock)
                feedTask = _feedTask;

            if (!feedTask.IsCompleted)
            {
                try { await feedTask.WaitAsync(quiescenceTimeout, _timeProvider).ConfigureAwait(false); }
                catch (TimeoutException) { }
            }
        }

        DrainChannel();
    }

    internal void OpenPreview(IRecognitionObserver? observer)
    {
        if (observer is null || Volatile.Read(ref _previewClosedFlag) != 0)
            return;

        bool shouldDrain = false;
        lock (_previewLock)
        {
            if (_previewClosed || _previewOpen)
                return;

            _previewOpen = true;
            if (_latestPreview.HasValue && !_publishingPreview)
            {
                _publishingPreview = true;
                _previewPublisherThreadId = Environment.CurrentManagedThreadId;
                shouldDrain = true;
            }
        }

        if (shouldDrain)
            DrainPendingPreviewsOutsideLock(observer);
    }

    internal void ClosePreview()
    {
        lock (_previewLock)
            _previewOpen = false;
    }

    internal void TryPublishPreview(AsrResult raw, IRecognitionObserver? observer)
    {
        var snapshot = new PreviewSnapshot(raw.Text ?? string.Empty, raw.CommittedText, raw.UncommittedText, raw.Language ?? string.Empty);
        if (observer is null || Volatile.Read(ref _previewClosedFlag) != 0)
            return;

        // 外部说话人解析与事件发布均在 _previewLock 外以单发布者串行排空执行：无锁内回调、保时序、去重且异常可重试。
        bool shouldDrain = false;
        lock (_previewLock)
        {
            if (_previewClosed)
                return;

            _latestPreview = snapshot;
            if (_previewOpen && !_publishingPreview)
            {
                _publishingPreview = true;
                _previewPublisherThreadId = Environment.CurrentManagedThreadId;
                shouldDrain = true;
            }
        }

        if (shouldDrain)
            DrainPendingPreviewsOutsideLock(observer);
    }

    internal void MarkStreamFailed(Exception failure)
    {
        CancellationTokenSource? ctsToCancel;
        ClosePreviewPermanently();

        Volatile.Write(ref _cancelRequested, 1);
        Volatile.Write(ref _admissionClosed, 1);
        lock (_stateLock)
        {
            _streamFailure ??= failure;
            _capturedAudio = null;
            ctsToCancel = ClaimStreamReadCancelLocked();
        }

        ExecuteStreamReadCancel(ctsToCancel);
    }

    internal void MarkAudioFeedFailed(Exception failure)
    {
        ClosePreviewPermanently();

        Volatile.Write(ref _cancelRequested, 1);
        Volatile.Write(ref _admissionClosed, 1);
        lock (_stateLock)
        {
            _audioFeedFailure ??= failure;
            _capturedAudio = null;
        }
    }

    internal void ClearPendingAudio()
    {
        lock (_stateLock)
        {
            _initialSegment = AudioSegment.Empty;
            _initialTrackGeneration = 0;
            // 先排空旧通道再递增 clearGeneration，防止新写入被误清同时跳过旧代次残余段。
            DrainChannel();
            Interlocked.Increment(ref _pendingClearGeneration);
        }
    }

    internal ReadOnlyMemory<float> TakeAudioSnapshot()
    {
        lock (_stateLock)
        {
            ReadOnlyMemory<float> samples = _capturedAudio?.WrittenMemory ?? default;
            _capturedAudio = null;
            return samples;
        }
    }

    internal bool TryClaimStreamReader(out string providerSessionId, out CancellationToken streamToken)
    {
        lock (_stateLock)
        {
            if (_streamReaderClaimed
                || IsCancelled
                || _phase is (SessionPhase.Finishing or SessionPhase.Terminal)
                || _providerSessionId is null
                || _streamReadCts is null)
            {
                providerSessionId = string.Empty;
                streamToken = default;
                return false;
            }

            _streamReaderClaimed = true;
            _streamReaderCompleted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            providerSessionId = _providerSessionId;
            streamToken = _streamReadCts.Token;
            return true;
        }
    }

    internal void MarkStreamReaderExited()
    {
        CancellationTokenSource? ctsToDispose;
        TaskCompletionSource? completed;
        lock (_stateLock)
        {
            _streamReaderExited = true;
            ctsToDispose = TryTakeStreamReadCtsForDisposalLocked();
            completed = _streamReaderCompleted;
            _streamReaderCompleted = null;
        }

        ctsToDispose?.Dispose();
        completed?.TrySetResult();
    }

    internal void CancelStreamReader()
    {
        CancellationTokenSource? ctsToCancel;
        lock (_stateLock)
            ctsToCancel = ClaimStreamReadCancelLocked();

        ExecuteStreamReadCancel(ctsToCancel);
    }

    internal Task WaitForStreamReaderExitAsync(TimeSpan timeout)
    {
        Task? waitTask;
        lock (_stateLock)
        {
            if (!_streamReaderClaimed || _streamReaderExited || _streamReaderCompleted is null)
                return Task.CompletedTask;

            waitTask = _streamReaderCompleted.Task;
        }

        return waitTask.WaitAsync(timeout, _timeProvider);
    }

    internal void MarkTerminal()
    {
        CancellationTokenSource? ctsToCancel;
        CancellationTokenSource? ctsToDispose = null;
        ClosePreviewPermanently();

        Volatile.Write(ref _admissionClosed, 1);
        Volatile.Write(ref _cancelRequested, 1);
        _channel.Writer.TryComplete();

        lock (_stateLock)
        {
            _phase = SessionPhase.Terminal;
            _initialSegment = AudioSegment.Empty;
            _initialTrackGeneration = 0;
            _capturedAudio = null;
            ctsToCancel = ClaimStreamReadCancelLocked();
            if (ctsToCancel is null)
                ctsToDispose = TryTakeStreamReadCtsForDisposalLocked();
        }

        DrainChannel();

        try
        {
            if (ctsToCancel is not null)
                ExecuteStreamReadCancel(ctsToCancel);
            else
                ctsToDispose?.Dispose();
        }
        finally
        {
            Interlocked.Exchange(ref _turnTokenLease, null)?.Dispose();
        }
    }

    private void ClosePreviewPermanently()
    {
        Volatile.Write(ref _previewClosedFlag, 1);
        lock (_previewLock)
        {
            _previewOpen = false;
            _previewClosed = true;
            _latestPreview = null;
            // EO-20 关闭屏障：等待在途锁外预览发布完成，确保 Finish/终态之后不再有任何 UserSpeaking 入队。
            while (_publishingPreview && _previewPublisherThreadId != Environment.CurrentManagedThreadId)
                Monitor.Wait(_previewLock);
        }
    }

    private async Task RunFeedLoopAsync(IStreamingAsrService provider, string sessionId)
    {
        ChannelReader<QueuedSegment> reader = _channel.Reader;
        AudioTrackReader feedReader = new(_processedTrack);
        float[] feedScratch = ArrayPool<float>.Shared.Rent(FeedScratchSamples);
        try
        {
            AudioSegment initialSegment;
            long initialTrackGeneration;
            int initialClearGeneration;
            lock (_stateLock)
            {
                initialClearGeneration = Volatile.Read(ref _pendingClearGeneration);
                initialSegment = _initialSegment;
                initialTrackGeneration = _initialTrackGeneration;
                _initialSegment = AudioSegment.Empty;
                _initialTrackGeneration = 0;
            }

            if (initialSegment.IsNonEmpty)
                FeedSegmentFromTrack(provider, sessionId, feedReader, in initialSegment, initialTrackGeneration, feedScratch, initialClearGeneration);

            while (await reader.WaitToReadAsync().ConfigureAwait(false))
            {
                while (reader.TryRead(out QueuedSegment queued))
                {
                    if (IsCancelled || queued.ClearGeneration != Volatile.Read(ref _pendingClearGeneration))
                        continue;

                    AudioSegment segment = queued.Segment;
                    FeedSegmentFromTrack(provider, sessionId, feedReader, in segment, queued.ExpectedTrackGeneration, feedScratch, queued.ClearGeneration);
                }
            }
        }
        catch (Exception ex)
        {
            if (!IsCancelled)
            {
                MarkAudioFeedFailed(ex);
                DrainChannel();
                _owner?.ScheduleAudioFeedFailure(this);
            }
        }
        finally
        {
            lock (_stateLock)
            {
                _initialSegment = AudioSegment.Empty;
                _initialTrackGeneration = 0;
            }

            DrainChannel();
            ArrayPool<float>.Shared.Return(feedScratch);
        }
    }

    private void FeedSegmentFromTrack(
        IStreamingAsrService provider,
        string sessionId,
        AudioTrackReader feedReader,
        in AudioSegment segment,
        long expectedGeneration,
        float[] scratch,
        int clearGeneration)
    {
        long cursor = segment.StartSample;
        long end = segment.EndSampleExclusive;
        long lockedGeneration = expectedGeneration;

        while (cursor < end)
        {
            if (IsCancelled || Volatile.Read(ref _pendingClearGeneration) != clearGeneration)
                return;

            int chunkLen = (int)Math.Min(FeedScratchSamples, end - cursor);
            var sub = new AudioSegment(segment.StreamEpoch, cursor, cursor + chunkLen);
            AudioReadStatus status = feedReader.TryReadExact(in sub, lockedGeneration, scratch.AsSpan(0, chunkLen), out int read);
            if (status != AudioReadStatus.Ok)
            {
                if (IsCancelled || Volatile.Read(ref _pendingClearGeneration) != clearGeneration)
                    return;

                throw new InvalidOperationException($"AudioBuffer read failed for recognition session '{sessionId}' segment {sub}: status={status}.");
            }

            if (IsCancelled || Volatile.Read(ref _pendingClearGeneration) != clearGeneration)
                return;

            if (lockedGeneration == 0)
                lockedGeneration = feedReader.TimelineGeneration;

            ReadOnlySpan<float> span = scratch.AsSpan(0, read);
            provider.FeedAudio(span, sessionId);

            if (Volatile.Read(ref _capturedAudio) is not null)
            {
                lock (_stateLock)
                    _capturedAudio?.Write(span);
            }

            cursor += read;
        }
    }

    private async Task CloseAdmissionAndQuiesceWritersAsync(TimeSpan timeout)
    {
        Volatile.Write(ref _admissionClosed, 1);
        Interlocked.MemoryBarrier();
        if (Volatile.Read(ref _inFlightWriters) == 0)
        {
            _writersIdle.TrySetResult();
            return;
        }

        try { await _writersIdle.Task.WaitAsync(timeout, _timeProvider).ConfigureAwait(false); }
        catch (TimeoutException) { }
    }

    private void DrainChannel()
    {
        while (_channel.Reader.TryRead(out _))
        {
        }
    }

    private bool TryBuildPreviewEventLocked(
        in PreviewSnapshot raw,
        AssistantUserIdentity speaker,
        out UserSpeakingEventArgs args,
        out PreviewSnapshot key)
    {
        args = null!;
        key = default;
        if (!_previewOpen || _previewClosed)
            return false;

        string text = TranscriptTextRules.Sanitize(raw.Text);
        if (string.IsNullOrEmpty(text))
            return false;

        string? committed = raw.CommittedText is null ? null : TranscriptTextRules.Sanitize(raw.CommittedText);
        string? uncommitted = raw.UncommittedText is null ? null : TranscriptTextRules.Sanitize(raw.UncommittedText);
        key = new PreviewSnapshot(text, committed, uncommitted, raw.Language);
        if (_lastPublishedPreview == key)
            return false;

        args = new UserSpeakingEventArgs
        {
            Text = text,
            CommittedText = committed,
            UncommittedText = uncommitted,
            Language = raw.Language,
            User = speaker,
        };
        return true;
    }

    private void DrainPendingPreviewsOutsideLock(IRecognitionObserver observer)
    {
        bool cleared = false;
        try
        {
            while (true)
            {
                PreviewSnapshot raw;
                lock (_previewLock)
                {
                    if (_previewClosed || !_previewOpen || _latestPreview is not { } pending)
                    {
                        ClearPreviewPublisherLocked();
                        cleared = true;
                        return;
                    }

                    raw = pending;
                    _latestPreview = null;
                }

                if (Volatile.Read(ref _previewClosedFlag) != 0
                    || !observer.TryResolvePreviewSpeaker(TurnId, out AssistantUserIdentity speaker))
                {
                    lock (_previewLock)
                    {
                        if (!_previewClosed && _latestPreview is null)
                            _latestPreview = raw;
                        ClearPreviewPublisherLocked();
                        cleared = true;
                    }

                    return;
                }

                UserSpeakingEventArgs? args = null;
                PreviewSnapshot key = default;
                lock (_previewLock)
                {
                    if (!_previewClosed && _previewOpen)
                        _ = TryBuildPreviewEventLocked(in raw, speaker, out args, out key);
                }

                if (args is null)
                    continue;

                try
                {
                    observer.PublishUserSpeaking(TurnId, args);
                }
                catch (ObjectDisposedException)
                {
                    return;
                }

                lock (_previewLock)
                {
                    if (!_previewClosed)
                        _lastPublishedPreview = key;
                }
            }
        }
        finally
        {
            if (!cleared)
            {
                lock (_previewLock)
                    ClearPreviewPublisherLocked();
            }
        }
    }

    private void ClearPreviewPublisherLocked()
    {
        _publishingPreview = false;
        _previewPublisherThreadId = 0;
        Monitor.PulseAll(_previewLock);
    }

    private CancellationTokenSource? ClaimStreamReadCancelLocked()
    {
        if (_streamReadCts is null || _streamReadCancelRequested)
            return null;

        _streamReadCancelRequested = true;
        _activeCancelCalls++;
        return _streamReadCts;
    }

    private void ExecuteStreamReadCancel(CancellationTokenSource? ctsToCancel)
    {
        if (ctsToCancel is null)
            return;

        CancellationTokenSource? ctsToDispose = null;
        try { ctsToCancel.Cancel(throwOnFirstException: false); }
        catch (ObjectDisposedException) { }
        catch (AggregateException) { }
        finally
        {
            lock (_stateLock)
            {
                _activeCancelCalls--;
                ctsToDispose = TryTakeStreamReadCtsForDisposalLocked();
            }
        }

        ctsToDispose?.Dispose();
    }

    private CancellationTokenSource? TryTakeStreamReadCtsForDisposalLocked()
    {
        if (_streamReadCts is null || _phase != SessionPhase.Terminal || _activeCancelCalls > 0 || (_streamReaderClaimed && !_streamReaderExited))
            return null;

        CancellationTokenSource cts = _streamReadCts;
        _streamReadCts = null;
        return cts;
    }

    private enum SessionPhase : byte
    {
        Opening,
        Ready,
        Finishing,
        Terminal,
    }

    private readonly record struct PreviewSnapshot(string Text, string? CommittedText, string? UncommittedText, string Language);

    private readonly record struct QueuedSegment(AudioSegment Segment, long ExpectedTrackGeneration, int ClearGeneration);
}
