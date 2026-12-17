using System.Buffers;
using System.Threading.Channels;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Modules.Recognition.Formatting;
using VoiceBox.Assistant.Modules.Recognition.Models;
using VoiceBox.Assistant.Runtime.Publications.Dispatching;
using VoiceBox.Core.Services.ASRService;
using VoiceBox.Core.Services.ASRService.Models;

namespace VoiceBox.Assistant.Modules.Recognition.Controllers;

/// <summary>
/// Owns one streaming ASR session's single pooled bounded audio channel (writable immediately on turn creation),
/// phase lifecycle (<see cref="SessionPhase"/>), streaming preview gate (<see cref="_previewLock"/> enforcing EO-20/EO-21),
/// and atomic writer-quiescence teardown.
/// </summary>
internal sealed class RecognitionSession
{
    public const int ChannelCapacity = 256;
    public const int MaxInitialAudioSamples = 48_000 * 2 * 60;

    private readonly object _stateLock = new();
    private readonly object _previewLock = new();
    private readonly RecognitionPipeline? _owner;
    private readonly Channel<PooledAudioChunk> _channel = Channel.CreateBounded<PooledAudioChunk>(new BoundedChannelOptions(ChannelCapacity)
    {
        SingleReader = false,
        SingleWriter = false,
        FullMode = BoundedChannelFullMode.Wait,
    });
    private readonly TaskCompletionSource _writersIdle = new(TaskCreationOptions.RunContinuationsAsynchronously);

    private SessionPhase _phase = SessionPhase.Opening;
    private ArrayBufferWriter<float>? _capturedAudio;
    private float[][]? _initialAudio;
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

    public RecognitionSession(
        long turnId,
        long operationId,
        bool captureAudio = false,
        CancellationToken runToken = default,
        RecognitionPipeline? owner = null)
    {
        if (turnId <= 0)
            throw new ArgumentOutOfRangeException(nameof(turnId));
        if (operationId <= 0)
            throw new ArgumentOutOfRangeException(nameof(operationId));

        TurnId = turnId;
        OperationId = operationId;
        _owner = owner;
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

    /// <summary>
    /// Accepts the started provider session on the control thread. If speech already ended before ASR start,
    /// atomically transitions straight to <see cref="SessionPhase.Finishing"/> so Finish is claimed exactly once.
    /// </summary>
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

    /// <summary>
    /// Records speech end on the control thread. When already <see cref="SessionPhase.Ready"/>, atomically transitions
    /// to <see cref="SessionPhase.Finishing"/> and returns <paramref name="readySessionId"/>; while still
    /// <see cref="SessionPhase.Opening"/>, latches pending speech end and closes audio admission.
    /// </summary>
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

    /// <summary>
    /// Atomically abandons this session. Returns the attached provider session ID if one is already attached
    /// (for asynchronous cancellation), or cancels pre-attach and drains the channel synchronously returning null.
    /// </summary>
    internal string? Abandon()
    {
        ClosePreviewPermanently();
        Volatile.Write(ref _admissionClosed, 1);

        lock (_stateLock)
        {
            if (_providerSessionId is { } sid)
                return sid;

            Volatile.Write(ref _cancelRequested, 1);
        }

        _channel.Writer.TryComplete();
        Interlocked.Exchange(ref _initialAudio, null);
        DrainAndReleaseChannel();
        return null;
    }

    /// <summary>
    /// Attaches initial pre-roll / candidate audio governed by total sample count rather than live channel
    /// chunk slots. The feed task drains this snapshot in FIFO order before reading live channel chunks.
    /// </summary>
    internal bool TryAttachInitialAudio(IReadOnlyList<float[]>? initialAudio, int maxInitialAudioSamples = MaxInitialAudioSamples)
    {
        if (initialAudio is not { Count: > 0 })
            return true;

        long totalSamples = 0;
        int nonEmptyChunks = 0;
        for (int i = 0; i < initialAudio.Count; i++)
        {
            float[] chunk = initialAudio[i];
            if (chunk is null || chunk.Length == 0)
                continue;

            totalSamples += chunk.Length;
            if (totalSamples > maxInitialAudioSamples)
                return false;
            nonEmptyChunks++;
        }

        if (nonEmptyChunks == 0)
            return true;

        var snapshot = new float[nonEmptyChunks][];
        int index = 0;
        for (int i = 0; i < initialAudio.Count; i++)
        {
            float[] chunk = initialAudio[i];
            if (chunk is { Length: > 0 })
                snapshot[index++] = chunk;
        }

        lock (_stateLock)
        {
            if (_feedStarted || IsClosing || _initialAudio is not null)
                return false;

            Volatile.Write(ref _initialAudio, snapshot);
            return true;
        }
    }

    /// <summary>
    /// Non-blocking, lock-free, pool-backed audio enqueue directly into the session's single channel.
    /// Audio callbacks allocate 0 GC heap bytes; returns true when admitted or session is already closing,
    /// false on genuine capacity overflow (VBX-CTRL-020).
    /// </summary>
    public bool TryFeedAudio(ReadOnlySpan<float> audio)
    {
        if (audio.IsEmpty)
            return true;

        Interlocked.Increment(ref _inFlightWriters);
        try
        {
            if (Volatile.Read(ref _admissionClosed) != 0)
                return true;

            PooledAudioChunk chunk = PooledAudioChunk.RentCopy(audio);
            if (_channel.Writer.TryWrite(chunk))
                return true;

            chunk.Release();
            return Volatile.Read(ref _admissionClosed) != 0;
        }
        finally
        {
            if (Interlocked.Decrement(ref _inFlightWriters) == 0 && Volatile.Read(ref _admissionClosed) != 0)
                _writersIdle.TrySetResult();
        }
    }

    public bool TryFeedOwnedAudio(float[] audio)
    {
        if (audio.Length == 0)
            return true;

        Interlocked.Increment(ref _inFlightWriters);
        try
        {
            if (Volatile.Read(ref _admissionClosed) != 0)
                return true;

            if (_channel.Writer.TryWrite(PooledAudioChunk.WrapOwned(audio)))
                return true;

            return Volatile.Read(ref _admissionClosed) != 0;
        }
        finally
        {
            if (Interlocked.Decrement(ref _inFlightWriters) == 0 && Volatile.Read(ref _admissionClosed) != 0)
                _writersIdle.TrySetResult();
        }
    }

    /// <summary>
    /// Starts the dedicated single-reader feed task draining <see cref="_channel"/> in exact FIFO order.
    /// Idempotent if BeginFinish already started feeding. Does not check <see cref="_admissionClosed"/>
    /// so utterances whose speech ended before provider startup still drain all buffered audio.
    /// </summary>
    internal bool TryStartFeeding(IStreamASRService provider)
    {
        lock (_stateLock)
        {
            if (_feedStarted || IsCancelled || _phase == SessionPhase.Terminal || _providerSessionId is null)
                return false;

            string sessionId = _providerSessionId;
            _feedStarted = true;
            _feedTask = Task.Run(() => RunFeedLoopAsync(provider, sessionId));
            return true;
        }
    }

    /// <summary>
    /// Closes streaming preview under <see cref="_previewLock"/> (strict EO-20), starts feeding if needed,
    /// closes audio admission, waits for in-flight writers to quiesce, completes the channel, and awaits full drain.
    /// </summary>
    internal async Task BeginFinishAndDrainAsync(IStreamASRService provider, TimeSpan quiescenceTimeout, CancellationToken cancellationToken)
    {
        ClosePreviewPermanently();

        // Ensure feeding started even when FinishAsync raced ahead of StartProviderSessionAsync's post-ack activation.
        _ = TryStartFeeding(provider);

        await CloseAdmissionAndQuiesceWritersAsync(quiescenceTimeout).ConfigureAwait(false);
        _channel.Writer.TryComplete();

        Task feedTask;
        lock (_stateLock)
            feedTask = _feedTask;

        if (!feedTask.IsCompleted)
            await feedTask.WaitAsync(cancellationToken).ConfigureAwait(false);
    }

    internal async Task BeginCancelAndDrainAsync(TimeSpan quiescenceTimeout)
    {
        CancellationTokenSource? ctsToCancel;
        ClosePreviewPermanently();

        Volatile.Write(ref _cancelRequested, 1);
        Interlocked.Exchange(ref _initialAudio, null);
        Task quiesceTask = CloseAdmissionAndQuiesceWritersAsync(quiescenceTimeout);
        lock (_stateLock)
        {
            _capturedAudio = null;
            ctsToCancel = ClaimStreamReadCancelLocked();
        }

        ExecuteStreamReadCancel(ctsToCancel);
        await quiesceTask.ConfigureAwait(false);
        _channel.Writer.TryComplete();

        Task feedTask;
        lock (_stateLock)
            feedTask = _feedTask;

        if (!feedTask.IsCompleted)
        {
            try { await feedTask.WaitAsync(quiescenceTimeout).ConfigureAwait(false); }
            catch (TimeoutException) { }
        }

        DrainAndReleaseChannel();
    }

    internal void OpenPreview(AssistantEventPublisher? events)
    {
        lock (_previewLock)
        {
            if (_previewClosed || _previewOpen)
                return;

            _previewOpen = true;
            if (_latestPreview is { } pending)
            {
                _latestPreview = null;
                TryPublishPreviewLocked(in pending, events);
            }
        }
    }

    internal void ClosePreview()
    {
        lock (_previewLock)
            _previewOpen = false;
    }

    internal void TryPublishPreview(AsrResult raw, AssistantEventPublisher? events)
    {
        var snapshot = new PreviewSnapshot(raw.Text ?? string.Empty, raw.CommittedText, raw.UncommittedText, raw.Language ?? string.Empty);
        lock (_previewLock)
        {
            if (_previewClosed)
                return;

            _latestPreview = snapshot;
            TryPublishPreviewLocked(in snapshot, events);
        }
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
        Interlocked.Exchange(ref _initialAudio, null);
        Interlocked.Increment(ref _pendingClearGeneration);
        DrainAndReleaseChannel();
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
            if (_streamReaderClaimed ||
                IsCancelled ||
                _phase is (SessionPhase.Finishing or SessionPhase.Terminal) ||
                _providerSessionId is null ||
                _streamReadCts is null)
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

        return waitTask.WaitAsync(timeout);
    }

    internal void MarkTerminal()
    {
        CancellationTokenSource? ctsToCancel;
        CancellationTokenSource? ctsToDispose = null;
        ClosePreviewPermanently();

        Volatile.Write(ref _admissionClosed, 1);
        Volatile.Write(ref _cancelRequested, 1);
        Interlocked.Exchange(ref _initialAudio, null);
        _channel.Writer.TryComplete();

        lock (_stateLock)
        {
            _phase = SessionPhase.Terminal;
            _capturedAudio = null;
            ctsToCancel = ClaimStreamReadCancelLocked();
            if (ctsToCancel is null)
                ctsToDispose = TryTakeStreamReadCtsForDisposalLocked();
        }

        DrainAndReleaseChannel();

        if (ctsToCancel is not null)
            ExecuteStreamReadCancel(ctsToCancel);
        else
            ctsToDispose?.Dispose();
    }

    private void ClosePreviewPermanently()
    {
        lock (_previewLock)
        {
            _previewOpen = false;
            _previewClosed = true;
            _latestPreview = null;
        }
    }

    private async Task RunFeedLoopAsync(IStreamASRService provider, string sessionId)
    {
        ChannelReader<PooledAudioChunk> reader = _channel.Reader;
        try
        {
            int clearGeneration = Volatile.Read(ref _pendingClearGeneration);
            float[][]? initialAudio = Interlocked.Exchange(ref _initialAudio, null);
            if (initialAudio is not null)
            {
                for (int i = 0; i < initialAudio.Length; i++)
                {
                    if (IsCancelled)
                        return;
                    if (Volatile.Read(ref _pendingClearGeneration) != clearGeneration)
                        break;

                    FeedChunkToProvider(provider, sessionId, initialAudio[i]);
                }
            }

            while (await reader.WaitToReadAsync().ConfigureAwait(false))
            {
                while (reader.TryRead(out PooledAudioChunk chunk))
                {
                    try
                    {
                        if (IsCancelled)
                            continue;

                        FeedChunkToProvider(provider, sessionId, chunk.Span);
                    }
                    finally
                    {
                        chunk.Release();
                    }
                }
            }
        }
        catch (Exception ex)
        {
            MarkAudioFeedFailed(ex);
            DrainAndReleaseChannel();
            _owner?.ScheduleAudioFeedFailure(this);
        }
        finally
        {
            Interlocked.Exchange(ref _initialAudio, null);
            DrainAndReleaseChannel();
        }
    }

    private void FeedChunkToProvider(IStreamASRService provider, string sessionId, ReadOnlySpan<float> samples)
    {
        provider.FeedAudio(sessionId, samples);
        if (Volatile.Read(ref _capturedAudio) is not null)
        {
            lock (_stateLock)
                _capturedAudio?.Write(samples);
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

        try { await _writersIdle.Task.WaitAsync(timeout).ConfigureAwait(false); }
        catch (TimeoutException) { }
    }

    private void DrainAndReleaseChannel()
    {
        while (_channel.Reader.TryRead(out PooledAudioChunk chunk))
            chunk.Release();
    }

    private void TryPublishPreviewLocked(in PreviewSnapshot raw, AssistantEventPublisher? events)
    {
        if (!_previewOpen || _previewClosed || events is null)
            return;

        string text = AsrTextNormalizer.Sanitize(raw.Text);
        if (string.IsNullOrEmpty(text) || !events.AllowsPublish(TurnId))
            return;

        string? committed = raw.CommittedText is null ? null : AsrTextNormalizer.Sanitize(raw.CommittedText);
        string? uncommitted = raw.UncommittedText is null ? null : AsrTextNormalizer.Sanitize(raw.UncommittedText);
        var key = new PreviewSnapshot(text, committed, uncommitted, raw.Language);
        if (_lastPublishedPreview == key)
            return;

        _lastPublishedPreview = key;
        try
        {
            // Strict EO-20: lock-free non-blocking enqueue onto AssistantEventPublisher's unbounded channel
            // while holding RecognitionSession._previewLock.
            events.PublishUserSpeaking(new UserSpeakingEventArgs
            {
                Text = text,
                CommittedText = committed,
                UncommittedText = uncommitted,
                Language = raw.Language,
            });
        }
        catch (ObjectDisposedException) { }
        catch (InvalidOperationException) { }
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
        try { ctsToCancel.Cancel(); }
        catch (ObjectDisposedException) { }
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
}
