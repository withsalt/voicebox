using System.Buffers;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Modules.Recognition.Contracts;
using VoiceBox.Assistant.Modules.Recognition.Formatting;
using VoiceBox.Assistant.Modules.Recognition.Models;

namespace VoiceBox.Assistant.Modules.Recognition.Controllers;

internal sealed class RecognitionSession
{
    private readonly object _lock = new();
    private readonly Queue<float[]> _bootstrapAudio = new();
    private readonly Queue<float[]> _pendingAudio = new();
    private ArrayBufferWriter<float>? _capturedAudio;
    private string? _providerSessionId;
    private bool _finishing;
    private bool _terminal;
    private bool _audioAdmissionOpen;
    private bool _previewOpen;
    private Exception? _audioFeedFailure;
    private Exception? _streamFailure;
    private RecognitionTranscriptSnapshot? _latestSnapshot;
    private PublishedPreviewKey? _lastPublishedPreview;
    private CancellationTokenSource? _streamReadCts;
    private bool _streamReadCancelRequested;
    private int _activeCancelCalls;
    private bool _streamReaderClaimed;
    private bool _streamReaderExited;
    private TaskCompletionSource? _streamReaderCompleted;
    private TaskCompletionSource? _feedIdleWaiter;
    private volatile int _hasFeedIdleWaiter;
    private int _drainActive;
    private int _directFeedActive;

    public RecognitionSession(
        long turnId,
        long operationId,
        bool captureAudio = false,
        CancellationToken runToken = default,
        CancellationToken prepareToken = default)
    {
        if (turnId <= 0)
            throw new ArgumentOutOfRangeException(nameof(turnId));
        if (operationId <= 0)
            throw new ArgumentOutOfRangeException(nameof(operationId));

        TurnId = turnId;
        OperationId = operationId;
        _capturedAudio = captureAudio ? new ArrayBufferWriter<float>() : null;
        _streamReadCts = CreateLinkedStreamCts(runToken, prepareToken);
    }

    public long TurnId { get; }

    public long OperationId { get; }

    public string? ProviderSessionId
    {
        get { lock (_lock) return _providerSessionId; }
    }

    public bool HasPendingAudio
    {
        get { lock (_lock) return _bootstrapAudio.Count != 0 || _pendingAudio.Count != 0; }
    }

    internal bool IsTerminal
    {
        get { lock (_lock) return _terminal; }
    }

    internal bool IsClosing
    {
        get { lock (_lock) return _finishing || _terminal; }
    }

    internal bool IsFeedActive => Volatile.Read(ref _drainActive) != 0 || Volatile.Read(ref _directFeedActive) != 0;

    internal Exception? AudioFeedFailure
    {
        get { lock (_lock) return _audioFeedFailure; }
    }

    internal Exception? StreamFailure
    {
        get { lock (_lock) return _streamFailure; }
    }

    internal RecognitionTranscriptSnapshot? LatestSnapshot
    {
        get { lock (_lock) return _latestSnapshot; }
    }

    internal void MarkAudioFeedFailed(Exception failure)
    {
        lock (_lock)
        {
            _audioFeedFailure ??= failure;
            _capturedAudio = null;
            _finishing = true;
            _previewOpen = false;
            _bootstrapAudio.Clear();
            _pendingAudio.Clear();
        }
    }

    internal void MarkStreamFailed(Exception failure)
    {
        CancellationTokenSource? ctsToCancel = null;
        lock (_lock)
        {
            _streamFailure ??= failure;
            _capturedAudio = null;
            _finishing = true;
            _previewOpen = false;
            _bootstrapAudio.Clear();
            _pendingAudio.Clear();
            ctsToCancel = ClaimStreamReadCancelLocked();
        }

        ExecuteStreamReadCancel(ctsToCancel);
    }

    internal void OpenPreview(IRecognitionPreviewSink? previewSink)
    {
        lock (_lock)
        {
            if (_finishing || _terminal || _previewOpen)
                return;

            _previewOpen = true;
            if (_latestSnapshot is { } pending)
                TryPublishPreviewLocked(in pending, previewSink);
        }
    }

    internal void ClosePreview()
    {
        lock (_lock)
            _previewOpen = false;
    }

    internal void TryPublishPreview(in RecognitionTranscriptSnapshot raw, IRecognitionPreviewSink? previewSink)
    {
        lock (_lock)
        {
            _latestSnapshot = raw;
            TryPublishPreviewLocked(in raw, previewSink);
        }
    }

    public bool TryAttach(string providerSessionId)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(providerSessionId);
        lock (_lock)
        {
            if (_finishing || _terminal || _providerSessionId is not null)
                return false;

            _providerSessionId = providerSessionId;
            return true;
        }
    }

    internal bool TryClaimStreamReader(out string providerSessionId, out CancellationToken streamToken)
    {
        lock (_lock)
        {
            if (_streamReaderClaimed || _finishing || _terminal || _providerSessionId is null || _streamReadCts is null)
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
        lock (_lock)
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
        lock (_lock)
            ctsToCancel = ClaimStreamReadCancelLocked();

        ExecuteStreamReadCancel(ctsToCancel);
    }

    internal Task WaitForStreamReaderExitAsync(TimeSpan timeout)
    {
        Task? waitTask;
        lock (_lock)
        {
            if (!_streamReaderClaimed || _streamReaderExited || _streamReaderCompleted is null)
                return Task.CompletedTask;

            waitTask = _streamReaderCompleted.Task;
        }

        return waitTask.WaitAsync(timeout);
    }

    public bool TryEnqueue(ReadOnlySpan<float> audio, int? capacity = null)
    {
        if (audio.IsEmpty)
            return true;

        lock (_lock)
        {
            if (_finishing || _terminal)
                return false;
            if (capacity is { } limit && _bootstrapAudio.Count + _pendingAudio.Count >= limit)
                return false;

            _pendingAudio.Enqueue(audio.ToArray());
            return true;
        }
    }

    /// <summary>
    /// Takes ownership of an already materialized bootstrap batch. The caller must not retain or
    /// mutate the arrays after this method succeeds.
    /// </summary>
    internal bool TryEnqueueOwnedBootstrap(IReadOnlyList<float[]> audio, int capacity)
    {
        ArgumentNullException.ThrowIfNull(audio);
        if (capacity <= 0)
            throw new ArgumentOutOfRangeException(nameof(capacity));
        lock (_lock)
        {
            if (_finishing || _terminal)
                return false;

            int admitted = 0;
            foreach (float[] chunk in audio)
            {
                if (chunk.Length != 0)
                    admitted++;
            }
            if (_bootstrapAudio.Count + _pendingAudio.Count + admitted > capacity)
                return false;

            foreach (float[] chunk in audio)
            {
                if (chunk.Length != 0)
                    _bootstrapAudio.Enqueue(chunk);
            }

            return true;
        }
    }

    internal void OpenAudioAdmission()
    {
        lock (_lock)
        {
            if (!_finishing && !_terminal)
                _audioAdmissionOpen = true;
        }
    }

    internal void BeginTerminalDrain()
    {
        lock (_lock)
        {
            if (_terminal)
                return;

            // Closing admission, closing preview, and enabling the final drain are one session-local
            // transition. Because TryPublishPreview runs under this same lock, no UserSpeaking can
            // ever enqueue after BeginTerminalDrain() returns (strict EO-20).
            _finishing = true;
            _previewOpen = false;
            _audioAdmissionOpen = true;
        }
    }

    internal void BeginCancel()
    {
        CancellationTokenSource? ctsToCancel;
        lock (_lock)
        {
            _finishing = true;
            _previewOpen = false;
            _capturedAudio = null;
            _bootstrapAudio.Clear();
            _pendingAudio.Clear();
            ctsToCancel = ClaimStreamReadCancelLocked();
        }

        ExecuteStreamReadCancel(ctsToCancel);
    }

    internal bool TryBeginDirectFeed(out string sessionId)
    {
        sessionId = string.Empty;
        if (Interlocked.CompareExchange(ref _directFeedActive, 1, 0) != 0)
            return false;

        TaskCompletionSource? idleToComplete = null;
        lock (_lock)
        {
            if (_finishing ||
                _terminal ||
                _providerSessionId is null ||
                !_audioAdmissionOpen ||
                _bootstrapAudio.Count != 0 ||
                _pendingAudio.Count != 0 ||
                Volatile.Read(ref _drainActive) != 0)
            {
                Volatile.Write(ref _directFeedActive, 0);
                idleToComplete = TryTakeFeedIdleWaiterLockedIfQuiet();
            }
            else
            {
                sessionId = _providerSessionId;
                return true;
            }
        }

        idleToComplete?.TrySetResult();
        return false;
    }

    internal void CaptureForwardedAudio(ReadOnlySpan<float> audio)
    {
        lock (_lock)
            _capturedAudio?.Write(audio);
    }

    internal ReadOnlyMemory<float> TakeAudioSnapshot()
    {
        lock (_lock)
        {
            ReadOnlyMemory<float> samples = _capturedAudio?.WrittenMemory ?? default;
            _capturedAudio = null;
            return samples;
        }
    }

    internal void EndDirectFeed()
    {
        Volatile.Write(ref _directFeedActive, 0);
        Interlocked.MemoryBarrier();
        if (_hasFeedIdleWaiter != 0)
            NotifyFeedIdleIfQuiet();
    }

    internal bool TryBeginDrain(out string sessionId)
    {
        sessionId = string.Empty;
        if (Interlocked.CompareExchange(ref _drainActive, 1, 0) != 0)
            return false;

        TaskCompletionSource? idleToComplete = null;
        lock (_lock)
        {
            if (_terminal || _providerSessionId is null || !_audioAdmissionOpen || Volatile.Read(ref _directFeedActive) != 0)
            {
                Volatile.Write(ref _drainActive, 0);
                idleToComplete = TryTakeFeedIdleWaiterLockedIfQuiet();
            }
            else
            {
                sessionId = _providerSessionId;
                return true;
            }
        }

        idleToComplete?.TrySetResult();
        return false;
    }

    internal bool TryDequeue(out float[] audio)
    {
        lock (_lock)
        {
            if (_bootstrapAudio.Count > 0)
            {
                audio = _bootstrapAudio.Dequeue();
                return true;
            }
            if (_pendingAudio.Count > 0)
            {
                audio = _pendingAudio.Dequeue();
                return true;
            }
        }

        audio = [];
        return false;
    }

    internal void EndDrain()
    {
        Volatile.Write(ref _drainActive, 0);
        Interlocked.MemoryBarrier();
        if (_hasFeedIdleWaiter != 0)
            NotifyFeedIdleIfQuiet();
    }

    internal Task WaitForFeedIdleAsync(CancellationToken cancellationToken)
    {
        if (!IsFeedActive)
            return Task.CompletedTask;

        TaskCompletionSource? immediateComplete = null;
        Task waiterTask;
        lock (_lock)
        {
            if (!IsFeedActive)
                return Task.CompletedTask;

            _feedIdleWaiter ??= new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            _hasFeedIdleWaiter = 1;
            Interlocked.MemoryBarrier();
            if (!IsFeedActive)
            {
                immediateComplete = _feedIdleWaiter;
                _feedIdleWaiter = null;
                _hasFeedIdleWaiter = 0;
                waiterTask = Task.CompletedTask;
            }
            else
            {
                waiterTask = _feedIdleWaiter.Task;
            }
        }

        immediateComplete?.TrySetResult();
        return cancellationToken.CanBeCanceled && !waiterTask.IsCompleted ? waiterTask.WaitAsync(cancellationToken) : waiterTask;
    }

    internal void MarkTerminal()
    {
        CancellationTokenSource? ctsToCancel;
        CancellationTokenSource? ctsToDispose = null;
        lock (_lock)
        {
            _terminal = true;
            _capturedAudio = null;
            _finishing = true;
            _previewOpen = false;
            _bootstrapAudio.Clear();
            _pendingAudio.Clear();
            ctsToCancel = ClaimStreamReadCancelLocked();
            if (ctsToCancel is null)
                ctsToDispose = TryTakeStreamReadCtsForDisposalLocked();
        }

        if (ctsToCancel is not null)
            ExecuteStreamReadCancel(ctsToCancel);
        else
            ctsToDispose?.Dispose();
    }

    internal void ClearPendingAudio()
    {
        lock (_lock)
        {
            _bootstrapAudio.Clear();
            _pendingAudio.Clear();
        }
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
        try
        {
            ctsToCancel.Cancel();
        }
        catch (ObjectDisposedException)
        {
        }
        finally
        {
            lock (_lock)
            {
                _activeCancelCalls--;
                ctsToDispose = TryTakeStreamReadCtsForDisposalLocked();
            }
        }

        ctsToDispose?.Dispose();
    }

    private CancellationTokenSource? TryTakeStreamReadCtsForDisposalLocked()
    {
        if (_streamReadCts is null || !_terminal || _activeCancelCalls > 0 || (_streamReaderClaimed && !_streamReaderExited))
            return null;

        CancellationTokenSource cts = _streamReadCts;
        _streamReadCts = null;
        return cts;
    }

    private void NotifyFeedIdleIfQuiet()
    {
        TaskCompletionSource? toComplete;
        lock (_lock)
            toComplete = TryTakeFeedIdleWaiterLockedIfQuiet();

        toComplete?.TrySetResult();
    }

    private TaskCompletionSource? TryTakeFeedIdleWaiterLockedIfQuiet()
    {
        if (IsFeedActive || _feedIdleWaiter is null)
            return null;

        TaskCompletionSource waiter = _feedIdleWaiter;
        _feedIdleWaiter = null;
        _hasFeedIdleWaiter = 0;
        return waiter;
    }

    private void TryPublishPreviewLocked(in RecognitionTranscriptSnapshot raw, IRecognitionPreviewSink? previewSink)
    {
        if (!_previewOpen || _finishing || _terminal || previewSink is null)
            return;

        string text = AsrTextNormalizer.Sanitize(raw.Text);
        if (string.IsNullOrEmpty(text))
            return;

        if (!previewSink.AllowsPublish(TurnId))
            return;

        string? committed = raw.CommittedText is null ? null : AsrTextNormalizer.Sanitize(raw.CommittedText);
        string? uncommitted = raw.UncommittedText is null ? null : AsrTextNormalizer.Sanitize(raw.UncommittedText);
        string language = raw.Language ?? string.Empty;
        var key = new PublishedPreviewKey(text, committed, uncommitted, language);
        if (_lastPublishedPreview == key)
            return;

        _lastPublishedPreview = key;
        // Strict EO-20: enqueue onto OrderedPublicationBoundary (Level 5 leaf lock, non-blocking,
        // zero user callbacks) while holding Session._lock (Level 4b) so BeginTerminalDrain()
        // strictly precedes UserSpoke even when a custom provider ignores stream join.
        previewSink.Publish(new UserSpeakingEventArgs
        {
            Text = text,
            CommittedText = committed,
            UncommittedText = uncommitted,
            Language = language,
        });
    }

    private static CancellationTokenSource CreateLinkedStreamCts(CancellationToken runToken, CancellationToken prepareToken)
    {
        if (runToken.CanBeCanceled && prepareToken.CanBeCanceled)
        {
            return runToken == prepareToken
                ? CancellationTokenSource.CreateLinkedTokenSource(runToken)
                : CancellationTokenSource.CreateLinkedTokenSource(runToken, prepareToken);
        }

        if (runToken.CanBeCanceled)
            return CancellationTokenSource.CreateLinkedTokenSource(runToken);
        if (prepareToken.CanBeCanceled)
            return CancellationTokenSource.CreateLinkedTokenSource(prepareToken);

        return new CancellationTokenSource();
    }

    private readonly record struct PublishedPreviewKey(string Text, string? CommittedText, string? UncommittedText, string Language);
}
