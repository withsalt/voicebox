using VoiceBox.Assistant.Api.Playback;
using VoiceBox.Assistant.Capabilities.Playback.Models;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Core.Services.TtsService.Models;

namespace VoiceBox.Assistant.Capabilities.Playback.Buffering;

/// <summary>
/// 有界逻辑播报请求队列，支持队首/队尾插入、单回合唯一准入保护与停机清理。
/// </summary>
internal sealed class BoundedPlaybackQueue : IDisposable
{
    private readonly Lock _lock = new();
    private readonly LinkedList<SpeechPlaybackRequest> _requests = [];
    private readonly HashSet<long> _admittedTurnIds = [];
    private readonly SemaphoreSlim _availableItems = new(0);
    private readonly SemaphoreSlim _availableSlots;
    private long _nextRequestId;
    private bool _open;
    private bool _disposed;

    public BoundedPlaybackQueue(int capacity)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(capacity);
        _availableSlots = new SemaphoreSlim(capacity, capacity);
    }

    public void Open()
    {
        lock (_lock)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            _open = true;
        }
    }

    public void Close()
    {
        lock (_lock)
            _open = false;
    }

    public async ValueTask<SpeechPlaybackRequest> EnqueueAsync(
        long? ownerTurnId,
        IAsyncEnumerable<SpeakableTextDelta> text,
        CancellationToken callerCancellation,
        CancellationToken runCancellation,
        SpeechQueuePosition queuePosition,
        TtsSynthesisOptions? ttsOptions = null)
    {
        SpeechPlaybackRequest request;
        lock (_lock)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (!_open)
                throw new InvalidOperationException("Speech playback coordinator is not running.");
            if (ownerTurnId is > 0 && !_admittedTurnIds.Add(ownerTurnId.Value))
                throw new InvalidOperationException($"Playback operation for turn '{ownerTurnId.Value}' is already queued or active.");

            request = new SpeechPlaybackRequest(Interlocked.Increment(ref _nextRequestId), ownerTurnId, text, callerCancellation, runCancellation, ttsOptions);
        }

        bool slotReserved = false;
        try
        {
            await _availableSlots.WaitAsync(request.Cancellation.Token).ConfigureAwait(false);
            slotReserved = true;

            lock (_lock)
            {
                if (_disposed || !_open)
                    throw new InvalidOperationException("Speech playback coordinator is not running.");

                if (queuePosition == SpeechQueuePosition.Head)
                    _requests.AddFirst(request);
                else
                    _requests.AddLast(request);

                _availableItems.Release();
                slotReserved = false;
            }

            return request;
        }
        catch
        {
            if (slotReserved)
            {
                try { _availableSlots.Release(); }
                catch (ObjectDisposedException) { }
            }

            ReleaseTurn(ownerTurnId);
            request.TrySetCanceled();
            request.Dispose();
            throw;
        }
    }

    public async ValueTask<SpeechPlaybackRequest?> DequeueAsync(CancellationToken cancellationToken)
    {
        await _availableItems.WaitAsync(cancellationToken).ConfigureAwait(false);

        SpeechPlaybackRequest? request;
        lock (_lock)
        {
            LinkedListNode<SpeechPlaybackRequest>? first = _requests.First;
            if (first is null)
                return null;

            request = first.Value;
            _requests.RemoveFirst();
        }

        try { _availableSlots.Release(); }
        catch (ObjectDisposedException) { }
        return request;
    }

    public void ReleaseTurn(long? ownerTurnId)
    {
        if (ownerTurnId is not > 0)
            return;

        lock (_lock)
            _admittedTurnIds.Remove(ownerTurnId.Value);
    }

    public void CancelPendingRequests()
    {
        SpeechPlaybackRequest[] pending;
        lock (_lock)
        {
            if (_disposed)
                return;
            pending = [.. _requests];
            _requests.Clear();
            while (_availableItems.Wait(0))
            {
            }
        }

        foreach (SpeechPlaybackRequest request in pending)
        {
            try { _availableSlots.Release(); }
            catch (ObjectDisposedException) { }

            ReleaseTurn(request.OwnerTurnId);
            request.TrySetCanceled();
            request.Dispose();
        }
    }

    public void Dispose()
    {
        SpeechPlaybackRequest[] remaining;
        lock (_lock)
        {
            if (_disposed)
                return;
            _disposed = true;
            _open = false;
            remaining = [.. _requests];
            _requests.Clear();
            _admittedTurnIds.Clear();
        }

        foreach (SpeechPlaybackRequest request in remaining)
        {
            request.TrySetCanceled();
            request.Dispose();
        }

        _availableItems.Dispose();
        _availableSlots.Dispose();
    }
}
