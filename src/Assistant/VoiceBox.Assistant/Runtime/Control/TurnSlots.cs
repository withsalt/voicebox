using VoiceBox.Assistant.Runtime.Control.Contracts;

namespace VoiceBox.Assistant.Runtime.Control;

/// <summary>
/// Dual-slot turn resource owner (Active + Retiring) covering active user turns, background
/// response turns, and retiring responses whose CTS cleanup outlives barge-in. Replaces
/// TurnContextStore, TurnResources, TurnObservationRelease, TurnCompletionCoordinator, and
/// ResponseTurnResources.
/// </summary>
internal sealed class TurnSlots : IDisposable
{
    private readonly object _lock = new();
    private readonly List<Slot> _retiring = new(2);
    private Slot? _active;
    private int _disposed;

    public void BeginTurn(long turnId, bool isPlaybackBargeIn = false, IReadOnlyList<float[]>? initialPreRoll = null)
    {
        if (turnId <= 0)
            throw new ArgumentOutOfRangeException(nameof(turnId));

        CancellationTokenSource? retiredCts;
        lock (_lock)
        {
            ThrowIfDisposed();
            retiredCts = RetireActiveLocked();
            _active = new Slot(turnId, isPlaybackBargeIn, initialPreRoll);
        }

        if (retiredCts is not null)
        {
            try { retiredCts.Cancel(); }
            catch (ObjectDisposedException) { }
        }
    }

    public bool TryTakeInitialPreRoll(long turnId, out List<float[]> preRoll)
    {
        lock (_lock)
        {
            if (_active is { } active && active.TurnId == turnId && active.InitialPreRoll is { Count: > 0 } audio)
            {
                preRoll = audio;
                active.InitialPreRoll = null;
                return true;
            }
        }

        preRoll = [];
        return false;
    }

    public void SetSpeechDuration(long turnId, TimeSpan duration)
    {
        lock (_lock)
        {
            Slot? slot = FindLocked(turnId);
            if (slot is not null)
                slot.SpeechDuration = duration;
        }
    }

    public TimeSpan GetSpeechDuration(long turnId)
    {
        lock (_lock)
            return FindLocked(turnId)?.SpeechDuration ?? TimeSpan.Zero;
    }

    public void Store(long turnId, ReadOnlyMemory<float> audio)
    {
        if (turnId <= 0)
            return;

        lock (_lock)
        {
            if (Volatile.Read(ref _disposed) != 0)
                return;
            Slot? slot = FindLocked(turnId);
            if (slot is not null)
                slot.RecognitionAudio = audio;
        }
    }

    public ReadOnlyMemory<float> TakeRecognitionAudio(long turnId)
    {
        lock (_lock)
        {
            Slot? slot = FindLocked(turnId);
            if (slot is null)
                return default;

            ReadOnlyMemory<float> audio = slot.RecognitionAudio;
            slot.RecognitionAudio = default;
            return audio;
        }
    }

    public bool TryAttachResponseCts(long turnId, CancellationTokenSource responseCts, ITurnStateView turnState)
    {
        ArgumentNullException.ThrowIfNull(responseCts);
        ArgumentNullException.ThrowIfNull(turnState);

        lock (_lock)
        {
            if (Volatile.Read(ref _disposed) != 0 || !turnState.IsCurrentTurn(turnId))
                return false;

            // Never overwrite a newer turn's active slot (preserves barge-in pre-roll across BeginTurn/CommitState window).
            if (_active is null || _active.TurnId != turnId || _active.ResponseCts is not null)
                return false;

            _active.ResponseCts = responseCts;
            if (!turnState.IsCurrentTurn(turnId))
            {
                _active.ResponseCts = null;
                return false;
            }

            return true;
        }
    }

    public void ReleaseResponseCts(long turnId, CancellationTokenSource responseCts)
    {
        ArgumentNullException.ThrowIfNull(responseCts);
        try
        {
            lock (_lock)
            {
                if (_active is { } active && active.TurnId == turnId && ReferenceEquals(active.ResponseCts, responseCts))
                {
                    active.ResponseCts = null;
                    return;
                }

                for (int i = 0; i < _retiring.Count; i++)
                {
                    if (_retiring[i].TurnId == turnId && ReferenceEquals(_retiring[i].ResponseCts, responseCts))
                    {
                        _retiring[i].ResponseCts = null;
                        _retiring.RemoveAt(i);
                        return;
                    }
                }
            }
        }
        finally
        {
            try { responseCts.Dispose(); }
            catch (ObjectDisposedException) { }
        }
    }

    public bool HasActiveResponseCts(long turnId)
    {
        lock (_lock)
            return FindLocked(turnId)?.ResponseCts is not null;
    }

    public bool IsResponseCancelled(long turnId)
    {
        lock (_lock)
            return FindLocked(turnId)?.ResponseCts?.IsCancellationRequested == true;
    }

    public void RetireTurn(long turnId)
    {
        lock (_lock)
        {
            if (_active is { } active && active.TurnId == turnId)
                RetireActiveLocked();
        }
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;

        List<CancellationTokenSource> toDispose = [];
        lock (_lock)
        {
            if (_active?.ResponseCts is { } activeCts)
                toDispose.Add(activeCts);
            _active = null;

            for (int i = 0; i < _retiring.Count; i++)
            {
                if (_retiring[i].ResponseCts is { } retiringCts)
                    toDispose.Add(retiringCts);
            }
            _retiring.Clear();
        }

        for (int i = 0; i < toDispose.Count; i++)
        {
            try { toDispose[i].Cancel(); } catch { }
            try { toDispose[i].Dispose(); } catch { }
        }
    }

    private CancellationTokenSource? RetireActiveLocked()
    {
        if (_active is null)
            return null;

        CancellationTokenSource? cts = _active.ResponseCts;
        if (cts is not null)
            _retiring.Add(_active);
        _active = null;
        return cts;
    }

    private Slot? FindLocked(long turnId)
    {
        if (_active is { } active && active.TurnId == turnId)
            return active;

        for (int i = 0; i < _retiring.Count; i++)
        {
            if (_retiring[i].TurnId == turnId)
                return _retiring[i];
        }

        return null;
    }

    private void ThrowIfDisposed() => ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);

    private sealed class Slot(long turnId, bool isPlaybackBargeIn, IReadOnlyList<float[]>? initialPreRoll)
    {
        public long TurnId { get; } = turnId;
        public bool IsPlaybackBargeIn { get; } = isPlaybackBargeIn;
        public List<float[]>? InitialPreRoll { get; set; } = initialPreRoll is { Count: > 0 } ? [.. initialPreRoll] : null;
        public TimeSpan SpeechDuration { get; set; }
        public ReadOnlyMemory<float> RecognitionAudio { get; set; }
        public CancellationTokenSource? ResponseCts { get; set; }
    }
}
