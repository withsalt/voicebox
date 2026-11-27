namespace VoiceBox.Assistant.Runtime.Control.State;

/// <summary>
/// Control-plane ledger tracking turns whose recognition readiness was deferred because an
/// accepted playback interruption already opened the listening turn. Shared by
/// <c>BargeInHandler</c> and <c>RecognitionHandler</c> to break their construction cycle.
/// </summary>
internal sealed class DeferredRecognitionLedger
{
    private readonly object _lock = new();
    private readonly HashSet<long> _turns = [];

    public int Count
    {
        get
        {
            lock (_lock)
                return _turns.Count;
        }
    }

    public void MarkDeferred(long turnId)
    {
        lock (_lock)
            _turns.Add(turnId);
    }

    public bool TakeDeferred(long turnId)
    {
        lock (_lock)
            return _turns.Remove(turnId);
    }

    public bool IsDeferred(long turnId)
    {
        lock (_lock)
            return _turns.Contains(turnId);
    }

    public void Clear()
    {
        lock (_lock)
            _turns.Clear();
    }
}
