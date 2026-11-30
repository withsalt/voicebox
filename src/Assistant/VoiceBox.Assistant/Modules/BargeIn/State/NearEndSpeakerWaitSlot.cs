namespace VoiceBox.Assistant.Modules.BargeIn.State;

/// <summary>
/// Tracks the single supervised background speaker-wait cancellation handle for the active speaker
/// candidate. Under the near-end state lock this slot only swaps or clears the reference; callers
/// always invoke <see cref="CancellationTokenSource.Cancel()"/> strictly after releasing the lock.
/// </summary>
internal sealed class NearEndSpeakerWaitSlot
{
    private CancellationTokenSource? _cancellation;
    private long _generation;

    public bool TryArm(long generation, out CancellationTokenSource created, out CancellationTokenSource? staleToCancel)
    {
        if (_cancellation is not null && _generation == generation)
        {
            created = null!;
            staleToCancel = null;
            return false;
        }

        staleToCancel = TakeForCancel();
        created = new CancellationTokenSource();
        _cancellation = created;
        _generation = generation;
        return true;
    }

    public CancellationTokenSource? TakeForCancel()
    {
        CancellationTokenSource? cancellation = _cancellation;
        _cancellation = null;
        _generation = 0;
        return cancellation;
    }

    public void Release(CancellationTokenSource cancellation)
    {
        if (ReferenceEquals(_cancellation, cancellation))
        {
            _cancellation = null;
            _generation = 0;
        }
    }
}
