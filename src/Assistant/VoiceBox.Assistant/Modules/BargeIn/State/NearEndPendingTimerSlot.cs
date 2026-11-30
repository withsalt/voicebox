namespace VoiceBox.Assistant.Modules.BargeIn.State;

/// <summary>
/// Tracks the single pending-capture expiry timer handle under the near-end state lock. The slot
/// only swaps or clears the reference; callers dispose returned timers strictly outside the lock.
/// </summary>
internal sealed class NearEndPendingTimerSlot
{
    private ITimer? _timer;

    public ITimer? Replace(ITimer timer)
    {
        ArgumentNullException.ThrowIfNull(timer);
        ITimer? previous = _timer;
        _timer = timer;
        return previous;
    }

    public ITimer? TakeForDispose()
    {
        ITimer? timer = _timer;
        _timer = null;
        return timer;
    }
}
