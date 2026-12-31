namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class SteppingManualTimer(SteppingTimeProvider owner, TimerCallback callback, object? state) : ITimer
{
    private TimeSpan _period = Timeout.InfiniteTimeSpan;
    private int _disposed;

    public long DueTicks { get; set; }

    public bool Change(TimeSpan dueTime, TimeSpan period)
    {
        if (Volatile.Read(ref _disposed) != 0)
            return false;
        _period = period;
        owner.Schedule(this, dueTime);
        return true;
    }

    public void Fire()
    {
        if (Volatile.Read(ref _disposed) != 0)
            return;

        callback(state);
        TimeSpan period = _period;
        if (Volatile.Read(ref _disposed) == 0 && period != Timeout.InfiniteTimeSpan && period > TimeSpan.Zero)
            owner.Schedule(this, period);
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 0)
            owner.Remove(this);
    }

    public ValueTask DisposeAsync()
    {
        Dispose();
        return ValueTask.CompletedTask;
    }
}
