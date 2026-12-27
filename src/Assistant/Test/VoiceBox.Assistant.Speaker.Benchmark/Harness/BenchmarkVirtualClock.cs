using System.Diagnostics;

namespace VoiceBox.Assistant.Speaker.Benchmark.Harness;

internal sealed class BenchmarkVirtualClock : TimeProvider
{
    private const long FixedOriginTimestampTicks = 1_000_000_000L;
    private static readonly DateTimeOffset FixedOriginUtc = new(2026, 1, 1, 0, 0, 0, TimeSpan.Zero);

    private readonly object _timerSync = new();
    private readonly HashSet<BenchmarkVirtualTimer> _timers = [];
    private long _timestamp;
    private DateTimeOffset _utcNow;

    public BenchmarkVirtualClock()
    {
        Reset();
    }

    public override long TimestampFrequency => Stopwatch.Frequency;

    public override long GetTimestamp() => Volatile.Read(ref _timestamp);

    public override DateTimeOffset GetUtcNow() => _utcNow;

    public override ITimer CreateTimer(TimerCallback callback, object? state, TimeSpan dueTime, TimeSpan period)
    {
        ArgumentNullException.ThrowIfNull(callback);
        var timer = new BenchmarkVirtualTimer(this, callback, state);
        if (!timer.Change(dueTime, period))
            throw new ObjectDisposedException(nameof(BenchmarkVirtualTimer));
        return timer;
    }

    public void Reset()
    {
        lock (_timerSync)
            _timers.Clear();
        Volatile.Write(ref _timestamp, FixedOriginTimestampTicks);
        _utcNow = FixedOriginUtc;
    }

    public void AdvanceSamples(int samples, int sampleRate)
    {
        if (samples < 0)
            throw new ArgumentOutOfRangeException(nameof(samples));
        if (sampleRate <= 0)
            throw new ArgumentOutOfRangeException(nameof(sampleRate));

        long ticks = checked((long)Math.Round(samples * TimestampFrequency / (double)sampleRate, MidpointRounding.AwayFromZero));
        Interlocked.Add(ref _timestamp, ticks);
        _utcNow = _utcNow.AddSeconds(samples / (double)sampleRate);
        FireDueTimers();
    }

    public void Advance(TimeSpan delta)
    {
        if (delta < TimeSpan.Zero)
            throw new ArgumentOutOfRangeException(nameof(delta));
        long ticks = checked((long)Math.Round(delta.TotalSeconds * TimestampFrequency, MidpointRounding.AwayFromZero));
        Interlocked.Add(ref _timestamp, ticks);
        _utcNow = _utcNow.Add(delta);
        FireDueTimers();
    }

    private bool ChangeTimer(BenchmarkVirtualTimer timer, TimeSpan dueTime, TimeSpan period)
    {
        long dueTicks = ToTimestampTicks(dueTime, nameof(dueTime));
        long periodTicks = period == TimeSpan.Zero ? long.MaxValue : ToTimestampTicks(period, nameof(period));
        lock (_timerSync)
        {
            if (timer.Disposed)
                return false;

            timer.DueTimestamp = dueTicks == long.MaxValue ? long.MaxValue : SaturatingAdd(_timestamp, dueTicks);
            timer.PeriodTicks = periodTicks;
            _timers.Add(timer);
            return true;
        }
    }

    private void DisposeTimer(BenchmarkVirtualTimer timer)
    {
        lock (_timerSync)
        {
            timer.Disposed = true;
            _timers.Remove(timer);
        }
    }

    private void FireDueTimers()
    {
        List<BenchmarkVirtualTimer>? due = null;
        lock (_timerSync)
        {
            long now = _timestamp;
            foreach (BenchmarkVirtualTimer timer in _timers.ToArray())
            {
                if (timer.Disposed || timer.DueTimestamp > now)
                    continue;

                due ??= [];
                due.Add(timer);
                if (timer.PeriodTicks == long.MaxValue)
                {
                    timer.DueTimestamp = long.MaxValue;
                    _timers.Remove(timer);
                }
                else
                {
                    timer.DueTimestamp = SaturatingAdd(now, timer.PeriodTicks);
                }
            }
        }

        if (due is null)
            return;
        foreach (BenchmarkVirtualTimer timer in due)
            timer.Invoke();
    }

    private long ToTimestampTicks(TimeSpan value, string parameterName)
    {
        if (value == Timeout.InfiniteTimeSpan)
            return long.MaxValue;
        if (value < TimeSpan.Zero)
            throw new ArgumentOutOfRangeException(parameterName);

        double ticks = Math.Ceiling(value.TotalSeconds * TimestampFrequency);
        return ticks >= long.MaxValue ? long.MaxValue : (long)ticks;
    }

    private static long SaturatingAdd(long left, long right) => right >= long.MaxValue - left ? long.MaxValue : left + right;

    private sealed class BenchmarkVirtualTimer : ITimer
    {
        private readonly BenchmarkVirtualClock _owner;
        private readonly TimerCallback _callback;
        private readonly object? _state;

        public BenchmarkVirtualTimer(BenchmarkVirtualClock owner, TimerCallback callback, object? state)
        {
            _owner = owner;
            _callback = callback;
            _state = state;
        }

        public long DueTimestamp { get; set; } = long.MaxValue;
        public long PeriodTicks { get; set; } = long.MaxValue;
        public bool Disposed { get; set; }

        public bool Change(TimeSpan dueTime, TimeSpan period) => _owner.ChangeTimer(this, dueTime, period);

        public void Dispose() => _owner.DisposeTimer(this);

        public ValueTask DisposeAsync()
        {
            Dispose();
            return ValueTask.CompletedTask;
        }

        public void Invoke()
        {
            lock (_owner._timerSync)
            {
                if (Disposed)
                    return;
            }
            _callback(_state);
        }
    }
}
