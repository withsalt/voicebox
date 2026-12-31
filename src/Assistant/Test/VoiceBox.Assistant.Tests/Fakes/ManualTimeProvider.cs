namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class ManualTimeProvider : TimeProvider
{
    private readonly Lock _sync = new();
    private DateTimeOffset _utcNow = new(2026, 1, 1, 0, 0, 0, TimeSpan.Zero);
    private long _timestamp;

    public override long TimestampFrequency => TimeSpan.TicksPerSecond;

    public override DateTimeOffset GetUtcNow()
    {
        lock (_sync)
            return _utcNow;
    }

    public override long GetTimestamp() => Volatile.Read(ref _timestamp);

    public void Advance(TimeSpan delta)
    {
        lock (_sync)
        {
            _utcNow += delta;
            Volatile.Write(ref _timestamp, _timestamp + delta.Ticks);
        }
    }
}
