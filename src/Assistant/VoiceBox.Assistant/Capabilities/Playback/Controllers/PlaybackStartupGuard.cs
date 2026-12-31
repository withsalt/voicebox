namespace VoiceBox.Assistant.Capabilities.Playback.Controllers;

/// <summary>
/// 播放启动瞬间（AEC 尚未收敛于新参考信号前）的短暂防误打断保护窗。
/// </summary>
internal sealed class PlaybackStartupGuard
{
    private readonly TimeProvider _timeProvider;
    private long _suppressionUntilTicks;

    public PlaybackStartupGuard(TimeProvider timeProvider) => _timeProvider = timeProvider ?? throw new ArgumentNullException(nameof(timeProvider));

    public bool IsActive => Volatile.Read(ref _suppressionUntilTicks) > _timeProvider.GetTimestamp();

    public int RemainingMilliseconds => GetRemainingMilliseconds();

    public void Start(int durationMs)
    {
        if (durationMs <= 0)
            return;

        long durationTicks = checked((long)Math.Ceiling(durationMs * _timeProvider.TimestampFrequency / 1000.0));
        long now = _timeProvider.GetTimestamp();
        long until = now > long.MaxValue - durationTicks ? long.MaxValue : now + durationTicks;
        Interlocked.Exchange(ref _suppressionUntilTicks, until);
    }

    public int GetRemainingMilliseconds() => GetRemainingMillisecondsAt(_timeProvider.GetTimestamp());

    public void Clear() => Interlocked.Exchange(ref _suppressionUntilTicks, 0);

    private int GetRemainingMillisecondsAt(long timestampTicks)
    {
        long until = Volatile.Read(ref _suppressionUntilTicks);
        if (until <= timestampTicks)
            return 0;

        double remainingMs = (until - timestampTicks) * 1000.0 / _timeProvider.TimestampFrequency;
        return remainingMs >= int.MaxValue ? int.MaxValue : Math.Max(1, (int)Math.Ceiling(remainingMs));
    }
}
