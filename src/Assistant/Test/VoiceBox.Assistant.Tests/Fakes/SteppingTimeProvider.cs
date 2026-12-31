namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class SteppingTimeProvider : TimeProvider
{
    private readonly Lock _sync = new();
    private readonly List<SteppingManualTimer> _timers = [];
    private TaskCompletionSource? _timerScheduled;
    private long _elapsedTicks;

    public override long TimestampFrequency => TimeSpan.TicksPerSecond;

    public override long GetTimestamp() => Volatile.Read(ref _elapsedTicks);

    public override ITimer CreateTimer(TimerCallback callback, object? state, TimeSpan dueTime, TimeSpan period)
    {
        var timer = new SteppingManualTimer(this, callback, state);
        timer.Change(dueTime, period);
        return timer;
    }

    public Task WaitForPendingTimerAsync(TimeSpan? timeout = null)
    {
        Task waiter;
        lock (_sync)
        {
            if (_timers.Count > 0)
                return Task.CompletedTask;
            _timerScheduled ??= new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            waiter = _timerScheduled.Task;
        }

        return waiter.WaitAsync(timeout ?? TimeSpan.FromSeconds(5));
    }

    public async Task AdvanceStepAsync(TimeSpan step)
    {
        List<SteppingManualTimer>? ready = null;
        lock (_sync)
        {
            long next = _elapsedTicks + step.Ticks;
            Volatile.Write(ref _elapsedTicks, next);
            for (int i = _timers.Count - 1; i >= 0; i--)
            {
                SteppingManualTimer timer = _timers[i];
                if (timer.DueTicks <= next)
                {
                    _timers.RemoveAt(i);
                    (ready ??= []).Add(timer);
                }
            }
        }

        if (ready is not null)
        {
            for (int i = 0; i < ready.Count; i++)
                ThreadPool.UnsafeQueueUserWorkItem(static timer => timer.Fire(), ready[i], preferLocal: false);
        }

        await Task.Yield();
    }

    public async Task AdvanceUntilCompletedAsync(Task target, TimeSpan step, int maxSteps)
    {
        for (int i = 0; i < maxSteps && !target.IsCompleted; i++)
        {
            Task scheduled = GetOrCreatePendingTimerTask();
            if (!scheduled.IsCompleted && !target.IsCompleted)
                await Task.WhenAny(target, scheduled).WaitAsync(TimeSpan.FromSeconds(5)).ConfigureAwait(false);
            if (target.IsCompleted)
                break;

            await AdvanceStepAsync(step).ConfigureAwait(false);
        }
    }

    internal void Schedule(SteppingManualTimer timer, TimeSpan dueTime)
    {
        TaskCompletionSource? waiter = null;
        lock (_sync)
        {
            _timers.Remove(timer);
            if (dueTime == Timeout.InfiniteTimeSpan)
                return;

            timer.DueTicks = _elapsedTicks + Math.Max(0, dueTime.Ticks);
            _timers.Add(timer);
            waiter = _timerScheduled;
            _timerScheduled = null;
        }

        waiter?.TrySetResult();
    }

    internal void Remove(SteppingManualTimer timer)
    {
        lock (_sync)
            _timers.Remove(timer);
    }

    private Task GetOrCreatePendingTimerTask()
    {
        lock (_sync)
        {
            if (_timers.Count > 0)
                return Task.CompletedTask;
            _timerScheduled ??= new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            return _timerScheduled.Task;
        }
    }
}
