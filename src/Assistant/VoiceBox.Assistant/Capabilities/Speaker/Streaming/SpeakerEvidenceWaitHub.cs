namespace VoiceBox.Assistant.Capabilities.Speaker.Streaming;

/// <summary>
/// 流式声纹证据变更信号与目标样本水位等待器汇集器（锁序 L2：<c>_signalLock</c>）。
/// 配合调用方在 <c>_stateLock</c>(L1) 内原子调用 <see cref="RegisterAudioWaiterUnderStateLock"/>，
/// 确保注册与推进之间零丢失唤醒，且全部 <see cref="TaskCompletionSource.TrySetResult"/> 均在锁外触发。
/// </summary>
internal sealed class SpeakerEvidenceWaitHub
{
    private readonly Lock _signalLock = new();
    private readonly List<AudioTargetWaiter> _audioWaiters = [];
    private TaskCompletionSource _evidenceSignal = CreateSignal();

    public Task EvidenceChanged
    {
        get { lock (_signalLock) return _evidenceSignal.Task; }
    }

    public Task RegisterAudioWaiterUnderStateLock(long streamEpoch, long targetEndSample, out AudioTargetWaiter waiter)
    {
        lock (_signalLock)
        {
            var tcs = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            waiter = new AudioTargetWaiter(streamEpoch, targetEndSample, tcs);
            _audioWaiters.Add(waiter);
            return tcs.Task;
        }
    }

    public void AttachCancellation(AudioTargetWaiter waiter, Task waiterTask, CancellationToken cancellationToken)
    {
        if (!cancellationToken.CanBeCanceled)
            return;

        CancellationTokenRegistration reg = cancellationToken.Register(
            static state =>
            {
                var (hub, target, ct) = ((SpeakerEvidenceWaitHub, AudioTargetWaiter, CancellationToken))state!;
                lock (hub._signalLock)
                    hub._audioWaiters.Remove(target);
                target.Tcs.TrySetCanceled(ct);
            },
            (this, waiter, cancellationToken));
        _ = waiterTask.ContinueWith(static (_, s) => ((CancellationTokenRegistration)s!).Dispose(), reg, TaskContinuationOptions.ExecuteSynchronously);
    }

    public void PulseEvidenceChanged()
    {
        TaskCompletionSource prev;
        lock (_signalLock)
        {
            prev = _evidenceSignal;
            _evidenceSignal = CreateSignal();
        }

        prev.TrySetResult();
    }

    public void NotifyAudioProgress(long streamEpoch, long rawEnd)
    {
        List<TaskCompletionSource>? ready = null;
        TaskCompletionSource? single = null;
        lock (_signalLock)
        {
            for (int i = _audioWaiters.Count - 1; i >= 0; i--)
            {
                AudioTargetWaiter w = _audioWaiters[i];
                if (w.StreamEpoch != streamEpoch || rawEnd >= w.TargetEndSample)
                {
                    _audioWaiters.RemoveAt(i);
                    if (single is null && ready is null)
                    {
                        single = w.Tcs;
                    }
                    else
                    {
                        ready ??= [single!];
                        single = null;
                        ready.Add(w.Tcs);
                    }
                }
            }
        }

        single?.TrySetResult();
        if (ready is not null)
        {
            for (int i = 0; i < ready.Count; i++)
                ready[i].TrySetResult();
        }
    }

    public void CancelAllWaiters()
    {
        TaskCompletionSource prevSignal;
        AudioTargetWaiter[] waiters;
        lock (_signalLock)
        {
            prevSignal = _evidenceSignal;
            _evidenceSignal = CreateSignal();
            waiters = _audioWaiters.ToArray();
            _audioWaiters.Clear();
        }

        prevSignal.TrySetResult();
        for (int i = 0; i < waiters.Length; i++)
            waiters[i].Tcs.TrySetResult();
    }

    private static TaskCompletionSource CreateSignal() => new(TaskCreationOptions.RunContinuationsAsynchronously);

    internal readonly record struct AudioTargetWaiter(long StreamEpoch, long TargetEndSample, TaskCompletionSource Tcs);
}
