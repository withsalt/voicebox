namespace VoiceBox.Assistant.CoreDomain.Context;

/// <summary>
/// 实例级停机信号源（仅由生命周期单写驱动）。
/// 构造期缓存底层令牌实现零锁读取；取消与释放串行且受异常保护，杜绝资源泄露与并发双释放可见性竞态。
/// </summary>
internal sealed class AssistantStopSignal : IDisposable
{
    private readonly Lock _sync = new();
    private readonly CancellationToken _cachedToken;
    private CancellationTokenSource? _cts;
    private int _stopping;
    private bool _disposed;

    public AssistantStopSignal()
    {
        _cts = new CancellationTokenSource();
        _cachedToken = _cts.Token;
    }

    public bool IsStopping => Volatile.Read(ref _stopping) != 0;

    /// <summary>
    /// 未停机时返回构造期缓存的共享令牌（无锁）；进入停机或释放后返回独立的已取消值令牌，永不抛出 <see cref="ObjectDisposedException"/>。
    /// </summary>
    public CancellationToken Token => IsStopping ? new CancellationToken(canceled: true) : _cachedToken;

    public void SignalStop()
    {
        Volatile.Write(ref _stopping, 1);
        lock (_sync)
        {
            if (_disposed || _cts is null || _cts.IsCancellationRequested)
                return;

            CancelSafely(_cts);
        }
    }

    public void Dispose()
    {
        Volatile.Write(ref _stopping, 1);
        lock (_sync)
        {
            if (_disposed)
                return;

            _disposed = true;
            CancellationTokenSource? toDispose = _cts;
            _cts = null;
            if (toDispose is null)
                return;

            try
            {
                if (!toDispose.IsCancellationRequested)
                    CancelSafely(toDispose);
            }
            finally
            {
                toDispose.Dispose();
            }
        }
    }

    private static void CancelSafely(CancellationTokenSource cts)
    {
        try
        {
            cts.Cancel(throwOnFirstException: false);
        }
        catch (ObjectDisposedException)
        {
        }
        catch (AggregateException)
        {
        }
    }
}
