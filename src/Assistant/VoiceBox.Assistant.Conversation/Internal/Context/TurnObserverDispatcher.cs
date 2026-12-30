using System.Threading.Channels;
using Microsoft.Extensions.Logging;

namespace VoiceBox.Assistant.Conversation.Internal.Context;

/// <summary>
/// 将已提交与已淘汰轮次按顺序异步派发给所有注册的 <see cref="IConversationTurnObserver"/>。
/// 未注册任何观察者时零分配、不启动后台任务；单个观察者抛出的异常会被记录并隔离，不影响主会话或其他观察者。
/// </summary>
internal sealed class TurnObserverDispatcher : IAsyncDisposable
{
    private const int QueueCapacity = 256;
    private static readonly TimeSpan DefaultDrainTimeout = TimeSpan.FromSeconds(5);
    private static readonly TimeSpan DefaultCancelGracePeriod = TimeSpan.FromSeconds(2);

    private readonly IConversationTurnObserver[] _observers;
    private readonly ILogger _logger;
    private readonly TimeSpan _drainTimeout;
    private readonly TimeSpan _cancelGracePeriod;
    private readonly object _stateLock = new();
    private readonly Channel<ObserverWorkItem>? _channel;
    private readonly CancellationTokenSource? _drainCts;
    private Task? _consumerTask;
    private bool _disposed;

    public TurnObserverDispatcher(
        IReadOnlyList<IConversationTurnObserver> observers,
        ILogger logger,
        TimeSpan? drainTimeout = null,
        TimeSpan? cancelGracePeriod = null)
    {
        ArgumentNullException.ThrowIfNull(observers);
        _observers = observers.ToArray();
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
        _drainTimeout = drainTimeout ?? DefaultDrainTimeout;
        _cancelGracePeriod = cancelGracePeriod ?? DefaultCancelGracePeriod;

        if (_observers.Length > 0)
        {
            _channel = Channel.CreateBounded<ObserverWorkItem>(new BoundedChannelOptions(QueueCapacity)
            {
                SingleReader = true,
                SingleWriter = false,
                FullMode = BoundedChannelFullMode.Wait,
                AllowSynchronousContinuations = false,
            });
            _drainCts = new CancellationTokenSource();
        }
    }

    /// <summary>
    /// 非阻塞入队已提交轮次通知。返回 false 表示队列已满导致丢弃（调用方应在释放外层锁后调用 <see cref="LogDropped"/>）。
    /// </summary>
    public bool TryEnqueueCommitted(CommittedTurnSnapshot turn)
    {
        ArgumentNullException.ThrowIfNull(turn);
        return _channel is null || TryEnqueue(new ObserverWorkItem(turn, EvictedTurns: null));
    }

    /// <summary>
    /// 非阻塞入队淘汰轮次通知。返回 false 表示队列已满导致丢弃（调用方应在释放外层锁后调用 <see cref="LogDropped"/>）。
    /// </summary>
    public bool TryEnqueueEvicted(IReadOnlyList<CommittedTurnSnapshot> evictedTurns)
    {
        if (_channel is null || evictedTurns.Count == 0)
            return true;

        return TryEnqueue(new ObserverWorkItem(CommittedTurn: null, evictedTurns));
    }

    public void EnqueueCommitted(CommittedTurnSnapshot turn)
    {
        if (!TryEnqueueCommitted(turn))
            LogDropped("committed");
    }

    public void EnqueueEvicted(IReadOnlyList<CommittedTurnSnapshot> evictedTurns)
    {
        if (!TryEnqueueEvicted(evictedTurns))
            LogDropped("evicted");
    }

    public void LogDropped(string kind)
    {
        _logger.LogWarning("Conversation turn observer queue is full (capacity {Capacity}); dropping {Kind} notification.", QueueCapacity, kind);
    }

    private bool TryEnqueue(ObserverWorkItem item)
    {
        lock (_stateLock)
        {
            if (_disposed || _channel is null)
                return true;

            // 热路径与持外层锁路径严禁阻塞或写日志：队列满时返回 false 由调用方在锁外记录告警。
            if (!_channel.Writer.TryWrite(item))
                return false;

            _consumerTask ??= Task.Run(ConsumeLoopAsync);
            return true;
        }
    }

    private async Task ConsumeLoopAsync()
    {
        CancellationToken token = _drainCts!.Token;
        try
        {
            await foreach (ObserverWorkItem item in _channel!.Reader.ReadAllAsync(token).ConfigureAwait(false))
            {
                for (int i = 0; i < _observers.Length; i++)
                {
                    if (token.IsCancellationRequested)
                        return;

                    IConversationTurnObserver observer = _observers[i];
                    try
                    {
                        if (item.CommittedTurn is not null)
                            await observer.OnTurnCommittedAsync(item.CommittedTurn, token).ConfigureAwait(false);
                        else if (item.EvictedTurns is not null)
                            await observer.OnTurnsEvictedAsync(item.EvictedTurns, token).ConfigureAwait(false);
                    }
                    catch (Exception) when (token.IsCancellationRequested)
                    {
                        return;
                    }
                    catch (Exception exception)
                    {
                        _logger.LogWarning(
                            exception,
                            "Conversation turn observer {ObserverType} failed while handling {Kind} notification.",
                            observer.GetType().Name,
                            item.CommittedTurn is not null ? "committed" : "evicted");
                    }
                }
            }
        }
        catch (OperationCanceledException) when (token.IsCancellationRequested)
        {
        }
    }

    public async ValueTask DisposeAsync()
    {
        Task? consumer;
        lock (_stateLock)
        {
            if (_disposed)
                return;
            _disposed = true;
            _channel?.Writer.TryComplete();
            consumer = _consumerTask;
        }

        if (consumer is null)
        {
            _drainCts?.Dispose();
            return;
        }

        bool exited = false;
        try
        {
            await consumer.WaitAsync(_drainTimeout).ConfigureAwait(false);
            exited = true;
        }
        catch (TimeoutException)
        {
            _logger.LogWarning("Timed out waiting for conversation turn observers to drain; canceling pending callbacks.");
            try { await _drainCts!.CancelAsync().ConfigureAwait(false); } catch { }
            try
            {
                await consumer.WaitAsync(_cancelGracePeriod).ConfigureAwait(false);
                exited = true;
            }
            catch (TimeoutException)
            {
                _logger.LogWarning(
                    "Conversation turn observer ignored cancellation for {GraceMs} ms; continuing shutdown.",
                    (long)_cancelGracePeriod.TotalMilliseconds);
            }
            catch
            {
                exited = true;
            }
        }
        catch
        {
            exited = true;
        }

        if (exited)
        {
            _drainCts?.Dispose();
        }
        else if (_drainCts is not null)
        {
            // 观察者仍未退出时延迟释放 CTS，避免其后续读取 token 触发 ObjectDisposedException。
            _ = consumer.ContinueWith(
                static (_, state) => ((CancellationTokenSource)state!).Dispose(),
                _drainCts,
                CancellationToken.None,
                TaskContinuationOptions.ExecuteSynchronously,
                TaskScheduler.Default);
        }
    }

    private readonly record struct ObserverWorkItem(CommittedTurnSnapshot? CommittedTurn, IReadOnlyList<CommittedTurnSnapshot>? EvictedTurns);
}
