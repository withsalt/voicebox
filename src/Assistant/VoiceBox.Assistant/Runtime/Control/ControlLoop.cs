using VoiceBox.Assistant.CoreDomain.Contracts;
using VoiceBox.Assistant.CoreDomain.State;
using VoiceBox.Assistant.Runtime.Context;

namespace VoiceBox.Assistant.Runtime.Control;

/// <summary>
/// 独占 OS 消费线程控制循环（实现 <see cref="ILifecycleParticipant"/>）。
/// 将高频实时打断分发隔离在线程池饥饿之外，并在 <see cref="StopAsync"/> 时完整关闭双车道、排空屏障并等待 OS 线程彻底退出。
/// </summary>
internal sealed class ControlLoop : ILifecycleParticipant, IDisposable
{
    private const string ConsumerThreadName = "voicebox-assistant-control-loop";

    private readonly ControlChannel _channel;
    private readonly IControlMessageHandler _handler;
    private readonly Lock _sync = new();
    private Task _loopTask = Task.CompletedTask;
    private bool _started;
    private bool _disposed;

    public ControlLoop(ControlChannel channel, IControlMessageHandler handler)
    {
        _channel = channel ?? throw new ArgumentNullException(nameof(channel));
        _handler = handler ?? throw new ArgumentNullException(nameof(handler));
    }

    public string Name => nameof(ControlLoop);

    public bool IsStarted
    {
        get { lock (_sync) return _started; }
    }

    public bool IsRunning
    {
        get { lock (_sync) return _started && !_loopTask.IsCompleted; }
    }

    internal Task LoopTask
    {
        get { lock (_sync) return _loopTask; }
    }

    public Task StartAsync(CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        EnsureStarted();
        return Task.CompletedTask;
    }

    public void EnsureStarted()
    {
        lock (_sync)
        {
            if (_started || _disposed)
                return;

            var completion = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            if (!_channel.TryAttachConsumer(completion.Task))
                throw new InvalidOperationException("ControlChannel could not attach consumer loop.");

            _loopTask = completion.Task;
            _started = true;
            var consumer = new Thread(() => RunConsumer(completion))
            {
                IsBackground = true,
                Name = ConsumerThreadName,
            };
            consumer.Start();
        }
    }

    public Task StopAsync() => StopAsync(CancellationToken.None);

    /// <summary>
    /// 停机时原子关闭通道入口、排空在途控制消息、发出停机信号并等待消费 OS 线程彻底退出（修复 BUG-08）。
    /// </summary>
    public async Task StopAsync(CancellationToken cancellationToken)
    {
        try
        {
            await _channel.DrainAndCloseIngressAsync(cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            _channel.RequestStop();
        }

        await WaitForCompletionAsync(cancellationToken).ConfigureAwait(false);
    }

    public async ValueTask DisposeAsync()
    {
        Task loopTask;
        lock (_sync)
        {
            if (_disposed)
                return;

            _disposed = true;
            loopTask = _loopTask;
        }

        _channel.RequestStop();
        if (!loopTask.IsCompleted && !_channel.IsOnConsumerThread)
            try { await loopTask.ConfigureAwait(false); } catch { }
    }

    public void WaitForCompletion()
    {
        Task loopTask = LoopTask;
        if (loopTask.IsCompleted || _channel.IsOnConsumerThread)
            return;

        try { loopTask.GetAwaiter().GetResult(); }
        catch (OperationCanceledException) { }
    }

    public async Task WaitForCompletionAsync(CancellationToken cancellationToken = default)
    {
        Task loopTask = LoopTask;
        if (loopTask.IsCompleted || _channel.IsOnConsumerThread)
            return;

        try
        {
            Task waitTask = cancellationToken.CanBeCanceled ? loopTask.WaitAsync(cancellationToken) : loopTask;
            await waitTask.ConfigureAwait(false);
        }
        catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested)
        {
        }
    }

    public void Dispose()
    {
        Task loopTask;
        lock (_sync)
        {
            if (_disposed)
                return;

            _disposed = true;
            loopTask = _loopTask;
        }

        _channel.RequestStop();
        if (!loopTask.IsCompleted && !_channel.IsOnConsumerThread)
            try { loopTask.GetAwaiter().GetResult(); } catch { }
    }

    private void RunConsumer(TaskCompletionSource completion)
    {
        _channel.RegisterConsumerThread(Environment.CurrentManagedThreadId);
        Exception? unhandled = null;
        try
        {
            RunLoop();
        }
        catch (Exception exception)
        {
            unhandled = exception;
        }

        _channel.CompleteConsumer();
        if (unhandled is not null)
            completion.TrySetException(unhandled);
        else
            completion.TrySetResult();
    }

    private void RunLoop()
    {
        int consecutiveCritical = 0;

        while (true)
        {
            ControlDequeueItem item = _channel.DequeueNext(ref consecutiveCritical);
            switch (item.Kind)
            {
                case ControlDequeueKind.Stop:
                    return;

                case ControlDequeueKind.TerminalFault:
                    ConvergeTerminalFault(item.TerminalFault);
                    return;

                case ControlDequeueKind.Critical:
                    if (!DispatchCritical(item))
                        return;
                    break;

                case ControlDequeueKind.Barrier:
                    _channel.MarkBarrierPassed(item.BarrierCompletion);
                    break;

                case ControlDequeueKind.NormalMessage:
                    if (!DispatchNormal(item))
                        return;
                    break;
            }
        }
    }

    private bool DispatchCritical(ControlDequeueItem item)
    {
        try
        {
            if (_channel.IsBarrierPassed)
                return true;

            _ = _handler.HandleMessage(item.Message);
            return true;
        }
        catch (Exception exception)
        {
            return HandleDispatchException(exception);
        }
        finally
        {
            _channel.CompleteCriticalItem(item.TrackInterruptionAdmission);
        }
    }

    private bool DispatchNormal(ControlDequeueItem item)
    {
        if (_channel.IsBarrierPassed)
        {
            item.MessageCompletion?.TrySetResult(ControlVerdict.Rejected);
            return true;
        }

        try
        {
            ControlVerdict verdict = _handler.HandleMessage(item.Message);
            item.MessageCompletion?.TrySetResult(verdict);
            return true;
        }
        catch (Exception exception)
        {
            item.MessageCompletion?.TrySetResult(ControlVerdict.Rejected);
            return HandleDispatchException(exception);
        }
    }

    private bool HandleDispatchException(Exception exception)
    {
        if (!_channel.TryRecordHandlerFault(exception, out AssistantFailure faultToConverge))
            return false;

        ConvergeTerminalFault(faultToConverge);
        return false;
    }

    private void ConvergeTerminalFault(AssistantFailure fault)
    {
        _channel.MarkTerminatedAndDrain();
        _handler.HandleTerminalFault(fault);
    }
}
