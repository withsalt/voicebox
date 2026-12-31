using System.Threading.Channels;
using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.CoreDomain.State;
using VoiceBox.Assistant.Runtime.Context;

namespace VoiceBox.Assistant.Runtime.Events;

/// <summary>
/// 单一 FIFO 对外事件分发器。
/// - 基于无界单读 <see cref="Channel{T}"/> 严格保序且不占用专用 OS 线程；
/// - 消费侧维护无锁 <c>_fencedTurnId</c>，通过 <see cref="PublishTurnFence"/> 零锁丢弃过期回合的增量与预览事件（修复 BUG-04）；
/// - 终态 <see cref="AssistantState.Stopped"/> 走受保护直达兜底路径，即使分发器未启动或已故障也保证至多一次送达（修复 BUG-11 / BUG-17）。
/// </summary>
internal sealed class AssistantEventDispatcher : IAsyncDisposable
{
    private readonly object _sender;
    private readonly StateStore _stateStore;
    private readonly ILogger _logger;
    private readonly ControlChannel? _controlFaults;
    private readonly RuntimeFaultSignal? _faultSignal;
    private readonly IUserIdentityLookup? _identityLookup;
    private readonly Channel<PublicationEvent> _channel = Channel.CreateUnbounded<PublicationEvent>(new UnboundedChannelOptions
    {
        SingleReader = true,
        SingleWriter = false,
        AllowSynchronousContinuations = false,
    });
    private readonly Lock _sync = new();
    private Task _worker = Task.CompletedTask;
    private long _fencedTurnId;
    private bool _started;
    private bool _completed;
    private int _disposed;
    private int _faultReported;
    private int _faulted;
    private int _terminalStoppedPublished;
    private int _dispatchThreadId;

    public AssistantEventDispatcher(
        object sender,
        StateStore stateStore,
        ILogger logger,
        ControlChannel? controlFaults = null,
        RuntimeFaultSignal? faultSignal = null,
        IUserIdentityLookup? identityLookup = null,
        bool startWorker = false)
    {
        _sender = sender ?? throw new ArgumentNullException(nameof(sender));
        _stateStore = stateStore ?? throw new ArgumentNullException(nameof(stateStore));
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
        _controlFaults = controlFaults;
        _faultSignal = faultSignal;
        _identityLookup = identityLookup;
        if (startWorker)
            Start();
    }

    public event EventHandler<AssistantStateChangedEventArgs>? StateChanged;
    public event EventHandler<AssistantWakeModeChangedEventArgs>? WakeModeChanged;
    public event EventHandler<AssistantWakeupDetectedEventArgs>? WakeupDetected;
    public event EventHandler<UserSpeakingEventArgs>? UserSpeaking;
    public event EventHandler<UserSpokeEventArgs>? UserSpoke;
    public event EventHandler<BargeInStateChangedEventArgs>? BargeInStateChanged;
    public event EventHandler<AssistantFaultedEventArgs>? Faulted;
    public event EventHandler<ResponseTextDeltaEventArgs>? ResponseTextDelta;
    public event EventHandler<ResponseGeneratedEventArgs>? ResponseGenerated;
    public event EventHandler<ResponsePlayedEventArgs>? ResponsePlayed;
    public event EventHandler<ActiveUserChangedEventArgs>? ActiveUserChanged;
    public event EventHandler<SpeakerRejectedEventArgs>? SpeakerRejected;

    public bool IsStarted
    {
        get { lock (_sync) return _started; }
    }

    public Task Completion
    {
        get { lock (_sync) return _worker; }
    }

    public bool IsFaulted => Volatile.Read(ref _faulted) != 0;

    public bool IsOnDispatchThread => Volatile.Read(ref _dispatchThreadId) == Environment.CurrentManagedThreadId;

    public void Start()
    {
        lock (_sync)
        {
            if (_started || _completed || Volatile.Read(ref _disposed) != 0)
                return;

            _started = true;
            _worker = Task.Run(RunWorkerAsync);
        }
    }

    public void PublishStateChanged(AssistantState from, AssistantState to)
    {
        if (to == AssistantState.Stopped)
        {
            PublishTerminalStopped(from);
            return;
        }

        Enqueue(new PublicationEvent(PublicationEventKind.StateChanged, FromValue: (int)from, ToValue: (int)to));
    }

    /// <summary>
    /// 受保护终态 <see cref="AssistantState.Stopped"/> 发布入口（至多送达一次）。
    /// 正常运行时入 FIFO 队列保序；若分发器未启动、已故障或通道已封口，则直接走异常隔离的同步投递（修复 BUG-11 / BUG-17）。
    /// </summary>
    public void PublishTerminalStopped(AssistantState from)
    {
        if (from == AssistantState.Stopped)
            return;
        if (Interlocked.Exchange(ref _terminalStoppedPublished, 1) != 0)
            return;

        bool canEnqueue;
        lock (_sync)
            canEnqueue = _started && !_completed && Volatile.Read(ref _disposed) == 0 && !IsFaulted;

        var evt = new PublicationEvent(PublicationEventKind.StateChanged, FromValue: (int)from, ToValue: (int)AssistantState.Stopped);
        if (canEnqueue && _channel.Writer.TryWrite(evt))
            return;

        if (StateChanged is { } handler)
        {
            Raise(handler, new AssistantStateChangedEventArgs
            {
                From = from,
                To = AssistantState.Stopped,
            }, nameof(StateChanged));
        }
    }

    public void PublishWakeModeChanged(AssistantWakeMode from, AssistantWakeMode to)
        => Enqueue(new PublicationEvent(PublicationEventKind.WakeModeChanged, FromValue: (int)from, ToValue: (int)to));

    public void PublishWakeupDetected(AssistantWakeupDetectedEventArgs args)
        => Enqueue(new PublicationEvent(PublicationEventKind.WakeupDetected, args ?? throw new ArgumentNullException(nameof(args))));

    public void PublishUserSpeaking(UserSpeakingEventArgs args, long turnId)
    {
        if (turnId <= 0)
            throw new ArgumentOutOfRangeException(nameof(turnId), "UserSpeaking must carry a positive turnId for TurnFence filtering.");

        Enqueue(new PublicationEvent(PublicationEventKind.UserSpeaking, args ?? throw new ArgumentNullException(nameof(args)), TurnId: turnId));
    }

    public void PublishUserSpoke(UserSpokeEventArgs args)
        => Enqueue(new PublicationEvent(PublicationEventKind.UserSpoke, args ?? throw new ArgumentNullException(nameof(args))));

    public void PublishBargeInStateChanged(BargeInStateChangedEventArgs args)
        => Enqueue(new PublicationEvent(PublicationEventKind.BargeInStateChanged, args ?? throw new ArgumentNullException(nameof(args))));

    public void PublishFaulted(AssistantFaultedEventArgs args)
        => Enqueue(new PublicationEvent(PublicationEventKind.Faulted, args ?? throw new ArgumentNullException(nameof(args))));

    public void PublishResponseTextDelta(ResponseTextDeltaEventArgs args, long turnId)
    {
        if (turnId <= 0)
            throw new ArgumentOutOfRangeException(nameof(turnId), "ResponseTextDelta must carry a positive turnId for TurnFence filtering.");

        Enqueue(new PublicationEvent(PublicationEventKind.ResponseTextDelta, args ?? throw new ArgumentNullException(nameof(args)), TurnId: turnId));
    }

    public void PublishResponseGenerated(ResponseGeneratedEventArgs args)
        => Enqueue(new PublicationEvent(PublicationEventKind.ResponseGenerated, args ?? throw new ArgumentNullException(nameof(args))));

    public void PublishResponsePlayed(ResponsePlayedEventArgs args)
        => Enqueue(new PublicationEvent(PublicationEventKind.ResponsePlayed, args ?? throw new ArgumentNullException(nameof(args))));

    public void PublishActiveUserChanged(ActiveUserChangedEventArgs args)
        => Enqueue(new PublicationEvent(PublicationEventKind.ActiveUserChanged, args ?? throw new ArgumentNullException(nameof(args))));

    public void PublishSpeakerRejected(SpeakerRejectedEventArgs args)
        => Enqueue(new PublicationEvent(PublicationEventKind.SpeakerRejected, args ?? throw new ArgumentNullException(nameof(args))));

    /// <summary>写入回合栅栏，后续队列中所有 TurnId &lt;= retiredTurnId 的流式增量与说话预览将被无锁丢弃（修复 BUG-04）。</summary>
    public void PublishTurnFence(long retiredTurnId)
    {
        if (retiredTurnId <= 0)
            return;

        Enqueue(new PublicationEvent(PublicationEventKind.TurnFence, TurnId: retiredTurnId));
    }

    /// <summary>
    /// 基于单次 <see cref="StateStore.Current"/> 原子快照校验预览资格并解析说话人身份，避免跨回合切换泄露默认用户身份（EO-22）。
    /// </summary>
    public bool TryResolvePreviewSpeaker(long turnId, out AssistantUserIdentity speaker)
    {
        AssistantSnapshot snapshot = _stateStore.Current;
        if (snapshot.Phase is not (LifecyclePhase.Starting or LifecyclePhase.Running)
            || turnId <= 0
            || snapshot.ActiveTurn.TurnId != turnId
            || snapshot.ConversationState is not (AssistantState.Listening or AssistantState.Recognizing)
            || snapshot.ActiveTurn.Authorization is not (TurnAuthorizationStatus.NotRequired or TurnAuthorizationStatus.Authorized))
        {
            speaker = AssistantUserIdentity.Default;
            return false;
        }

        string? userId = snapshot.ActiveTurn.ActiveUserId;
        if (userId is null && _identityLookup is not null)
        {
            speaker = _identityLookup.Resolve(null);
            return !speaker.IsAuthenticated && string.Equals(speaker.UserId, AssistantUserIdentity.Default.UserId, StringComparison.Ordinal);
        }

        speaker = _identityLookup is not null ? _identityLookup.Resolve(userId) : AssistantUserIdentity.Default;
        return true;
    }

    public async Task DrainAsync(CancellationToken cancellationToken = default)
    {
        bool started;
        Task worker;
        lock (_sync)
        {
            started = _started;
            worker = _worker;
        }

        if (!started)
            return;
        if (worker.IsCompleted)
        {
            await worker.ConfigureAwait(false);
            return;
        }

        var drained = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        if (!_channel.Writer.TryWrite(new PublicationEvent(PublicationEventKind.Drain, DrainCompletion: drained)))
        {
            await worker.WaitAsync(cancellationToken).ConfigureAwait(false);
            return;
        }

        try
        {
            await drained.Task.WaitAsync(cancellationToken).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            _ = drained.Task.ContinueWith(
                static task => _ = task.Exception,
                CancellationToken.None,
                TaskContinuationOptions.OnlyOnFaulted | TaskContinuationOptions.ExecuteSynchronously,
                TaskScheduler.Default);
            throw;
        }
    }

    public async ValueTask DisposeAsync()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;

        bool wasStarted;
        Task worker;
        lock (_sync)
        {
            wasStarted = _started;
            _completed = true;
            worker = _worker;
            _channel.Writer.TryComplete();
        }

        if (!wasStarted)
        {
            DrainAbandonedSentinels(fault: null);
            return;
        }

        await worker.ConfigureAwait(false);
    }

    internal void ReportFault(Exception exception)
    {
        ArgumentNullException.ThrowIfNull(exception);
        Volatile.Write(ref _faulted, 1);
        if (Volatile.Read(ref _disposed) != 0 || Interlocked.Exchange(ref _faultReported, 1) != 0)
            return;

        Raise(Faulted, new AssistantFaultedEventArgs
        {
            Component = nameof(AssistantEventDispatcher),
            Exception = exception,
        }, nameof(Faulted));

        string messageKey = exception is InvalidOperationException ? "publication-boundary-fault" : "publication-boundary-worker-fault";
        var failure = new AssistantFailure("VBX-CTRL-021", "runtime", nameof(AssistantEventDispatcher), messageKey, exception);
        _faultSignal?.TryRecord(failure);
        _controlFaults?.TryTerminate(failure);
    }

    private void Enqueue(PublicationEvent item)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (IsFaulted)
            return;
        if (!_channel.Writer.TryWrite(item))
            throw new InvalidOperationException("Assistant event dispatcher is no longer running.");
    }

    private async Task RunWorkerAsync()
    {
        Exception? fault = null;
        try
        {
            ChannelReader<PublicationEvent> reader = _channel.Reader;
            while (await reader.WaitToReadAsync().ConfigureAwait(false))
            {
                while (reader.TryRead(out PublicationEvent item))
                    Dispatch(item);
            }
        }
        catch (Exception exception)
        {
            fault = exception;
            ReportFault(exception);
            throw;
        }
        finally
        {
            lock (_sync)
                _completed = true;
            _channel.Writer.TryComplete();
            DrainAbandonedSentinels(fault);
        }
    }

    private void Dispatch(PublicationEvent item)
    {
        switch (item.Kind)
        {
            case PublicationEventKind.StateChanged:
            {
                if (StateChanged is { } handler)
                {
                    Raise(handler, new AssistantStateChangedEventArgs
                    {
                        From = (AssistantState)item.FromValue,
                        To = (AssistantState)item.ToValue,
                    }, nameof(StateChanged));
                }
                break;
            }
            case PublicationEventKind.WakeModeChanged:
            {
                if (WakeModeChanged is { } handler)
                {
                    Raise(handler, new AssistantWakeModeChangedEventArgs
                    {
                        From = (AssistantWakeMode)item.FromValue,
                        To = (AssistantWakeMode)item.ToValue,
                    }, nameof(WakeModeChanged));
                }
                break;
            }
            case PublicationEventKind.WakeupDetected:
                Raise(WakeupDetected, (AssistantWakeupDetectedEventArgs)item.Payload!, nameof(WakeupDetected));
                break;
            case PublicationEventKind.UserSpeaking:
                if (item.TurnId <= 0 || item.TurnId <= _fencedTurnId)
                    break;
                Raise(UserSpeaking, (UserSpeakingEventArgs)item.Payload!, nameof(UserSpeaking));
                break;
            case PublicationEventKind.UserSpoke:
                Raise(UserSpoke, (UserSpokeEventArgs)item.Payload!, nameof(UserSpoke));
                break;
            case PublicationEventKind.BargeInStateChanged:
                Raise(BargeInStateChanged, (BargeInStateChangedEventArgs)item.Payload!, nameof(BargeInStateChanged));
                break;
            case PublicationEventKind.Faulted:
                Raise(Faulted, (AssistantFaultedEventArgs)item.Payload!, nameof(Faulted));
                break;
            case PublicationEventKind.ResponseTextDelta:
                if (item.TurnId <= 0 || item.TurnId <= _fencedTurnId)
                    break;
                Raise(ResponseTextDelta, (ResponseTextDeltaEventArgs)item.Payload!, nameof(ResponseTextDelta));
                break;
            case PublicationEventKind.ResponseGenerated:
                Raise(ResponseGenerated, (ResponseGeneratedEventArgs)item.Payload!, nameof(ResponseGenerated));
                break;
            case PublicationEventKind.ResponsePlayed:
                Raise(ResponsePlayed, (ResponsePlayedEventArgs)item.Payload!, nameof(ResponsePlayed));
                break;
            case PublicationEventKind.ActiveUserChanged:
                Raise(ActiveUserChanged, (ActiveUserChangedEventArgs)item.Payload!, nameof(ActiveUserChanged));
                break;
            case PublicationEventKind.SpeakerRejected:
                Raise(SpeakerRejected, (SpeakerRejectedEventArgs)item.Payload!, nameof(SpeakerRejected));
                break;
            case PublicationEventKind.TurnFence:
                if (item.TurnId > _fencedTurnId)
                    _fencedTurnId = item.TurnId;
                break;
            case PublicationEventKind.Drain:
                item.DrainCompletion?.TrySetResult();
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(item), item.Kind, null);
        }
    }

    private void Raise<TArgs>(EventHandler<TArgs>? handler, TArgs args, string eventName) where TArgs : EventArgs
    {
        if (handler is null)
            return;

        int previousThreadId = Interlocked.Exchange(ref _dispatchThreadId, Environment.CurrentManagedThreadId);
        try
        {
            foreach (Delegate subscriber in Delegate.EnumerateInvocationList(handler))
            {
                try
                {
                    ((EventHandler<TArgs>)subscriber).Invoke(_sender, args);
                }
                catch (Exception exception)
                {
                    _logger.LogError(exception, "{EventName} event handler threw.", eventName);
                }
            }
        }
        finally
        {
            Volatile.Write(ref _dispatchThreadId, previousThreadId);
        }
    }

    private void DrainAbandonedSentinels(Exception? fault)
    {
        while (_channel.Reader.TryRead(out PublicationEvent item))
        {
            if (item.Kind == PublicationEventKind.StateChanged && (AssistantState)item.ToValue == AssistantState.Stopped && StateChanged is { } handler)
            {
                Raise(handler, new AssistantStateChangedEventArgs
                {
                    From = (AssistantState)item.FromValue,
                    To = AssistantState.Stopped,
                }, nameof(StateChanged));
                continue;
            }

            if (item.Kind != PublicationEventKind.Drain || item.DrainCompletion is null)
                continue;

            if (fault is not null)
                item.DrainCompletion.TrySetException(fault);
            else
                item.DrainCompletion.TrySetResult();
        }
    }
}
