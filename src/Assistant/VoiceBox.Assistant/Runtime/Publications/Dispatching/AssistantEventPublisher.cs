using Microsoft.Extensions.Logging;
using System.Threading.Channels;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Kernel.Models;
using VoiceBox.Assistant.Kernel.Signals;
using VoiceBox.Assistant.Runtime.Control;
using VoiceBox.Assistant.Runtime.Control.Contracts;
using VoiceBox.Assistant.Runtime.Publications.Models;

namespace VoiceBox.Assistant.Runtime.Publications.Dispatching;

/// <summary>
/// Single FIFO publication owner backed by a standard unbounded <see cref="Channel{T}"/>.
/// Serializes public events on a single async consumer without dedicating an OS thread, isolates
/// subscriber failures, gates recognition previews, and reports worker faults back to the control plane.
/// </summary>
internal sealed class AssistantEventPublisher : IAsyncDisposable
{
    private readonly object _sender;
    private readonly ITurnStateView _turnState;
    private readonly ILogger _logger;
    private readonly ControlMailbox? _faults;
    private readonly Func<string?, AssistantUserIdentity>? _speakerResolver;
    private readonly Channel<PublicationEvent> _channel = Channel.CreateUnbounded<PublicationEvent>(new UnboundedChannelOptions
    {
        SingleReader = true,
        SingleWriter = false,
        AllowSynchronousContinuations = false,
    });
    private readonly object _stateLock = new();
    private Task _worker = Task.CompletedTask;
    private bool _started;
    private bool _completed;
    private int _disposed;
    private int _faultReported;
    private int _faulted;
    private int _dispatchThreadId;

    public AssistantEventPublisher(
        object sender,
        ITurnStateView turnState,
        ILogger logger,
        ControlMailbox? faults = null,
        bool startWorker = false,
        Func<string?, AssistantUserIdentity>? speakerResolver = null)
    {
        _sender = sender ?? throw new ArgumentNullException(nameof(sender));
        _turnState = turnState ?? throw new ArgumentNullException(nameof(turnState));
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
        _faults = faults;
        _speakerResolver = speakerResolver;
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
        get { lock (_stateLock) return _started; }
    }

    public Task Completion
    {
        get { lock (_stateLock) return _worker; }
    }

    public bool IsFaulted => Volatile.Read(ref _faulted) != 0;

    public bool IsOnDispatchThread => Volatile.Read(ref _dispatchThreadId) == Environment.CurrentManagedThreadId;

    public void Start()
    {
        lock (_stateLock)
        {
            if (_started || _completed || Volatile.Read(ref _disposed) != 0)
                return;

            _started = true;
            _worker = Task.Run(RunWorkerAsync);
        }
    }

    public void PublishStateChanged(AssistantState from, AssistantState to)
        => Enqueue(new PublicationEvent(PublicationEventKind.StateChanged, FromValue: (int)from, ToValue: (int)to));

    public void PublishWakeModeChanged(AssistantWakeMode from, AssistantWakeMode to)
        => Enqueue(new PublicationEvent(PublicationEventKind.WakeModeChanged, FromValue: (int)from, ToValue: (int)to));

    public void PublishWakeupDetected(AssistantWakeupDetectedEventArgs args)
        => Enqueue(new PublicationEvent(PublicationEventKind.WakeupDetected, args ?? throw new ArgumentNullException(nameof(args))));

    public void PublishUserSpeaking(UserSpeakingEventArgs args)
        => Enqueue(new PublicationEvent(PublicationEventKind.UserSpeaking, args ?? throw new ArgumentNullException(nameof(args))));

    public void PublishUserSpoke(UserSpokeEventArgs args)
        => Enqueue(new PublicationEvent(PublicationEventKind.UserSpoke, args ?? throw new ArgumentNullException(nameof(args))));

    public void PublishBargeInStateChanged(BargeInStateChangedEventArgs args)
        => Enqueue(new PublicationEvent(PublicationEventKind.BargeInStateChanged, args ?? throw new ArgumentNullException(nameof(args))));

    public void PublishFaulted(AssistantFaultedEventArgs args)
        => Enqueue(new PublicationEvent(PublicationEventKind.Faulted, args ?? throw new ArgumentNullException(nameof(args))));

    public void PublishResponseTextDelta(ResponseTextDeltaEventArgs args)
        => Enqueue(new PublicationEvent(PublicationEventKind.ResponseTextDelta, args ?? throw new ArgumentNullException(nameof(args))));

    public void PublishResponseGenerated(ResponseGeneratedEventArgs args)
        => Enqueue(new PublicationEvent(PublicationEventKind.ResponseGenerated, args ?? throw new ArgumentNullException(nameof(args))));

    public void PublishResponsePlayed(ResponsePlayedEventArgs args)
        => Enqueue(new PublicationEvent(PublicationEventKind.ResponsePlayed, args ?? throw new ArgumentNullException(nameof(args))));

    public void PublishActiveUserChanged(ActiveUserChangedEventArgs args)
        => Enqueue(new PublicationEvent(PublicationEventKind.ActiveUserChanged, args ?? throw new ArgumentNullException(nameof(args))));

    public void PublishSpeakerRejected(SpeakerRejectedEventArgs args)
        => Enqueue(new PublicationEvent(PublicationEventKind.SpeakerRejected, args ?? throw new ArgumentNullException(nameof(args))));

    /// <summary>
    /// Atomically verifies preview eligibility and resolves the turn's speaker from a SINGLE
    /// <see cref="TurnState"/> snapshot so EO-22 can never emit a stale <see cref="AssistantUserIdentity.Default"/>
    /// across a concurrent turn completion or user switch.
    /// </summary>
    public bool TryResolvePreviewSpeaker(long turnId, out AssistantUserIdentity speaker)
    {
        TurnState snapshot = _turnState.Snapshot;
        if (!snapshot.AllowsSpeakingPreview(turnId))
        {
            speaker = AssistantUserIdentity.Default;
            return false;
        }

        string? userId = snapshot.ActiveUserId;
        if (userId is null && _speakerResolver is not null)
        {
            // When speaker resolution is wired, a valid preview turn always has an active user
            // (either the default slot user or an authenticated voiceprint user).
            speaker = _speakerResolver(null);
            return !speaker.IsAuthenticated && string.Equals(speaker.UserId, AssistantUserIdentity.Default.UserId, StringComparison.Ordinal);
        }

        speaker = _speakerResolver is not null ? _speakerResolver(userId) : AssistantUserIdentity.Default;
        return true;
    }

    public async Task DrainAsync(CancellationToken cancellationToken = default)
    {
        bool started;
        Task worker;
        lock (_stateLock)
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
        lock (_stateLock)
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

    private void Enqueue(PublicationEvent item)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (IsFaulted)
            return;
        if (!_channel.Writer.TryWrite(item))
            throw new InvalidOperationException("Assistant event publisher is no longer running.");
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
            lock (_stateLock)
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
            if (item.Kind != PublicationEventKind.Drain || item.DrainCompletion is null)
                continue;

            if (fault is not null)
                item.DrainCompletion.TrySetException(fault);
            else
                item.DrainCompletion.TrySetResult();
        }
    }

    private void ReportFault(Exception exception)
    {
        Volatile.Write(ref _faulted, 1);
        if (_faults is null || Volatile.Read(ref _disposed) != 0 || Interlocked.Exchange(ref _faultReported, 1) != 0)
            return;

        Raise(Faulted, new AssistantFaultedEventArgs
        {
            Component = "AssistantEventPublisher",
            Exception = exception,
        }, nameof(Faulted));
        string messageKey = exception is InvalidOperationException ? "publication-boundary-fault" : "publication-boundary-worker-fault";
        _faults.TryTerminate(new AssistantFailure("VBX-CTRL-021", "runtime", "AssistantEventPublisher", messageKey));
    }
}
