using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Kernel.Signals;
using VoiceBox.Assistant.Runtime.Control;
using VoiceBox.Assistant.Runtime.Control.Contracts;
using VoiceBox.Assistant.Runtime.Publications.Models;

namespace VoiceBox.Assistant.Runtime.Publications.Dispatching;

/// <summary>
/// Single FIFO publication owner. It serializes public events on one dedicated thread, isolates
/// subscriber failures, gates recognition previews, and reports worker faults back to the control
/// plane without forming a construction cycle.
/// </summary>
internal sealed class AssistantEventPublisher : IAsyncDisposable
{
    private const string PublisherThreadName = "voicebox-assistant-events";

    private readonly object _sender;
    private readonly ITurnStateView _turnState;
    private readonly ILogger _logger;
    private readonly ControlMailbox? _faults;
    private readonly Queue<PublicationEvent> _queue = new(64);
    private readonly SemaphoreSlim _available = new(0);
    private readonly CancellationTokenSource _stop = new();
    private readonly TaskCompletionSource _workerCompletion = new(TaskCreationOptions.RunContinuationsAsynchronously);
    private readonly Task _worker;
    private readonly Thread _workerThread;
    private readonly object _queueLock = new();
    private readonly object _progressLock = new();
    private TaskCompletionSource? _progress;
    private bool _started;
    private bool _signaled;
    private bool _completed;
    private long _enqueuedSequence;
    private long _deliveredSequence;
    private int _publisherThreadId;
    private int _disposed;
    private int _terminated;
    private int _faultReported;
    private int _faulted;

    public AssistantEventPublisher(
        object sender,
        ITurnStateView turnState,
        ILogger logger,
        ControlMailbox? faults = null,
        bool startWorker = false)
    {
        _sender = sender ?? throw new ArgumentNullException(nameof(sender));
        _turnState = turnState ?? throw new ArgumentNullException(nameof(turnState));
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
        _faults = faults;
        _workerThread = new Thread(() => RunWorker(_workerCompletion))
        {
            IsBackground = true,
            Name = PublisherThreadName,
        };
        _worker = _workerCompletion.Task;
        if (startWorker)
            Start();
    }

    public event EventHandler<AssistantStateChangedEventArgs>? StateChanged;
    public event EventHandler<AssistantWakeModeChangedEventArgs>? WakeModeChanged;
    public event EventHandler<AssistantWakeupDetectedEventArgs>? WakeupDetected;
    public event EventHandler<UserSpeakingEventArgs>? UserSpeaking;
    public event EventHandler<UserSpokeEventArgs>? UserSpoke;
    public event EventHandler<BargeInValidationEventArgs>? BargeInValidation;
    public event EventHandler<AssistantFaultedEventArgs>? Faulted;
    public event EventHandler<AssistantTextEventArgs>? AssistantText;
    public event EventHandler<AssistantResponseGeneratedEventArgs>? AssistantResponseGenerated;
    public event EventHandler<AssistantReplyEventArgs>? AssistantReplied;

    public long NextPublicationSequence => Volatile.Read(ref _enqueuedSequence) + 1;

    public long DeliveredSequence => Volatile.Read(ref _deliveredSequence);

    public long LastPublicationSequence => Volatile.Read(ref _enqueuedSequence);

    public int PublisherThreadId => Volatile.Read(ref _publisherThreadId);

    public Task Completion => _worker;

    public bool IsFaulted => Volatile.Read(ref _faulted) != 0;

    public void Start()
    {
        lock (_queueLock)
        {
            if (_started || _completed || Volatile.Read(ref _disposed) != 0)
                return;
            _workerThread.Start();
            _started = true;
        }
    }

    public long PublishStateChanged(AssistantState from, AssistantState to)
        => IsFaulted ? 0 : Enqueue(PublicationEventKind.StateChanged, payload: null, (int)from, (int)to);

    public long PublishWakeModeChanged(AssistantWakeMode from, AssistantWakeMode to)
        => Enqueue(PublicationEventKind.WakeModeChanged, payload: null, (int)from, (int)to);

    public long PublishWakeupDetected(AssistantWakeupDetectedEventArgs args)
        => Enqueue(PublicationEventKind.WakeupDetected, args ?? throw new ArgumentNullException(nameof(args)));

    public long PublishUserSpeaking(UserSpeakingEventArgs args)
        => Enqueue(PublicationEventKind.UserSpeaking, args ?? throw new ArgumentNullException(nameof(args)));

    public long PublishUserSpoke(UserSpokeEventArgs args)
        => Enqueue(PublicationEventKind.UserSpoke, args ?? throw new ArgumentNullException(nameof(args)));

    public long PublishBargeInValidation(BargeInValidationEventArgs args)
        => Enqueue(PublicationEventKind.BargeInValidation, args ?? throw new ArgumentNullException(nameof(args)));

    public long PublishFaulted(AssistantFaultedEventArgs args)
        => Enqueue(PublicationEventKind.Faulted, args ?? throw new ArgumentNullException(nameof(args)));

    public long PublishAssistantText(AssistantTextEventArgs args)
        => Enqueue(PublicationEventKind.AssistantText, args ?? throw new ArgumentNullException(nameof(args)));

    public long PublishAssistantResponseGenerated(AssistantResponseGeneratedEventArgs args)
        => Enqueue(PublicationEventKind.AssistantResponseGenerated, args ?? throw new ArgumentNullException(nameof(args)));

    public long PublishAssistantReplied(AssistantReplyEventArgs args)
        => Enqueue(PublicationEventKind.AssistantReplied, args ?? throw new ArgumentNullException(nameof(args)));

    public bool AllowsPublish(long turnId) => _turnState.Snapshot.AllowsSpeakingPreview(turnId);

    public async Task DrainAsync(CancellationToken cancellationToken = default)
    {
        long target = Volatile.Read(ref _enqueuedSequence);
        await WaitUntilDeliveredAsync(target, cancellationToken).ConfigureAwait(false);
    }

    public async Task WaitUntilDeliveredAsync(long publicationSequence, CancellationToken cancellationToken = default)
    {
        if (publicationSequence < 0 || publicationSequence > Volatile.Read(ref _enqueuedSequence))
            throw new ArgumentOutOfRangeException(nameof(publicationSequence));

        while (Volatile.Read(ref _deliveredSequence) < publicationSequence)
        {
            if (_worker.IsCompleted)
            {
                await _worker.ConfigureAwait(false);
                return;
            }

            Task progress;
            lock (_progressLock)
            {
                if (Volatile.Read(ref _deliveredSequence) >= publicationSequence)
                    return;
                progress = (_progress ??= CreateProgressSource()).Task;
            }

            Task completed = await Task.WhenAny(progress, _worker).WaitAsync(cancellationToken).ConfigureAwait(false);
            if (completed == _worker)
            {
                await _worker.ConfigureAwait(false);
                return;
            }
        }
    }

    public async ValueTask DisposeAsync()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;

        bool wasStarted;
        bool shouldRelease = false;
        lock (_queueLock)
        {
            wasStarted = _started;
            _completed = true;
            if (!wasStarted)
            {
                _queue.Clear();
                Volatile.Write(ref _terminated, 1);
            }
            else if (!_signaled)
            {
                _signaled = true;
                shouldRelease = true;
            }
        }

        if (!wasStarted)
        {
            _workerCompletion.TrySetResult();
            SignalProgress();
            _stop.Cancel();
            _stop.Dispose();
            _available.Dispose();
            return;
        }

        if (shouldRelease)
            _available.Release();
        try
        {
            await _worker.ConfigureAwait(false);
        }
        finally
        {
            _stop.Cancel();
            _stop.Dispose();
            _available.Dispose();
        }
    }

    private long Enqueue(PublicationEventKind kind, object? payload, int fromValue = 0, int toValue = 0)
    {
        bool shouldRelease = false;
        long sequence;
        lock (_queueLock)
        {
            ThrowIfUnavailable();
            sequence = _enqueuedSequence + 1;
            Volatile.Write(ref _enqueuedSequence, sequence);
            _queue.Enqueue(new PublicationEvent(sequence, kind, payload, fromValue, toValue));
            if (!_signaled)
            {
                _signaled = true;
                shouldRelease = true;
            }
        }

        if (shouldRelease)
        {
            try { _available.Release(); }
            catch (ObjectDisposedException) { }
        }
        return sequence;
    }

    private void CompleteQueue(bool discardPending)
    {
        bool shouldRelease = false;
        lock (_queueLock)
        {
            _completed = true;
            if (discardPending)
                _queue.Clear();
            if (!_signaled)
            {
                _signaled = true;
                shouldRelease = true;
            }
        }

        if (shouldRelease)
        {
            try { _available.Release(); }
            catch (ObjectDisposedException) { }
        }
    }

    private void RunWorker(TaskCompletionSource completion)
    {
        try
        {
            try
            {
                Run();
            }
            finally
            {
                Volatile.Write(ref _terminated, 1);
                CompleteQueue(discardPending: true);
            }

            completion.TrySetResult();
        }
        catch (OperationCanceledException exception)
        {
            completion.TrySetCanceled(exception.CancellationToken);
        }
        catch (Exception exception)
        {
            ReportFault(exception);
            completion.TrySetException(exception);
        }
    }

    private void Run()
    {
        try
        {
            Volatile.Write(ref _publisherThreadId, Environment.CurrentManagedThreadId);
            while (TryDequeueOrWait(out PublicationEvent item))
            {
                Dispatch(item);
                Volatile.Write(ref _deliveredSequence, item.Sequence);
                SignalProgress();
            }
        }
        catch
        {
            SignalProgress();
            throw;
        }
    }

    private bool TryDequeueOrWait(out PublicationEvent item)
    {
        while (true)
        {
            lock (_queueLock)
            {
                if (_queue.TryDequeue(out item))
                    return true;
                if (_completed)
                {
                    item = default;
                    return false;
                }
                _signaled = false;
            }

            _available.Wait(_stop.Token);
        }
    }

    private void Dispatch(PublicationEvent item)
    {
        switch (item.Kind)
        {
            case PublicationEventKind.StateChanged:
                {
                    var args = new AssistantStateChangedEventArgs { From = (AssistantState)item.FromValue, To = (AssistantState)item.ToValue };
                    Raise(StateChanged, args, nameof(StateChanged));
                    break;
                }
            case PublicationEventKind.WakeModeChanged:
                {
                    var args = new AssistantWakeModeChangedEventArgs { From = (AssistantWakeMode)item.FromValue, To = (AssistantWakeMode)item.ToValue };
                    Raise(WakeModeChanged, args, nameof(WakeModeChanged));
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
            case PublicationEventKind.BargeInValidation:
                Raise(BargeInValidation, (BargeInValidationEventArgs)item.Payload!, nameof(BargeInValidation));
                break;
            case PublicationEventKind.Faulted:
                Raise(Faulted, (AssistantFaultedEventArgs)item.Payload!, nameof(Faulted));
                break;
            case PublicationEventKind.AssistantText:
                Raise(AssistantText, (AssistantTextEventArgs)item.Payload!, nameof(AssistantText));
                break;
            case PublicationEventKind.AssistantResponseGenerated:
                Raise(AssistantResponseGenerated, (AssistantResponseGeneratedEventArgs)item.Payload!, nameof(AssistantResponseGenerated));
                break;
            case PublicationEventKind.AssistantReplied:
                Raise(AssistantReplied, (AssistantReplyEventArgs)item.Payload!, nameof(AssistantReplied));
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(item), item.Kind, null);
        }
    }

    private void Raise<TArgs>(EventHandler<TArgs>? handler, TArgs args, string eventName)
        where TArgs : EventArgs
    {
        if (handler is null)
            return;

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

    private void ThrowIfUnavailable()
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (Volatile.Read(ref _terminated) != 0 || _completed)
            throw new InvalidOperationException("Assistant event publisher is no longer running.");
    }

    private void ReportFault(Exception exception)
    {
        if (_faults is null || Volatile.Read(ref _disposed) != 0 || Interlocked.Exchange(ref _faultReported, 1) != 0)
            return;

        Volatile.Write(ref _faulted, 1);
        Raise(Faulted, new AssistantFaultedEventArgs
        {
            Component = "AssistantEventPublisher",
            Exception = exception,
        }, nameof(Faulted));
        _faults.TryTerminate(new AssistantFailure(
            "VBX-CTRL-021",
            "runtime",
            "AssistantEventPublisher",
            exception is InvalidOperationException ? "publication-boundary-fault" : "publication-boundary-worker-fault"));
    }

    private void SignalProgress()
    {
        TaskCompletionSource? completed;
        lock (_progressLock)
        {
            completed = _progress;
            _progress = null;
        }
        completed?.TrySetResult();
    }

    private static TaskCompletionSource CreateProgressSource()
        => new(TaskCreationOptions.RunContinuationsAsynchronously);
}
