using System.Diagnostics;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Kernel.Signals;
using VoiceBox.Assistant.Runtime.Control.Controllers;
using VoiceBox.Assistant.Runtime.Control.Models;
using VoiceBox.Assistant.Runtime.Publications.Models;

namespace VoiceBox.Assistant.Runtime.Publications.Dispatching;

/// <summary>
/// Single-channel FIFO event publisher running on one dedicated delivery thread so slow subscribers
/// never stall audio callbacks, the control loop, or response streaming, while preserving exact
/// causal order and supporting the first-visible-delta delivery barrier.
/// </summary>
internal sealed class OrderedPublicationBoundary : IAsyncDisposable
{
    private const string PublisherThreadName = "voicebox-assistant-publication-boundary";

    private readonly AssistantEventDispatcher _publisher;
    private readonly AssistantControlIngress? _faults;
    private readonly Queue<PublicationEvent> _queue = new(64);
    private readonly SemaphoreSlim _available = new(0);
    private readonly CancellationTokenSource _stop = new();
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

    public OrderedPublicationBoundary(AssistantEventDispatcher publisher, AssistantControlIngress? faults = null, bool startWorker = true)
    {
        _publisher = publisher ?? throw new ArgumentNullException(nameof(publisher));
        _faults = faults;
        // R6 requires a single publication context. It is a dedicated thread rather than a
        // pooled work item so a released event reaches subscribers immediately even when the
        // host constrains the thread pool; producer threads still never block on delivery.
        var completion = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        _workerThread = new Thread(() => RunWorker(completion))
        {
            IsBackground = true,
            Name = PublisherThreadName,
        };
        _worker = completion.Task;
        if (startWorker)
            Start();
    }

    /// <summary>Composition defers the thread until every collaborator has been constructed.</summary>
    public void Start()
    {
        lock (_queueLock)
        {
            if (_started)
                return;
            _workerThread.Start();
            _started = true;
        }
    }

    public long NextPublicationSequence => Volatile.Read(ref _enqueuedSequence) + 1;

    public long DeliveredSequence => Volatile.Read(ref _deliveredSequence);

    public int PublisherThreadId => Volatile.Read(ref _publisherThreadId);

    public Task Completion => _worker;

    /// <summary>True after the worker has emitted its terminal publication watermark.</summary>
    public bool IsFaulted => Volatile.Read(ref _faulted) != 0;

    public long RaiseStateChanged(AssistantState from, AssistantState to)
        => Enqueue(PublicationEventKind.StateChanged, payload: null, (int)from, (int)to);

    public long RaiseWakeModeChanged(AssistantWakeMode from, AssistantWakeMode to)
        => Enqueue(PublicationEventKind.WakeModeChanged, payload: null, (int)from, (int)to);

    public long RaiseWakeupDetected(AssistantWakeupDetectedEventArgs args)
        => Enqueue(PublicationEventKind.WakeupDetected, args ?? throw new ArgumentNullException(nameof(args)));

    public long RaiseUserSpeaking(UserSpeakingEventArgs args)
        => Enqueue(PublicationEventKind.UserSpeaking, args ?? throw new ArgumentNullException(nameof(args)));

    public long RaiseUserSpoke(UserSpokeEventArgs args)
        => Enqueue(PublicationEventKind.UserSpoke, args ?? throw new ArgumentNullException(nameof(args)));

    public long RaiseBargeInValidation(BargeInValidationEventArgs args)
        => Enqueue(PublicationEventKind.BargeInValidation, args ?? throw new ArgumentNullException(nameof(args)));

    public long RaiseFaulted(AssistantFaultedEventArgs args)
        => Enqueue(PublicationEventKind.Faulted, args ?? throw new ArgumentNullException(nameof(args)));

    public long RaiseAssistantText(AssistantTextEventArgs args)
        => Enqueue(PublicationEventKind.AssistantText, args ?? throw new ArgumentNullException(nameof(args)));

    public long RaiseAssistantResponseGenerated(AssistantResponseGeneratedEventArgs args)
        => Enqueue(PublicationEventKind.AssistantResponseGenerated, args ?? throw new ArgumentNullException(nameof(args)));

    public long RaiseAssistantReplied(AssistantReplyEventArgs args)
        => Enqueue(PublicationEventKind.AssistantReplied, args ?? throw new ArgumentNullException(nameof(args)));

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
                // Delivery advances before SignalProgress swaps the TCS. Recheck while
                // holding that same swap lock so a waiter cannot attach to the next,
                // unsignaled TCS after its requested sequence was already delivered.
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

        CompleteQueue(discardPending: false);
        Start();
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
            _available.Release();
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
            _available.Release();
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
                // Once the only consumer exits, any queued events can never be delivered. Close
                // admission and release their payloads before exposing worker completion.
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
                Dispatch(in item);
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

    private void Dispatch(in PublicationEvent item)
    {
        switch (item.Kind)
        {
            case PublicationEventKind.StateChanged:
                _publisher.RaiseStateChanged((AssistantState)item.FromValue, (AssistantState)item.ToValue);
                break;
            case PublicationEventKind.WakeModeChanged:
                _publisher.RaiseWakeModeChanged((AssistantWakeMode)item.FromValue, (AssistantWakeMode)item.ToValue);
                break;
            case PublicationEventKind.WakeupDetected:
                _publisher.RaiseWakeupDetected((AssistantWakeupDetectedEventArgs)item.Payload!);
                break;
            case PublicationEventKind.UserSpeaking:
                _publisher.RaiseUserSpeaking((UserSpeakingEventArgs)item.Payload!);
                break;
            case PublicationEventKind.UserSpoke:
                _publisher.RaiseUserSpoke((UserSpokeEventArgs)item.Payload!);
                break;
            case PublicationEventKind.BargeInValidation:
                _publisher.RaiseBargeInValidation((BargeInValidationEventArgs)item.Payload!);
                break;
            case PublicationEventKind.Faulted:
                _publisher.RaiseFaulted((AssistantFaultedEventArgs)item.Payload!);
                break;
            case PublicationEventKind.AssistantText:
                _publisher.RaiseAssistantText((AssistantTextEventArgs)item.Payload!);
                break;
            case PublicationEventKind.AssistantResponseGenerated:
                _publisher.RaiseAssistantResponseGenerated((AssistantResponseGeneratedEventArgs)item.Payload!);
                break;
            case PublicationEventKind.AssistantReplied:
                _publisher.RaiseAssistantReplied((AssistantReplyEventArgs)item.Payload!);
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(item), item.Kind, null);
        }
    }

    private void ThrowIfUnavailable()
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (Volatile.Read(ref _terminated) != 0 || _completed)
            throw new InvalidOperationException("Ordered publication boundary is no longer running.");
    }

    private void ReportFault(Exception exception)
    {
        if (_faults is null || Volatile.Read(ref _disposed) != 0 || Interlocked.Exchange(ref _faultReported, 1) != 0)
            return;

        // Emit the terminal watermark on this same publication context before latching the control
        // plane; the subsequent Kernel fault effect observes IsFaulted and does not enqueue a second event.
        Volatile.Write(ref _faulted, 1);
        _publisher.RaiseFaulted(new AssistantFaultedEventArgs
        {
            Component = "OrderedPublicationBoundary",
            Exception = exception,
        });
        _faults.TryTerminate(
            new AssistantFailure(
                "VBX-CTRL-021",
                "runtime",
                "OrderedPublicationBoundary",
                exception is InvalidOperationException
                    ? "publication-boundary-fault"
                    : "publication-boundary-worker-fault"),
            Stopwatch.GetTimestamp(),
            out _);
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
