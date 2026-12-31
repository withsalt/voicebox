using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Capabilities.Response.Contracts;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class RecordingResponseSessionHost : IResponseSessionHost
{
    private readonly Lock _sync = new();
    private readonly List<(long TurnId, long OperationId, string Text, bool IsThinking)> _deltas = [];
    private readonly List<(long TurnId, long OperationId, bool IsFailure)> _terminated = [];
    private readonly List<(long TurnId, long OperationId, string Text)> _generated = [];
    private readonly List<(long TurnId, long OperationId, string Text, TimeSpan Duration)> _completed = [];
    private long _currentTurnId;
    private long _activeTurnId;
    private long _activeOperationId;
    private CancellationTokenSource? _activeTurnCts;

    public long CurrentTurnId
    {
        get => Volatile.Read(ref _currentTurnId);
        set => Volatile.Write(ref _currentTurnId, value);
    }

    public bool AllowTransitionToSpeaking { get; set; } = true;
    public bool AllowPublishTextDelta { get; set; } = true;
    public bool RejectAcquire { get; set; }
    public Exception? ThrowOnAcquire { get; set; }
    public Action<long, long>? OnAcquireBeforeReturn { get; set; }
    public CancellationTokenSource? LastAcquiredCts { get; private set; }
    public int LeaseDisposeCount { get; private set; }

    public IReadOnlyList<(long TurnId, long OperationId, string Text, bool IsThinking)> Deltas
    {
        get { lock (_sync) return [.. _deltas]; }
    }

    public IReadOnlyList<(long TurnId, long OperationId, bool IsFailure)> Terminated
    {
        get { lock (_sync) return [.. _terminated]; }
    }

    public IReadOnlyList<(long TurnId, long OperationId, string Text)> Generated
    {
        get { lock (_sync) return [.. _generated]; }
    }

    public IReadOnlyList<(long TurnId, long OperationId, string Text, TimeSpan Duration)> Completed
    {
        get { lock (_sync) return [.. _completed]; }
    }

    public bool CancelTurn(long turnId)
    {
        CancellationTokenSource? cts;
        lock (_sync)
        {
            if (_activeTurnId != turnId || _activeTurnCts is null)
                return false;
            cts = _activeTurnCts;
        }

        try { cts.Cancel(); }
        catch (ObjectDisposedException) { return false; }
        return true;
    }

    public bool IsCurrentOperation(long turnId, long operationId)
    {
        lock (_sync)
            return IsFencedCurrentLocked(turnId, operationId) && _activeTurnCts is { IsCancellationRequested: false };
    }

    public bool TryAcquireOperationToken(long turnId, long operationId, out IDisposable? lease, out CancellationToken turnToken)
    {
        lease = null;
        turnToken = new CancellationToken(canceled: true);
        if (ThrowOnAcquire is not null)
            throw ThrowOnAcquire;
        if (RejectAcquire || Volatile.Read(ref _currentTurnId) != turnId)
            return false;

        var cts = new CancellationTokenSource();
        lock (_sync)
        {
            if (Volatile.Read(ref _currentTurnId) != turnId)
            {
                cts.Dispose();
                return false;
            }

            _activeTurnId = turnId;
            _activeOperationId = operationId;
            _activeTurnCts = cts;
            LastAcquiredCts = cts;
        }

        OnAcquireBeforeReturn?.Invoke(turnId, operationId);
        turnToken = cts.Token;
        lease = new ActionDisposable(() =>
        {
            lock (_sync)
            {
                LeaseDisposeCount++;
                if (_activeTurnId == turnId && _activeOperationId == operationId && ReferenceEquals(_activeTurnCts, cts))
                {
                    _activeTurnId = 0;
                    _activeOperationId = 0;
                    _activeTurnCts = null;
                }
            }
            cts.Dispose();
        });
        return true;
    }

    public ValueTask<bool> TryTransitionToSpeakingAsync(long turnId, long operationId, CancellationToken cancellationToken)
        => ValueTask.FromResult(AllowTransitionToSpeaking && IsFencedCurrent(turnId, operationId));

    public bool TryPublishTextDelta(long turnId, long operationId, ResponseTextDeltaEventArgs args)
    {
        lock (_sync)
        {
            if (!AllowPublishTextDelta || !IsFencedCurrentLocked(turnId, operationId))
                return false;

            _deltas.Add((turnId, operationId, args.Text, args.IsThinking));
            return true;
        }
    }

    public ValueTask PublishResponseGeneratedAsync(long turnId, long operationId, string text, CancellationToken cancellationToken)
    {
        lock (_sync)
        {
            if (IsFencedCurrentLocked(turnId, operationId))
                _generated.Add((turnId, operationId, text));
        }

        return ValueTask.CompletedTask;
    }

    public ValueTask PublishPlaybackCompletedAsync(long turnId, long operationId, string spokenText, TimeSpan duration, CancellationToken cancellationToken)
    {
        lock (_sync)
        {
            if (IsFencedCurrentLocked(turnId, operationId))
                _completed.Add((turnId, operationId, spokenText, duration));
        }

        return ValueTask.CompletedTask;
    }

    public ValueTask PublishResponseTerminatedAsync(long turnId, long operationId, bool isFailure)
    {
        lock (_sync)
        {
            if (IsFencedCurrentLocked(turnId, operationId))
                _terminated.Add((turnId, operationId, isFailure));
        }

        return ValueTask.CompletedTask;
    }

    private bool IsFencedCurrent(long turnId, long operationId)
    {
        lock (_sync)
            return IsFencedCurrentLocked(turnId, operationId);
    }

    private bool IsFencedCurrentLocked(long turnId, long operationId)
        => Volatile.Read(ref _currentTurnId) == turnId && _activeTurnId == turnId && _activeOperationId == operationId;

    private sealed class ActionDisposable(Action onDispose) : IDisposable
    {
        private int _disposed;

        public void Dispose()
        {
            if (Interlocked.Exchange(ref _disposed, 1) == 0)
                onDispose();
        }
    }
}
