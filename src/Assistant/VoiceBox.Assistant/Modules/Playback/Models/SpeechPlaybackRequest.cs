namespace VoiceBox.Assistant.Modules.Playback.Models;

internal sealed class SpeechPlaybackRequest : IDisposable
{
    private int _writeClosed;
    private int _writeOverlappedClose;

    public SpeechPlaybackRequest(
        long requestId,
        long? ownerTurnId,
        IAsyncEnumerable<SpeakableTextDelta> text,
        CancellationToken callerCancellation,
        CancellationToken runCancellation)
    {
        RequestId = requestId;
        OwnerTurnId = ownerTurnId;
        Text = text ?? throw new ArgumentNullException(nameof(text));
        Cancellation = CancellationTokenSource.CreateLinkedTokenSource(callerCancellation, runCancellation);
        CompletionSource = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
    }

    public long RequestId { get; }

    public long? OwnerTurnId { get; }

    public IAsyncEnumerable<SpeakableTextDelta> Text { get; }

    public CancellationTokenSource Cancellation { get; }

    public TaskCompletionSource<string> CompletionSource { get; }

    /// <summary>Set under the coordinator gate by the first owner-scoped stop; later stops are no-ops.</summary>
    public bool StopIssued { get; set; }

    /// <summary>Gain to restore after a false candidate or after this request has relinquished its device audio.</summary>
    public float? RestoreGain { get; set; }

    public bool IsWriteClosed => Volatile.Read(ref _writeClosed) != 0;

    public bool WriteOverlappedClose => Volatile.Read(ref _writeOverlappedClose) != 0;

    public void CloseWrites() => Interlocked.Exchange(ref _writeClosed, 1);

    public bool TryEnterWrite() => Volatile.Read(ref _writeClosed) == 0;

    public bool ExitWrite()
    {
        bool closed = Interlocked.CompareExchange(ref _writeClosed, 0, 0) != 0;
        if (closed)
            Volatile.Write(ref _writeOverlappedClose, 1);
        return closed;
    }

    public void TrySetResult(string text)
        => CompletionSource.TrySetResult(text);

    public void TrySetCanceled()
        => CompletionSource.TrySetCanceled();

    public void TrySetException(Exception exception)
        => CompletionSource.TrySetException(exception);

    public void Dispose()
        => Cancellation.Dispose();
}
