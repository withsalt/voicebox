using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Core.Services.TtsService.Models;

namespace VoiceBox.Assistant.Capabilities.Playback.Models;

internal sealed class SpeechPlaybackRequest : IDisposable
{
    private int _writeClosed;
    private int _writeOverlappedClose;
    private int _audiblePlaybackStarted;

    public SpeechPlaybackRequest(
        long requestId,
        long? ownerTurnId,
        IAsyncEnumerable<SpeakableTextDelta> text,
        CancellationToken callerCancellation,
        CancellationToken runCancellation,
        TtsSynthesisOptions? ttsOptions = null)
    {
        RequestId = requestId;
        OwnerTurnId = ownerTurnId;
        Text = text ?? throw new ArgumentNullException(nameof(text));
        TtsOptions = ttsOptions;
        Cancellation = CancellationTokenSource.CreateLinkedTokenSource(callerCancellation, runCancellation);
        CompletionSource = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
    }

    public long RequestId { get; }

    public long? OwnerTurnId { get; }

    public IAsyncEnumerable<SpeakableTextDelta> Text { get; }

    public TtsSynthesisOptions? TtsOptions { get; }

    public CancellationTokenSource Cancellation { get; }

    public TaskCompletionSource<string> CompletionSource { get; }

    /// <summary>在协调器门锁下由首次归属停止标记，后续重复停止变为幂等空操作。</summary>
    public bool StopIssued { get; set; }

    /// <summary>降音前的原始播放增益，用于在误触发恢复或回合退场时归还设备增益。</summary>
    public float? RestoreGain { get; set; }

    public bool IsWriteClosed => Volatile.Read(ref _writeClosed) != 0;

    public bool WriteOverlappedClose => Volatile.Read(ref _writeOverlappedClose) != 0;

    public bool AudiblePlaybackStarted => Volatile.Read(ref _audiblePlaybackStarted) != 0;

    public void CloseWrites() => Interlocked.Exchange(ref _writeClosed, 1);

    public void MarkAudiblePlaybackStarted() => Interlocked.Exchange(ref _audiblePlaybackStarted, 1);

    public bool TryEnterWrite()
    {
        if (Volatile.Read(ref _writeClosed) != 0)
            return false;

        // 全屏障确保硬件写前观测到并发 CloseWrites，配合 ExitWrite 构成与 ClearQueue 的 Dekker 顺序约束。
        Interlocked.MemoryBarrier();
        return Volatile.Read(ref _writeClosed) == 0;
    }

    public bool ExitWrite()
    {
        Interlocked.MemoryBarrier();
        bool closed = Volatile.Read(ref _writeClosed) != 0;
        if (closed)
            Interlocked.Exchange(ref _writeOverlappedClose, 1);
        return closed;
    }

    public void TrySetResult(string text) => CompletionSource.TrySetResult(text);

    public void TrySetCanceled() => CompletionSource.TrySetCanceled();

    public void TrySetException(Exception exception) => CompletionSource.TrySetException(exception);

    public void Dispose() => Cancellation.Dispose();
}
