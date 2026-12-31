using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Capabilities.Playback.Models;
using VoiceBox.Assistant.CoreDomain.Contracts;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Capabilities.Playback.Controllers;

/// <summary>
/// 有界设备播放写入器：负责队满退避、写入-关闭原子交错保护，以及作为唯一合法入口同步立/回滚首次硬件写入前的启动保护窗（BUG-19）。
/// </summary>
internal sealed class BoundedPlaybackWriter
{
    private static readonly TimeSpan EnqueueStallTimeout = TimeSpan.FromSeconds(30);
    private const int EnqueueRetryDelayMs = 20;

    private readonly IAssistantAudioOutput _playback;
    private readonly ILogger _logger;
    private readonly TimeProvider _timeProvider;
    private readonly long? _ownerTurnId;
    private readonly IPlaybackObserver? _observer;
    private readonly SpeechPlaybackRequest? _request;
    private readonly int _startupGuardMs;
    private int _firstWriteCommitted;

    public BoundedPlaybackWriter(
        IAssistantAudioOutput playback,
        ILogger logger,
        TimeProvider timeProvider,
        long? ownerTurnId = null,
        IPlaybackObserver? observer = null,
        SpeechPlaybackRequest? request = null,
        int startupGuardMs = 0)
    {
        _playback = playback ?? throw new ArgumentNullException(nameof(playback));
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
        _timeProvider = timeProvider ?? throw new ArgumentNullException(nameof(timeProvider));
        ArgumentOutOfRangeException.ThrowIfNegative(startupGuardMs);
        _ownerTurnId = ownerTurnId;
        _observer = observer;
        _request = request;
        _startupGuardMs = startupGuardMs;
    }

    public ValueTask EnqueueAsync(float[] buffer, int count, CancellationToken cancellationToken)
        => count <= 0 ? ValueTask.CompletedTask : EnqueueAsync(buffer.AsMemory(0, count), cancellationToken);

    public ValueTask EnqueueAsync(ReadOnlyMemory<float> samples, CancellationToken cancellationToken)
    {
        if (samples.IsEmpty)
            return ValueTask.CompletedTask;
        if (cancellationToken.IsCancellationRequested)
            return ValueTask.FromCanceled(cancellationToken);
        if (_request?.IsWriteClosed == true)
            return ValueTask.FromException(new OperationCanceledException("Playback request was stopped.", cancellationToken));

        EnqueueAttemptResult attempt = TryEnqueueGuarded(samples.Span, out int droppedSamples);
        return attempt switch
        {
            EnqueueAttemptResult.Enqueued => ValueTask.CompletedTask,
            EnqueueAttemptResult.Stopped => cancellationToken.IsCancellationRequested
                ? ValueTask.FromCanceled(cancellationToken)
                : ValueTask.FromException(new OperationCanceledException("Playback request was stopped.", cancellationToken)),
            _ => EnqueueSlowAsync(samples, droppedSamples, cancellationToken),
        };
    }

    private async ValueTask EnqueueSlowAsync(ReadOnlyMemory<float> samples, int droppedSamples, CancellationToken cancellationToken)
    {
        long firstFailureTicks = 0;
        long lastLogTicks = 0;

        while (true)
        {
            if (_playback.State != AudioServiceState.Active)
                throw new InvalidOperationException($"播放服务当前状态为 {_playback.State}, 无法入队 {samples.Length} 个样本。");

            long nowTicks = _timeProvider.GetTimestamp();
            if (firstFailureTicks == 0)
            {
                firstFailureTicks = nowTicks;
                lastLogTicks = nowTicks;
            }
            else
            {
                TimeSpan stalled = _timeProvider.GetElapsedTime(firstFailureTicks, nowTicks);
                if (stalled >= EnqueueStallTimeout)
                    throw new TimeoutException($"播放队列连续 {stalled.TotalSeconds:F1}s 未能接收音频块, 最近一次拒绝 {droppedSamples} 个样本。");

                if (_timeProvider.GetElapsedTime(lastLogTicks, nowTicks) >= TimeSpan.FromSeconds(1))
                {
                    lastLogTicks = nowTicks;
                    _logger.LogWarning("播放队列已满, 等待消费后重试入队 ({QueueSize} queued, droppedAttempt={DroppedSamples}).", _playback.QueueSize, droppedSamples);
                }
            }

            await Task.Delay(TimeSpan.FromMilliseconds(EnqueueRetryDelayMs), _timeProvider, cancellationToken).ConfigureAwait(false);
            cancellationToken.ThrowIfCancellationRequested();
            if (_request?.IsWriteClosed == true)
                throw new OperationCanceledException("Playback request was stopped.", cancellationToken);

            EnqueueAttemptResult attempt = TryEnqueueGuarded(samples.Span, out droppedSamples);
            if (attempt == EnqueueAttemptResult.Enqueued)
                return;
            if (attempt == EnqueueAttemptResult.Stopped)
                throw new OperationCanceledException("Playback request was stopped.", cancellationToken);
        }
    }

    private EnqueueAttemptResult TryEnqueueGuarded(ReadOnlySpan<float> samples, out int droppedSamples)
    {
        droppedSamples = 0;
        if (_request is not null && !_request.TryEnterWrite())
            return EnqueueAttemptResult.Stopped;

        bool enqueued = false;
        bool closedAfterWrite = false;
        bool isFirstWrite = Volatile.Read(ref _firstWriteCommitted) == 0;
        bool beforeWriteNotified = false;
        long notifyTurnId = _ownerTurnId ?? 0;

        try
        {
            // 唯一合法起点（BUG-19）：必须在首个 PCM 块落盘设备前同步回调观察者（由 PlaybackRuntimeObserver 唯一立 Guard）。
            if (isFirstWrite && _observer is not null)
            {
                beforeWriteNotified = true;
                _observer.OnBeforeFirstHardwareWrite(notifyTurnId, _startupGuardMs);
            }

            enqueued = _playback.TryEnqueue(samples, out droppedSamples);
        }
        catch
        {
            RollbackFirstWrite(beforeWriteNotified, notifyTurnId);
            throw;
        }
        finally
        {
            if (_request is not null)
                closedAfterWrite = _request.ExitWrite();
        }

        if (closedAfterWrite)
        {
            RollbackFirstWrite(beforeWriteNotified, notifyTurnId);
            if (enqueued)
            {
                try { _playback.ClearQueue(); }
                catch { }
            }

            return EnqueueAttemptResult.Stopped;
        }

        if (enqueued)
        {
            if (isFirstWrite)
            {
                if (_request?.IsWriteClosed == true)
                {
                    RollbackFirstWrite(beforeWriteNotified, notifyTurnId);
                    try { _playback.ClearQueue(); }
                    catch { }
                    return EnqueueAttemptResult.Stopped;
                }

                if (Interlocked.Exchange(ref _firstWriteCommitted, 1) == 0)
                {
                    _request?.MarkAudiblePlaybackStarted();
                    if (_observer is not null)
                    {
                        try { _observer.OnFirstHardwareWriteCommitted(notifyTurnId); }
                        catch (Exception ex) { _logger.LogWarning(ex, "首写提交回调执行失败 (ownerTurnId={OwnerTurnId})。", notifyTurnId); }
                    }
                }
            }

            return EnqueueAttemptResult.Enqueued;
        }

        RollbackFirstWrite(beforeWriteNotified, notifyTurnId);
        return EnqueueAttemptResult.QueueFull;
    }

    private void RollbackFirstWrite(bool beforeWriteNotified, long ownerTurnId)
    {
        if (beforeWriteNotified)
        {
            try { _observer!.OnFirstHardwareWriteAborted(ownerTurnId); }
            catch (Exception ex) { _logger.LogWarning(ex, "首写回滚回调执行失败 (ownerTurnId={OwnerTurnId})。", ownerTurnId); }
        }
    }

    private enum EnqueueAttemptResult : byte
    {
        Enqueued,
        QueueFull,
        Stopped,
    }
}
