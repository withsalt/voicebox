using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Modules.AudioFrontend.Contracts;
using VoiceBox.Assistant.Modules.Playback.Models;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Modules.Playback.Controllers;

internal sealed class BoundedPlaybackWriter
{
    private static readonly TimeSpan EnqueueStallTimeout = TimeSpan.FromSeconds(30);
    private const int EnqueueRetryDelayMs = 20;

    private readonly IAssistantAudioOutput _playback;
    private readonly ILogger _logger;
    private readonly long? _ownerTurnId;
    private readonly Action<long>? _onPlaybackStarted;
    private readonly SpeechPlaybackRequest? _request;
    private readonly TimeProvider _timeProvider;
    private int _playbackStartedNotified;

    public BoundedPlaybackWriter(
        IAssistantAudioOutput playback,
        ILogger logger,
        long? ownerTurnId,
        Action<long>? onPlaybackStarted,
        SpeechPlaybackRequest? request = null,
        TimeProvider? timeProvider = null)
    {
        _playback = playback ?? throw new ArgumentNullException(nameof(playback));
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
        _ownerTurnId = ownerTurnId;
        _onPlaybackStarted = onPlaybackStarted;
        _request = request;
        _timeProvider = timeProvider ?? TimeProvider.System;
    }

    public ValueTask EnqueueAsync(float[] buffer, int count, CancellationToken cancellationToken)
    {
        if (cancellationToken.IsCancellationRequested)
            return ValueTask.FromCanceled(cancellationToken);
        if (_request?.IsWriteClosed == true)
            return ValueTask.FromException(new OperationCanceledException("Playback request was stopped.", cancellationToken));

        EnqueueAttemptResult attempt = TryEnqueueGuarded(buffer.AsSpan(0, count), out int droppedSamples);
        return attempt switch
        {
            EnqueueAttemptResult.Enqueued => ValueTask.CompletedTask,
            EnqueueAttemptResult.Stopped => cancellationToken.IsCancellationRequested
                ? ValueTask.FromCanceled(cancellationToken)
                : ValueTask.FromException(new OperationCanceledException("Playback request was stopped.", cancellationToken)),
            _ => EnqueueSlowAsync(buffer, count, droppedSamples, cancellationToken),
        };
    }

    private async ValueTask EnqueueSlowAsync(float[] buffer, int count, int droppedSamples, CancellationToken cancellationToken)
    {
        long firstFailureTicks = 0;
        long lastLogTicks = 0;

        while (true)
        {
            if (_playback.State != AudioServiceState.Active)
                throw new InvalidOperationException($"播放服务当前状态为 {_playback.State.ToString()}, 无法入队 {count} 个样本。");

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
                    _logger.LogWarning(
                        "播放队列已满, 等待消费后重试入队 ({QueueSize} queued, droppedAttempt={DroppedSamples}).",
                        _playback.CurrentQueueSize,
                        droppedSamples);
                }
            }

            await Task.Delay(TimeSpan.FromMilliseconds(EnqueueRetryDelayMs), _timeProvider, cancellationToken).ConfigureAwait(false);
            cancellationToken.ThrowIfCancellationRequested();
            if (_request?.IsWriteClosed == true)
                throw new OperationCanceledException("Playback request was stopped.", cancellationToken);

            EnqueueAttemptResult attempt = TryEnqueueGuarded(buffer.AsSpan(0, count), out droppedSamples);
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
        try
        {
            enqueued = _playback.TryEnqueue(samples, out droppedSamples);
        }
        finally
        {
            if (_request is not null)
                closedAfterWrite = _request.ExitWrite();
        }

        if (closedAfterWrite)
        {
            // Evict any samples that landed in the device queue concurrently with stop immediately
            // rather than leaving an audible burst until async pump unwind reaches ClearActiveAsync.
            if (enqueued)
            {
                try { _playback.ClearQueue(); }
                catch { }
            }
            return EnqueueAttemptResult.Stopped;
        }

        if (enqueued)
        {
            NotifyPlaybackStartedIfNeeded();
            return EnqueueAttemptResult.Enqueued;
        }

        return EnqueueAttemptResult.QueueFull;
    }

    private void NotifyPlaybackStartedIfNeeded()
    {
        if (_request?.IsWriteClosed == true)
            return;
        if (_ownerTurnId is { } turnId && Volatile.Read(ref _playbackStartedNotified) == 0 && Interlocked.Exchange(ref _playbackStartedNotified, 1) == 0)
            _onPlaybackStarted?.Invoke(turnId);
    }

    private enum EnqueueAttemptResult : byte
    {
        Enqueued,
        QueueFull,
        Stopped,
    }
}
