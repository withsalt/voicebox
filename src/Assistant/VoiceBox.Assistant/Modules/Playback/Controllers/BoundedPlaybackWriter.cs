using Microsoft.Extensions.Logging;
using System.Diagnostics;
using VoiceBox.Assistant.Modules.AudioFrontend.Contracts;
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
    private int _playbackStartedNotified;

    public BoundedPlaybackWriter(IAssistantAudioOutput playback, ILogger logger, long? ownerTurnId, Action<long>? onPlaybackStarted)
    {
        _playback = playback ?? throw new ArgumentNullException(nameof(playback));
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
        _ownerTurnId = ownerTurnId;
        _onPlaybackStarted = onPlaybackStarted;
    }

    public ValueTask EnqueueAsync(float[] buffer, int count, CancellationToken cancellationToken)
    {
        if (cancellationToken.IsCancellationRequested)
            return ValueTask.FromCanceled(cancellationToken);

        if (_playback.TryEnqueue(buffer.AsSpan(0, count), out int droppedSamples))
        {
            NotifyPlaybackStartedIfNeeded();
            return ValueTask.CompletedTask;
        }

        return EnqueueSlowAsync(buffer, count, droppedSamples, cancellationToken);
    }

    private async ValueTask EnqueueSlowAsync(float[] buffer, int count, int droppedSamples, CancellationToken cancellationToken)
    {
        long firstFailureTicks = 0;
        long lastLogTicks = 0;

        while (true)
        {
            if (_playback.State != AudioServiceState.Active)
                throw new InvalidOperationException($"播放服务当前状态为 {_playback.State.ToString()}, 无法入队 {count} 个样本。");

            long nowTicks = Stopwatch.GetTimestamp();
            if (firstFailureTicks == 0)
            {
                firstFailureTicks = nowTicks;
                lastLogTicks = nowTicks;
            }
            else
            {
                TimeSpan stalled = Stopwatch.GetElapsedTime(firstFailureTicks, nowTicks);
                if (stalled >= EnqueueStallTimeout)
                    throw new TimeoutException($"播放队列连续 {stalled.TotalSeconds:F1}s 未能接收音频块, 最近一次拒绝 {droppedSamples} 个样本。");

                if (Stopwatch.GetElapsedTime(lastLogTicks, nowTicks) >= TimeSpan.FromSeconds(1))
                {
                    lastLogTicks = nowTicks;
                    _logger.LogWarning(
                        "播放队列已满, 等待消费后重试入队 ({QueueSize} queued, droppedAttempt={DroppedSamples}).",
                        _playback.CurrentQueueSize,
                        droppedSamples);
                }
            }

            await Task.Delay(EnqueueRetryDelayMs, cancellationToken).ConfigureAwait(false);
            cancellationToken.ThrowIfCancellationRequested();
            if (_playback.TryEnqueue(buffer.AsSpan(0, count), out droppedSamples))
            {
                NotifyPlaybackStartedIfNeeded();
                return;
            }
        }
    }

    private void NotifyPlaybackStartedIfNeeded()
    {
        if (_ownerTurnId is { } turnId && Volatile.Read(ref _playbackStartedNotified) == 0 && Interlocked.Exchange(ref _playbackStartedNotified, 1) == 0)
            _onPlaybackStarted?.Invoke(turnId);
    }
}
