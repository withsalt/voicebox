using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Modules.AudioFrontend.Contracts;

namespace VoiceBox.Assistant.Modules.Playback.Controllers;

internal sealed class PlaybackDrainWaiter
{
    private static readonly TimeSpan PollInterval = TimeSpan.FromMilliseconds(50);
    private const double MaxSafetyTimeoutMs = 24 * 60 * 60 * 1000.0;
    private const int RequiredIdleSamples = 3;

    private readonly IAssistantAudioOutput _playback;
    private readonly ILogger _logger;
    private readonly int _tailBufferMs;
    private readonly TimeProvider _timeProvider;

    public PlaybackDrainWaiter(IAssistantAudioOutput playback, ILogger logger, int tailBufferMs, TimeProvider? timeProvider = null)
    {
        _playback = playback ?? throw new ArgumentNullException(nameof(playback));
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
        _tailBufferMs = tailBufferMs;
        _timeProvider = timeProvider ?? TimeProvider.System;
    }

    public async Task WaitAsync(long totalSamples, int sampleRate, CancellationToken cancellationToken)
    {
        double expectedMs = sampleRate > 0 && totalSamples > 0 ? totalSamples * 1000.0 / sampleRate : 0;
        double safetyTimeoutMs = double.IsFinite(expectedMs) ? Math.Min(expectedMs * 2 + 5000, MaxSafetyTimeoutMs) : MaxSafetyTimeoutMs;
        TimeSpan safetyTimeout = TimeSpan.FromMilliseconds(safetyTimeoutMs);
        int idleStreak = 0;
        long startTimestamp = _timeProvider.GetTimestamp();
        bool drained = false;

        while (true)
        {
            cancellationToken.ThrowIfCancellationRequested();
            bool idle = _playback.CurrentQueueSize == 0 && !_playback.IsPlaying;
            if (idle)
            {
                if (++idleStreak >= RequiredIdleSamples)
                {
                    drained = true;
                    break;
                }
            }
            else
            {
                idleStreak = 0;
            }

            TimeSpan elapsed = _timeProvider.GetElapsedTime(startTimestamp);
            if (elapsed >= safetyTimeout)
                break;

            TimeSpan remaining = safetyTimeout - elapsed;
            TimeSpan delay = remaining < PollInterval ? remaining : PollInterval;
            await Task.Delay(delay, _timeProvider, cancellationToken).ConfigureAwait(false);
        }

        if (!drained)
        {
            cancellationToken.ThrowIfCancellationRequested();
            TimeSpan elapsed = _timeProvider.GetElapsedTime(startTimestamp);
            int queueSize = _playback.CurrentQueueSize;
            bool isPlaying = _playback.IsPlaying;
            _logger.LogWarning(
                "播放排空轮询超时 ({Waited:F0}ms / {Safety:F0}ms, queueSize={QueueSize}, isPlaying={IsPlaying}), 可能存在播放堆积。",
                elapsed.TotalMilliseconds,
                safetyTimeout.TotalMilliseconds,
                queueSize,
                isPlaying);
            throw new TimeoutException(
                $"播放排空轮询超时 ({elapsed.TotalMilliseconds:F0}ms / {safetyTimeout.TotalMilliseconds:F0}ms, queueSize={queueSize}, isPlaying={isPlaying}).");
        }

        if (_tailBufferMs > 0)
            await Task.Delay(TimeSpan.FromMilliseconds(_tailBufferMs), _timeProvider, cancellationToken).ConfigureAwait(false);
    }
}
