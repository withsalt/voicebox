using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Modules.AudioFrontend.Contracts;

namespace VoiceBox.Assistant.Modules.Playback.Controllers;

internal sealed class PlaybackDrainWaiter
{
    private const int RequiredIdleSamples = 3;
    private static readonly TimeSpan PollInterval = TimeSpan.FromMilliseconds(50);
    private const double MaxSafetyTimeoutMs = 24 * 60 * 60 * 1000.0;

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
        long startTimestamp = _timeProvider.GetTimestamp();
        bool drained = false;
        int consecutiveIdle = 0;
        int completedEvents = 0;
        int completedBaseline = 0;

        TaskCompletionSource<bool>? completedSignal = null;
        void OnCompleted(object? sender, EventArgs args)
        {
            Interlocked.Increment(ref completedEvents);
            Volatile.Read(ref completedSignal)?.TrySetResult(true);
        }

        _playback.OnPlaybackCompleted += OnCompleted;
        try
        {
            while (true)
            {
                cancellationToken.ThrowIfCancellationRequested();
                var nextSignal = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
                Volatile.Write(ref completedSignal, nextSignal);

                int completedBeforeCheck = Volatile.Read(ref completedEvents);
                if (_playback.CurrentQueueSize == 0 && !_playback.IsPlaying)
                {
                    // OnPlaybackCompleted confirms the hardware backend actually finished draining,
                    // allowing immediate exit. Without the event (e.g. MiniAudio/PortAudio brief gap
                    // between dequeuing a buffer and setting IsPlaying = true), require 3 consecutive
                    // idle polls to confirm playback truly settled.
                    if (Volatile.Read(ref completedEvents) > completedBaseline || ++consecutiveIdle >= RequiredIdleSamples)
                    {
                        drained = true;
                        break;
                    }
                }
                else
                {
                    consecutiveIdle = 0;
                    completedBaseline = completedBeforeCheck;
                }

                TimeSpan elapsed = _timeProvider.GetElapsedTime(startTimestamp);
                if (elapsed >= safetyTimeout)
                    break;

                TimeSpan remaining = safetyTimeout - elapsed;
                TimeSpan delay = remaining < PollInterval ? remaining : PollInterval;
                try
                {
                    await nextSignal.Task.WaitAsync(delay, _timeProvider, cancellationToken).ConfigureAwait(false);
                }
                catch (TimeoutException)
                {
                }
            }
        }
        finally
        {
            _playback.OnPlaybackCompleted -= OnCompleted;
            Volatile.Write(ref completedSignal, null);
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
