using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Modules.Wakeup.Adapters;
using VoiceBox.Assistant.Modules.Wakeup.Controllers;
using VoiceBox.Assistant.Modules.Wakeup.Models;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.WakeupService;
using VoiceBox.Core.Services.WakeupService.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class WakeupSessionGateConcurrencyTests
{
    [Fact]
    public async Task AsyncStaleOnWakeupStop_DoesNotKillWakeupDetectorAfterConsumption()
    {
        using var wakeup = new AsyncWakeupService();
        var logEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var releaseLog = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var logger = new BlockingOnWakeupDebugLogger(logEntered, releaseLog);

        using var gate = new WakeupSessionGate(
            wakeup,
            preRollSamples: 4000,
            idleTimeout: TimeSpan.FromSeconds(30),
            sampleRate: 16000,
            channels: 1,
            speakerLeadInMs: 50,
            speakerEvidence: null,
            logger: logger);
        gate.Start();

        float[] audio = new float[1600];
        long cursor = 0;
        ProcessedCaptureFrame NextFrame()
        {
            long start = cursor;
            cursor += audio.Length;
            var range = new CaptureRange(StreamEpoch: 1, 1, 1, start, cursor, 1);
            return new ProcessedCaptureFrame(range, 16000, 1, audio, DelaySamples: 0, HasDiscontinuity: false);
        }

        // Establish origin on frame 1.
        _ = gate.OnAudio(NextFrame());
        Assert.Equal(1, wakeup.FeedCount);

        // Fire OnWakeup asynchronously on a background thread and pause it after _lock release, right before StopIfCurrent.
        Task asyncWake = Task.Run(() => wakeup.RaiseWakeup(new WakeupEventArgs("你好小智", 90, 50, 100, 0)));
        await logEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));

        // Audio thread consumes the pending wakeup and re-starts the detector fresh BEFORE the delayed OnWakeup thread runs Stop.
        WakeupAudioDecision consumed = gate.OnAudio(NextFrame());
        Assert.NotNull(consumed.Wakeup);
        Assert.Equal(AssistantWakeMode.ContinuousConversation, gate.Mode);
        Assert.True(wakeup.IsListening);
        Assert.True(wakeup.StopCount >= 1);
        Assert.True(wakeup.StartCount >= 2);

        // Release the delayed OnWakeup thread so its stale StopIfCurrent runs now (BUG-015).
        releaseLog.TrySetResult();
        await asyncWake.WaitAsync(TimeSpan.FromSeconds(5));

        // Detector must STILL be listening and accepting subsequent audio frames.
        Assert.True(wakeup.IsListening);
        int feedsBefore = wakeup.FeedCount;
        _ = gate.OnAudio(NextFrame());
        Assert.Equal(feedsBefore + 1, wakeup.FeedCount);
    }

    [Fact]
    public async Task WakeupDetectorAdapter_ConcurrentFeedAndDispose_DoesNotThrowObjectDisposedException()
    {
        for (int iteration = 0; iteration < 40; iteration++)
        {
            using var wakeup = new AsyncWakeupService();
            var adapter = new WakeupDetectorAdapter(wakeup);
            adapter.SetGateState(epoch: 1, active: true);
            adapter.StartIfCurrent(epoch: 1);

            using var startBarrier = new Barrier(3);
            float[] samples = new float[160];

            Task feeder = Task.Run(() =>
            {
                startBarrier.SignalAndWait();
                for (int i = 0; i < 20; i++)
                    adapter.FeedIfActive(samples);
            });
            Task stopper = Task.Run(() =>
            {
                startBarrier.SignalAndWait();
                adapter.StopIfCurrent(epoch: 1, requireGateState: true);
            });
            Task disposer = Task.Run(() =>
            {
                startBarrier.SignalAndWait();
                adapter.Dispose();
            });

            await Task.WhenAll(feeder, stopper, disposer).WaitAsync(TimeSpan.FromSeconds(5));
        }
    }

    private sealed class AsyncWakeupService : IWakeupService
    {
        private int _listening;
        private int _startCount;
        private int _stopCount;
        private int _feedCount;

        public bool IsListening => Volatile.Read(ref _listening) != 0;
        public int StartCount => Volatile.Read(ref _startCount);
        public int StopCount => Volatile.Read(ref _stopCount);
        public int FeedCount => Volatile.Read(ref _feedCount);

        public event EventHandler<WakeupEventArgs>? WakeupDetected;

        public void Start()
        {
            Interlocked.Increment(ref _startCount);
            Volatile.Write(ref _listening, 1);
        }

        public void Stop()
        {
            Interlocked.Increment(ref _stopCount);
            Volatile.Write(ref _listening, 0);
        }

        public void FeedAudio(ReadOnlySpan<float> audioData) => Interlocked.Increment(ref _feedCount);

        public void RaiseWakeup(WakeupEventArgs args) => WakeupDetected?.Invoke(this, args);

        public void Dispose() { }
    }

    private sealed class BlockingOnWakeupDebugLogger(TaskCompletionSource entered, TaskCompletionSource release) : ILogger
    {
        public IDisposable BeginScope<TState>(TState state) where TState : notnull => NullLogger.Instance.BeginScope(state)!;

        public bool IsEnabled(LogLevel logLevel) => true;

        public void Log<TState>(LogLevel logLevel, EventId eventId, TState state, Exception? exception, Func<TState, Exception?, string> formatter)
        {
            string message = formatter(state, exception);
            if (message.StartsWith("唤醒词命中:", StringComparison.Ordinal))
            {
                entered.TrySetResult();
                release.Task.GetAwaiter().GetResult();
            }
        }
    }
}
