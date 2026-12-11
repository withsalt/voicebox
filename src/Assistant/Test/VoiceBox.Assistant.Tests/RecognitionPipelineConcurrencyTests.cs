using Microsoft.Extensions.Logging.Abstractions;
using System.Runtime.CompilerServices;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Kernel;
using VoiceBox.Assistant.Kernel.Models;
using VoiceBox.Assistant.Modules.Recognition.Controllers;
using VoiceBox.Assistant.Modules.Recognition.Models;
using VoiceBox.Assistant.Runtime.Control.Contracts;
using VoiceBox.Assistant.Runtime.Control.State;
using VoiceBox.Assistant.Runtime.Publications.Dispatching;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Core.Services.ASRService;
using VoiceBox.Core.Services.ASRService.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class RecognitionPipelineConcurrencyTests
{
    [Fact]
    public async Task SpeechEndedBeforeAsrSessionReady_PreservesUtteranceAndFeedsCapturedAudio()
    {
        using var harness = new TestAssistantHarness();
        var startEntered = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        var startGate = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        harness.Asr.StartSessionEntered = startEntered;
        harness.Asr.StartSessionGate = startGate;
        harness.Asr.ResultText = "早到句末不丢句";

        await harness.Assistant.StartAsync();

        float[] voiced = new float[4000];
        Array.Fill(voiced, 0.25f);
        float[] trailing = new float[800];
        Array.Fill(trailing, 0.35f);
        harness.Vad.EmitSpeechStarted();
        harness.Vad.EmitSpeaking(voiced);
        await startEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));
        harness.Vad.EmitSpeaking(trailing);
        harness.Vad.EmitSpeechEnded(TimeSpan.FromMilliseconds(300));

        // Release ASR session startup strictly after SpeechEnded arrived.
        startGate.TrySetResult(true);

        await harness.WaitForIdleAfterReplyAsync(TimeSpan.FromSeconds(5));
        await harness.Assistant.StopAsync();

        Assert.Contains("UserSpoke:早到句末不丢句", harness.Events);
        Assert.Contains("AssistantReplied:你好，我在。", harness.Events);
        Assert.NotEmpty(harness.Asr.FedChunks);
        Assert.Contains(harness.Asr.FedChunks, static chunk => chunk.Length == 800 && Math.Abs(chunk[0] - 0.35f) < 1e-6f);
    }

    [Fact]
    public async Task RecognitionPipeline_StreamFault_DoesNotDeadlockPublishesOnceAndAllowsNextTurn()
    {
        using var provider = new ControlledAsrService();
        var publisher = new RecordingRecognitionSignalPublisher();
        var pipeline = new RecognitionPipeline(provider, publisher, NullLogger.Instance);
        using var runCts = new CancellationTokenSource();

        provider.ThrowOnReadStreamForSession = "session-1";
        publisher.OnStarted = (turnId, sessionId) =>
        {
            bool attached = pipeline.TryAttachCaptureSession(turnId, sessionId, [], out _, out _, out _);
            Assert.True(attached);
        };

        await pipeline.PrepareAsync(turnId: 1, operationId: 101, runCts.Token);
        RecognitionOutcome faultOutcome = await publisher.WaitForFailureAsync(TimeSpan.FromSeconds(5));
        Assert.Equal(1, faultOutcome.TurnId);
        Assert.Equal(RecognitionOutcomeKind.Failed, faultOutcome.Kind);
        Assert.Equal("stream-failed", faultOutcome.Failure.MessageKey);
        Assert.Equal(1, publisher.FailureCount);
        Assert.Equal(1, provider.CancelCount);

        // Duplicate terminal Finish after stream fault must observe AlreadyPublished and never re-publish.
        RecognitionOutcome duplicate = await pipeline.FinishAsync(1, "session-1", TimeSpan.FromMilliseconds(100), runCts.Token);
        Assert.True(duplicate.AlreadyPublished);
        Assert.Equal(1, publisher.FailureCount);

        // Subsequent turn must succeed normally.
        provider.ThrowOnReadStreamForSession = null;
        provider.FinishText = "第二回合正常";
        await pipeline.PrepareAsync(turnId: 2, operationId: 102, runCts.Token);
        Assert.True(pipeline.TryFeedAudio(2, [0.3f, 0.4f]));
        RecognitionOutcome secondOutcome = await pipeline.FinishAsync(2, "session-2", TimeSpan.FromMilliseconds(120), runCts.Token);
        Assert.Equal(RecognitionOutcomeKind.Completed, secondOutcome.Kind);
        Assert.Equal("第二回合正常", secondOutcome.Text);
        Assert.False(secondOutcome.AlreadyPublished);
    }

    [Fact]
    public async Task RecognitionPipeline_AudioFeedFailure_SurvivesPublishFailureAndServesNextTurn()
    {
        using var provider = new ControlledAsrService();
        var publisher = new RecordingRecognitionSignalPublisher();
        var pipeline = new RecognitionPipeline(provider, publisher, NullLogger.Instance);
        using var runCts = new CancellationTokenSource();

        // Throw on the first session's FeedAudio AND throw when publishing RecognitionFailed.
        provider.ThrowOnFeedForSession = "session-1";
        publisher.ThrowOnFailurePublish = true;
        publisher.OnStarted = (turnId, sessionId) =>
        {
            bool attached = pipeline.TryAttachCaptureSession(turnId, sessionId, [], out _, out _, out _);
            Assert.True(attached);
        };

        // Queue pre-session audio so the per-session feed loop drains and triggers FeedAudio failure.
        Assert.True(pipeline.TryFeedAudio(1, [0.5f, 0.5f]));
        await pipeline.PrepareAsync(turnId: 1, operationId: 201, runCts.Token);
        await provider.WaitForCancelAsync("session-1", TimeSpan.FromSeconds(5));

        // Second turn queued via pre-session audio must still be fed and finish cleanly.
        provider.ThrowOnFeedForSession = null;
        publisher.ThrowOnFailurePublish = false;
        provider.FinishText = "恢复后识别成功";
        Assert.True(pipeline.TryFeedAudio(2, [0.7f, 0.8f]));
        await pipeline.PrepareAsync(turnId: 2, operationId: 202, runCts.Token);
        RecognitionOutcome secondOutcome = await pipeline.FinishAsync(2, "session-2", TimeSpan.FromMilliseconds(80), runCts.Token);

        Assert.Equal(RecognitionOutcomeKind.Completed, secondOutcome.Kind);
        Assert.Equal("恢复后识别成功", secondOutcome.Text);
        Assert.Contains(provider.GetFedAudio("session-2"), static chunk => chunk.Length == 2 && Math.Abs(chunk[0] - 0.7f) < 1e-6f);
    }

    [Fact]
    public async Task RecognitionPipeline_BootstrapAudio_AlwaysPrecedesLiveCaptureAudio()
    {
        using var provider = new ControlledAsrService();
        var publisher = new RecordingRecognitionSignalPublisher();
        var pipeline = new RecognitionPipeline(provider, publisher, NullLogger.Instance);
        using var runCts = new CancellationTokenSource();

        // Enqueue feeder-pending live audio before PrepareAsync starts the provider session.
        Assert.True(pipeline.TryFeedAudio(1, [2.0f]));
        publisher.OnStarted = (turnId, sessionId) =>
        {
            bool attached = pipeline.TryAttachCaptureSession(turnId, sessionId, [[1.0f]], out _, out _, out _);
            Assert.True(attached);
        };

        await pipeline.PrepareAsync(turnId: 1, operationId: 301, runCts.Token);
        Assert.True(pipeline.TryFeedAudio(1, [3.0f]));
        RecognitionOutcome outcome = await pipeline.FinishAsync(1, "session-1", TimeSpan.FromMilliseconds(60), runCts.Token);

        Assert.Equal(RecognitionOutcomeKind.Completed, outcome.Kind);
        float[] flattened = provider.GetFedAudio("session-1").SelectMany(static chunk => chunk).ToArray();
        Assert.Equal([1.0f, 2.0f, 3.0f], flattened);
    }

    [Fact]
    public async Task RecognitionSession_PooledChannelOverflow_ReturnsFalseAndCleansUpSafely()
    {
        using var provider = new ControlledAsrService();
        using var blockFeed = new ManualResetEventSlim(false);
        var firstFeedEntered = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        provider.OnFeedAudio = _ =>
        {
            firstFeedEntered.TrySetResult(true);
            blockFeed.Wait(TimeSpan.FromSeconds(5));
        };

        var session = new RecognitionSession(turnId: 1, operationId: 1);
        Assert.True(session.TryAttach("overflow-1"));
        Assert.True(session.TryActivate(provider, _ => { }));

        // First chunk wakes the single-reader feed task and blocks inside FeedAudio.
        Assert.True(session.TryFeedAudio([0.1f, 0.2f]));
        await firstFeedEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));

        // Fill all 256 bounded channel slots while the reader is blocked.
        for (int i = 0; i < RecognitionSession.ChannelCapacity; i++)
            Assert.True(session.TryFeedAudio([0.3f, 0.4f]));

        // The 257th chunk must fail fast (VBX-CTRL-020 overflow path) and release its rented array.
        Assert.False(session.TryFeedAudio([0.5f, 0.6f]));

        blockFeed.Set();
        await session.BeginCancelAndDrainAsync(TimeSpan.FromSeconds(5));
        session.MarkTerminal();
    }

    [Fact]
    public async Task RecognitionSession_ConcurrentPreviewAndFinish_EnforcesEo20NoPreviewAfterFinishGate()
    {
        // Acceptance gate §6.3 #8: Under concurrent TryPublishPreview vs BeginFinishAndDrainAsync,
        // once BeginFinish closes the preview gate under _previewLock, zero UserSpeaking previews
        // may be enqueued after UserSpoke.
        var stateStore = new TurnStateStore();
        Assert.True(TurnStateMachine.TryStartListening(stateStore.Snapshot, 1, TurnAuthorizationStatus.NotRequired, out TurnState listening));
        stateStore.Publish(listening);

        await using var events = new AssistantEventPublisher(this, stateStore, NullLogger.Instance, startWorker: true);
        var observed = new List<string>();
        events.UserSpeaking += (_, args) =>
        {
            lock (observed)
                observed.Add($"Speaking:{args.Text}");
        };
        events.UserSpoke += (_, args) =>
        {
            lock (observed)
                observed.Add($"Spoke:{args.Text}");
        };

        using var provider = new ControlledAsrService();
        var session = new RecognitionSession(turnId: 1, operationId: 1);
        Assert.True(session.TryAttach("eo20-session"));
        Assert.True(session.TryActivate(provider, _ => { }));
        session.OpenPreview(events);

        using var stopSpam = new CancellationTokenSource();
        Task previewSpammer = Task.Run(() =>
        {
            int seq = 0;
            while (!stopSpam.IsCancellationRequested)
                session.TryPublishPreview(new AsrResult { Text = $"预览{++seq}" }, events);
        });

        await Task.Delay(10);
        await session.BeginFinishAndDrainAsync(provider, _ => { }, TimeSpan.FromSeconds(5), CancellationToken.None);
        // Simulate control-plane publishing UserSpoke right after Finish returns.
        events.PublishUserSpoke(new UserSpokeEventArgs { Text = "最终文本", SpeechDuration = TimeSpan.FromMilliseconds(200) });
        await Task.Delay(15);
        stopSpam.Cancel();
        await previewSpammer;
        await events.DrainAsync();
        session.MarkTerminal();

        lock (observed)
        {
            int spokeIndex = observed.FindIndex(static e => e.StartsWith("Spoke:", StringComparison.Ordinal));
            Assert.True(spokeIndex >= 0);
            Assert.DoesNotContain(observed.Skip(spokeIndex + 1), static e => e.StartsWith("Speaking:", StringComparison.Ordinal));
        }
    }

    private sealed class ControlledAsrService : IStreamASRService
    {
        private readonly object _lock = new();
        private readonly Dictionary<string, List<float[]>> _fedBySession = new(StringComparer.Ordinal);
        private readonly Dictionary<string, TaskCompletionSource<bool>> _cancelWaiters = new(StringComparer.Ordinal);
        private readonly HashSet<string> _cancelledSessions = new(StringComparer.Ordinal);
        private int _nextSession;
        private int _cancelCount;

        public string FinishText { get; set; } = "识别成功";
        public string? ThrowOnReadStreamForSession { get; set; }
        public string? ThrowOnFeedForSession { get; set; }
        public Action<string>? OnFeedAudio { get; set; }
        public int CancelCount => Volatile.Read(ref _cancelCount);

        public Task<SessionInfo> StartSessionAsync(CancellationToken ct = default)
        {
            ct.ThrowIfCancellationRequested();
            string id = $"session-{Interlocked.Increment(ref _nextSession)}";
            return Task.FromResult(new SessionInfo(id));
        }

        public void FeedAudio(string sessionId, ReadOnlySpan<float> audioData)
        {
            if (StringComparer.Ordinal.Equals(sessionId, ThrowOnFeedForSession))
                throw new InvalidOperationException("Simulated audio feed failure.");

            OnFeedAudio?.Invoke(sessionId);

            lock (_lock)
            {
                if (!_fedBySession.TryGetValue(sessionId, out List<float[]>? list))
                {
                    list = [];
                    _fedBySession.Add(sessionId, list);
                }

                list.Add(audioData.ToArray());
            }
        }

        public async IAsyncEnumerable<AsrResult> GetStreamResultAsync(string sessionId, [EnumeratorCancellation] CancellationToken ct = default)
        {
            await Task.Yield();
            if (StringComparer.Ordinal.Equals(sessionId, ThrowOnReadStreamForSession))
                throw new InvalidOperationException("Simulated ASR stream failure.");

            yield return new AsrResult { Text = "预览" };
        }

        public Task<AsrResult?> FinishSessionAsync(string sessionId, CancellationToken ct = default)
        {
            ct.ThrowIfCancellationRequested();
            return Task.FromResult<AsrResult?>(new AsrResult { Text = FinishText });
        }

        public Task CancelSessionAsync(string sessionId, CancellationToken ct = default)
        {
            Interlocked.Increment(ref _cancelCount);
            TaskCompletionSource<bool>? waiter = null;
            lock (_lock)
            {
                _cancelledSessions.Add(sessionId);
                _cancelWaiters.Remove(sessionId, out waiter);
            }

            waiter?.TrySetResult(true);
            return Task.CompletedTask;
        }

        public Task WaitForCancelAsync(string sessionId, TimeSpan timeout)
        {
            Task waitTask;
            lock (_lock)
            {
                if (_cancelledSessions.Contains(sessionId))
                    return Task.CompletedTask;

                if (!_cancelWaiters.TryGetValue(sessionId, out TaskCompletionSource<bool>? waiter))
                {
                    waiter = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
                    _cancelWaiters.Add(sessionId, waiter);
                }

                waitTask = waiter.Task;
            }

            return waitTask.WaitAsync(timeout);
        }

        public IReadOnlyList<float[]> GetFedAudio(string sessionId)
        {
            lock (_lock)
                return _fedBySession.TryGetValue(sessionId, out List<float[]>? list) ? list.ToArray() : [];
        }

        public void Dispose() { }
    }

    private sealed class RecordingRecognitionSignalPublisher : IRecognitionSignalPublisher
    {
        private readonly TaskCompletionSource<RecognitionOutcome> _firstFailure = new(TaskCreationOptions.RunContinuationsAsynchronously);
        private int _failureCount;

        public Action<long, string>? OnStarted { get; set; }
        public bool ThrowOnFailurePublish { get; set; }
        public int FailureCount => Volatile.Read(ref _failureCount);

        public ValueTask<bool> PublishRecognitionStartedAsync(long turnId, long operationId, string sessionId, CancellationToken cancellationToken)
        {
            OnStarted?.Invoke(turnId, sessionId);
            return ValueTask.FromResult(true);
        }

        public ValueTask PublishRecognitionFailedAsync(RecognitionOutcome outcome, CancellationToken cancellationToken)
        {
            Interlocked.Increment(ref _failureCount);
            _firstFailure.TrySetResult(outcome);
            if (ThrowOnFailurePublish)
                throw new InvalidOperationException("Simulated control ingress rejection.");
            return ValueTask.CompletedTask;
        }

        public Task<RecognitionOutcome> WaitForFailureAsync(TimeSpan timeout) => _firstFailure.Task.WaitAsync(timeout);
    }
}
