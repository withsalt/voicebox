using Microsoft.Extensions.Logging.Abstractions;
using System.Runtime.CompilerServices;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Kernel;
using VoiceBox.Assistant.Kernel.Models;
using VoiceBox.Assistant.Modules.Recognition.Controllers;
using VoiceBox.Assistant.Modules.Recognition.Models;
using VoiceBox.Assistant.Modules.TurnBoundary.Controllers;
using VoiceBox.Assistant.Runtime.Control;
using VoiceBox.Assistant.Runtime.Control.Contracts;
using VoiceBox.Assistant.Runtime.Control.Models;
using VoiceBox.Assistant.Runtime.Control.State;
using VoiceBox.Assistant.Runtime.Lifecycle;
using VoiceBox.Assistant.Runtime.Lifecycle.Controllers;
using VoiceBox.Assistant.Runtime.Publications.Dispatching;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Core.Services.ASRService;
using VoiceBox.Core.Services.ASRService.Models;
using VoiceBox.Core.Services.VadService.Models;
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
            bool accepted = pipeline.TryAcceptStartedSession(turnId, sessionId, out _, out _);
            Assert.True(accepted);
        };

        RecognitionSession? first = pipeline.OpenSession(turnId: 1, operationId: 101, runCts.Token, initialAudio: null, out bool overflow1);
        Assert.NotNull(first);
        Assert.False(overflow1);
        await pipeline.StartProviderSessionAsync(first, runCts.Token);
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
        RecognitionSession? second = pipeline.OpenSession(turnId: 2, operationId: 102, runCts.Token, initialAudio: null, out bool overflow2);
        Assert.NotNull(second);
        Assert.False(overflow2);
        await pipeline.StartProviderSessionAsync(second, runCts.Token);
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
            bool accepted = pipeline.TryAcceptStartedSession(turnId, sessionId, out _, out _);
            Assert.True(accepted);
        };

        // Enqueue audio into the synchronously opened session before provider start so the feed loop triggers FeedAudio failure.
        RecognitionSession? first = pipeline.OpenSession(turnId: 1, operationId: 201, runCts.Token, initialAudio: null, out _);
        Assert.NotNull(first);
        Assert.True(pipeline.TryFeedAudio(1, [0.5f, 0.5f]));
        await pipeline.StartProviderSessionAsync(first, runCts.Token);
        await provider.WaitForCancelAsync("session-1", TimeSpan.FromSeconds(5));

        // Second turn queued via synchronous session open must still be fed and finish cleanly.
        provider.ThrowOnFeedForSession = null;
        publisher.ThrowOnFailurePublish = false;
        provider.FinishText = "恢复后识别成功";
        RecognitionSession? second = pipeline.OpenSession(turnId: 2, operationId: 202, runCts.Token, initialAudio: null, out _);
        Assert.NotNull(second);
        Assert.True(pipeline.TryFeedAudio(2, [0.7f, 0.8f]));
        await pipeline.StartProviderSessionAsync(second, runCts.Token);
        RecognitionOutcome secondOutcome = await pipeline.FinishAsync(2, "session-2", TimeSpan.FromMilliseconds(80), runCts.Token);

        Assert.Equal(RecognitionOutcomeKind.Completed, secondOutcome.Kind);
        Assert.Equal("恢复后识别成功", secondOutcome.Text);
        Assert.Contains(provider.GetFedAudio("session-2"), static chunk => chunk.Length == 2 && Math.Abs(chunk[0] - 0.7f) < 1e-6f);
    }

    [Fact]
    public async Task RecognitionPipeline_InitialAndLiveAudio_FlowInSingleChannelFifoOrder()
    {
        using var provider = new ControlledAsrService();
        var publisher = new RecordingRecognitionSignalPublisher();
        var pipeline = new RecognitionPipeline(provider, publisher, NullLogger.Instance);
        using var runCts = new CancellationTokenSource();

        // Synchronously open session with initial pre-roll audio, then feed pre-start live audio directly into the same channel.
        RecognitionSession? session = pipeline.OpenSession(turnId: 1, operationId: 301, runCts.Token, initialAudio: [[1.0f]], out bool overflow);
        Assert.NotNull(session);
        Assert.False(overflow);
        Assert.True(pipeline.TryFeedAudio(1, [2.0f]));

        publisher.OnStarted = (turnId, sessionId) =>
        {
            bool accepted = pipeline.TryAcceptStartedSession(turnId, sessionId, out _, out _);
            Assert.True(accepted);
        };

        await pipeline.StartProviderSessionAsync(session, runCts.Token);
        Assert.True(pipeline.TryFeedAudio(1, [3.0f]));
        RecognitionOutcome outcome = await pipeline.FinishAsync(1, "session-1", TimeSpan.FromMilliseconds(60), runCts.Token);

        Assert.Equal(RecognitionOutcomeKind.Completed, outcome.Kind);
        float[] flattened = provider.GetFedAudio("session-1").SelectMany(static chunk => chunk).ToArray();
        Assert.Equal([1.0f, 2.0f, 3.0f], flattened);
    }

    [Fact]
    public void RecognitionPipeline_InitialAudioOverflow_FailsFastAndReportsCapacityOverflow()
    {
        using var provider = new ControlledAsrService();
        var publisher = new RecordingRecognitionSignalPublisher();
        var pipeline = new RecognitionPipeline(provider, publisher, NullLogger.Instance);

        List<float[]> oversized = Enumerable.Range(0, RecognitionSession.ChannelCapacity + 1).Select(_ => new[] { 0.1f }).ToList();
        RecognitionSession? session = pipeline.OpenSession(turnId: 1, operationId: 401, CancellationToken.None, oversized, out bool capacityOverflow);

        Assert.Null(session);
        Assert.True(capacityOverflow);
        Assert.Null(pipeline.GetActiveSession(1));
    }

    [Fact]
    public async Task ListeningWithCandidateThreshold_FlushesCandidateAudioIntoSingleChannelInOrder()
    {
        using var harness = new TestAssistantHarness(options =>
        {
            options.Listening.MinDurationMs = 100;
            options.Listening.MinRms = 0.05f;
        });
        harness.Asr.ResultText = "候选合并无损";

        await harness.Assistant.StartAsync();

        float[] chunk1 = new float[800];
        Array.Fill(chunk1, 0.2f);
        float[] chunk2 = new float[1000];
        Array.Fill(chunk2, 0.4f);
        float[] chunk3 = new float[600];
        Array.Fill(chunk3, 0.6f);

        harness.Vad.EmitSpeechStarted();
        harness.Vad.EmitSpeaking(chunk1);
        harness.Vad.EmitSpeaking(chunk2);
        harness.Vad.EmitSpeaking(chunk3);
        harness.Vad.EmitSpeechEnded(TimeSpan.FromMilliseconds(150));

        await harness.WaitForIdleAfterReplyAsync(TimeSpan.FromSeconds(5));
        await harness.Assistant.StopAsync();

        Assert.Contains("UserSpoke:候选合并无损", harness.Events);
        float[] firstSamples = harness.Asr.FedChunks.Select(static c => c[0]).ToArray();
        Assert.Equal([0.2f, 0.4f, 0.6f], firstSamples);
    }

    [Fact]
    public async Task SpeechBoundaryIngress_DirectSessionFeeding_BypassesMailboxPreservesOrderAndIsolatesUtterances()
    {
        using var mailbox = new ControlMailbox();
        var stateStore = new TurnStateStore();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        using var lifecycle = new AssistantLifecycle(tasks, NullLogger.Instance);
        var speakerGate = new VadSpeakerGate(speaker: null, mailbox, tasks, lifecycle, timeline: null, NullLogger.Instance);
        var listeningOptions = new VoiceAssistantListeningOptions
        {
            MinDurationMs = 0,
            MinRms = 0,
        };
        var ingress = new SpeechBoundaryIngress(mailbox, stateStore, listeningOptions, nearEnd: null, speakerGate);

        using var provider = new ControlledAsrService();
        var session1 = new RecognitionSession(turnId: 1, operationId: 1);
        Assert.True(session1.TryAttach("direct-1"));

        // Utterance 1 starts; chunk [1.0f] arrives before control plane attaches the direct session.
        ingress.OnSpeechStarted(this, EventArgs.Empty);
        ingress.OnSpeaking(this, new VADEventArgs([1.0f], VADEventDataType.Chunk));

        // Drain the two critical messages (SpeechStarted + SpeechAudioAvailable) produced pre-attach.
        Assert.True(mailbox.TryReadCriticalForTest(out ControlMessage startMsg1));
        Assert.Equal(ControlMessageKind.SpeechStarted, startMsg1.Kind);
        Assert.True(mailbox.TryReadCriticalForTest(out ControlMessage audioAvailMsg));
        Assert.Equal(ControlMessageKind.SpeechAudioAvailable, audioAvailMsg.Kind);
        Assert.False(mailbox.TryReadCriticalForTest(out _));

        // Attach direct session: must flush [1.0f] and route subsequent [2.0f] directly with ZERO mailbox messages!
        Assert.True(ingress.AttachDirectSession(session1, startMsg1.Value, startMsg1.OperationId));
        ingress.OnSpeaking(this, new VADEventArgs([2.0f], VADEventDataType.Chunk));
        Assert.False(mailbox.TryReadCriticalForTest(out _));

        // Utterance 1 ends and Utterance 2 immediately starts with [9.0f] — must NEVER bleed into session1!
        ingress.OnSpeechEnded(this, new VADEventArgs([], VADEventDataType.End, TimeSpan.FromMilliseconds(100)));
        ingress.OnSpeechStarted(this, EventArgs.Empty);
        ingress.OnSpeaking(this, new VADEventArgs([9.0f], VADEventDataType.Chunk));

        await session1.BeginFinishAndDrainAsync(provider, TimeSpan.FromSeconds(5), CancellationToken.None);
        session1.MarkTerminal();

        // Attaching an already-closing session must be a safe no-op and never swallow Utterance 2's frames.
        Assert.True(ingress.AttachDirectSession(session1, startMsg1.Value, startMsg1.OperationId + 1));

        float[] fedToSession1 = provider.GetFedAudio("direct-1").SelectMany(static c => c).ToArray();
        Assert.Equal([1.0f, 2.0f], fedToSession1);
    }

    [Fact]
    public async Task SpeechBoundaryIngress_PendingListeningProjection_SettlesAcrossConcurrentConsumerBackToBackAndClosedMailbox()
    {
        using var mailbox = new ControlMailbox();
        var stateStore = new TurnStateStore();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        using var lifecycle = new AssistantLifecycle(tasks, NullLogger.Instance);
        var speakerGate = new VadSpeakerGate(speaker: null, mailbox, tasks, lifecycle, timeline: null, NullLogger.Instance);
        var listeningOptions = new VoiceAssistantListeningOptions
        {
            MinDurationMs = 0,
            MinRms = 0,
        };
        var ingress = new SpeechBoundaryIngress(mailbox, stateStore, listeningOptions, nearEnd: null, speakerGate);

        // 1. Concurrent immediate consumer must never leave HasPendingListeningProjection stuck true (BUG-014).
        int settledCount = 0;
        using var batchSettled = new SemaphoreSlim(0);
        mailbox.Bind(new DelegateMailboxHandler(msg =>
        {
            if (msg.Kind == ControlMessageKind.SpeechStarted)
            {
                ingress.SettlePendingSpeechStart(msg.OperationId);
                Interlocked.Increment(ref settledCount);
                batchSettled.Release();
            }
            return new ControlVerdict(Accepted: true, StateChanged: false);
        }));
        mailbox.EnsureStarted();

        // Pace within ControlMailbox critical-lane capacity so every enqueue races directly with immediate consumer settlement.
        for (int i = 0; i < 200; i++)
        {
            ingress.OnSpeechStarted(this, EventArgs.Empty);
            await batchSettled.WaitAsync(TimeSpan.FromSeconds(5));
            Assert.False(ingress.HasPendingListeningProjection);
        }

        Assert.Equal(200, Volatile.Read(ref settledCount));
        Assert.False(ingress.HasPendingListeningProjection);

        mailbox.RequestStop();
        mailbox.WaitForCompletion();

        // 2. Back-to-back utterances in one admission epoch settle individually by utteranceId (fresh mailbox without consumer).
        using var manualMailbox = new ControlMailbox();
        var manualIngress = new SpeechBoundaryIngress(manualMailbox, stateStore, listeningOptions, nearEnd: null, speakerGate);
        manualIngress.OnSpeechStarted(this, EventArgs.Empty);
        manualIngress.OnSpeechStarted(this, EventArgs.Empty);
        Assert.True(manualMailbox.TryReadCriticalForTest(out ControlMessage first));
        Assert.True(manualMailbox.TryReadCriticalForTest(out ControlMessage second));
        Assert.True(manualIngress.HasPendingListeningProjection);
        manualIngress.SettlePendingSpeechStart(first.OperationId);
        Assert.True(manualIngress.HasPendingListeningProjection);
        manualIngress.SettlePendingSpeechStart(second.OperationId);
        Assert.False(manualIngress.HasPendingListeningProjection);

        // 3. ResetAfterWakeupInterrupt clears any pending projection immediately.
        manualIngress.OnSpeechStarted(this, EventArgs.Empty);
        Assert.True(manualIngress.HasPendingListeningProjection);
        manualIngress.ResetAfterWakeupInterrupt();
        Assert.False(manualIngress.HasPendingListeningProjection);

        // 4. Closed mailbox (TryEnqueueCritical returns false) must not leave projection stuck true.
        manualMailbox.Dispose();
        manualIngress.OnSpeechStarted(this, EventArgs.Empty);
        Assert.False(manualIngress.HasPendingListeningProjection);
    }

    [Fact]
    public async Task RecognitionPipeline_FinishSessionUnrequestedTimeout_ReportsFailedWhileRequestedCancelReportsCancelled()
    {
        using var provider = new ControlledAsrService();
        var publisher = new RecordingRecognitionSignalPublisher();
        var pipeline = new RecognitionPipeline(provider, publisher, NullLogger.Instance);
        publisher.OnStarted = (turnId, sessionId) => Assert.True(pipeline.TryAcceptStartedSession(turnId, sessionId, out _, out _));

        // 1. Provider throws TaskCanceledException (e.g. HTTP timeout) while caller token is NOT cancelled -> Failed (BUG-016).
        provider.ThrowOnFinishForSession = "session-1";
        provider.FinishExceptionFactory = static () => new TaskCanceledException("Simulated ASR HTTP timeout.");
        RecognitionSession? first = pipeline.OpenSession(turnId: 1, operationId: 901, CancellationToken.None, initialAudio: null, out _);
        Assert.NotNull(first);
        await pipeline.StartProviderSessionAsync(first, CancellationToken.None);

        RecognitionOutcome timeoutOutcome = await pipeline.FinishAsync(1, "session-1", TimeSpan.FromMilliseconds(150), CancellationToken.None);
        Assert.Equal(RecognitionOutcomeKind.Failed, timeoutOutcome.Kind);
        Assert.Equal("VBX-CTRL-013", timeoutOutcome.Failure.Code);
        Assert.Equal("session-failed", timeoutOutcome.Failure.MessageKey);

        // 2. Caller token IS cancelled -> Cancelled.
        using var cancelCts = new CancellationTokenSource();
        provider.ThrowOnFinishForSession = null;
        RecognitionSession? second = pipeline.OpenSession(turnId: 2, operationId: 902, cancelCts.Token, initialAudio: null, out _);
        Assert.NotNull(second);
        await pipeline.StartProviderSessionAsync(second, cancelCts.Token);
        cancelCts.Cancel();

        RecognitionOutcome cancelledOutcome = await pipeline.FinishAsync(2, "session-2", TimeSpan.FromMilliseconds(150), cancelCts.Token);
        Assert.Equal(RecognitionOutcomeKind.Cancelled, cancelledOutcome.Kind);
        Assert.Equal("VBX-CTRL-012", cancelledOutcome.Failure.Code);
    }

    [Fact]
    public async Task RecognitionPipeline_AbandonBeforeStartProvider_SkipsProviderStartRpc()
    {
        using var provider = new ControlledAsrService();
        var publisher = new RecordingRecognitionSignalPublisher();
        var pipeline = new RecognitionPipeline(provider, publisher, NullLogger.Instance);

        RecognitionSession? session = pipeline.OpenSession(turnId: 1, operationId: 501, CancellationToken.None, initialAudio: [[0.5f]], out _);
        Assert.NotNull(session);
        Assert.Null(pipeline.AbandonTurn(1));

        await pipeline.StartProviderSessionAsync(session, CancellationToken.None);

        Assert.Equal(0, provider.StartCount);
        Assert.True(session.IsTerminal);
    }

    [Fact]
    public void RecognitionPipeline_OpenSession_DuplicateTurnId_ThrowsInvalidOperationException()
    {
        using var provider = new ControlledAsrService();
        var publisher = new RecordingRecognitionSignalPublisher();
        var pipeline = new RecognitionPipeline(provider, publisher, NullLogger.Instance);

        RecognitionSession? first = pipeline.OpenSession(turnId: 7, operationId: 601, CancellationToken.None, initialAudio: null, out _);
        Assert.NotNull(first);

        Assert.Throws<InvalidOperationException>(() => pipeline.OpenSession(turnId: 7, operationId: 602, CancellationToken.None, initialAudio: [[0.1f]], out _));
        _ = pipeline.AbandonTurn(7);
        first.MarkTerminal();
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
        Assert.True(session.TryStartFeeding(provider));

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
        Assert.True(session.TryStartFeeding(provider));
        session.OpenPreview(events);

        using var stopSpam = new CancellationTokenSource();
        Task previewSpammer = Task.Run(() =>
        {
            int seq = 0;
            while (!stopSpam.IsCancellationRequested)
                session.TryPublishPreview(new AsrResult { Text = $"预览{++seq}" }, events);
        });

        await Task.Delay(10);
        await session.BeginFinishAndDrainAsync(provider, TimeSpan.FromSeconds(5), CancellationToken.None);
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
        public string? ThrowOnFinishForSession { get; set; }
        public Func<Exception>? FinishExceptionFactory { get; set; }
        public Action<string>? OnFeedAudio { get; set; }
        public int StartCount => Volatile.Read(ref _nextSession);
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
            if (StringComparer.Ordinal.Equals(sessionId, ThrowOnFinishForSession))
                throw FinishExceptionFactory?.Invoke() ?? new InvalidOperationException("Simulated ASR finish failure.");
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

    private sealed class DelegateMailboxHandler(Func<ControlMessage, ControlVerdict> onMessage) : IControlMailboxHandler
    {
        public ControlVerdict HandleMessage(ControlMessage message) => onMessage(message);

        public void HandleTerminalFault(Kernel.Signals.AssistantFailure failure) { }
    }
}
