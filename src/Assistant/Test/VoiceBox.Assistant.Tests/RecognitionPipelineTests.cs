using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Capabilities.Recognition.Controllers;
using VoiceBox.Assistant.Capabilities.Recognition.Models;
using VoiceBox.Assistant.CoreDomain.Contracts;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.AsrService.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class RecognitionPipelineTests
{
    [Fact]
    public async Task RecognitionPipeline_StreamFault_DoesNotDeadlockPublishesOnceAndAllowsNextTurn()
    {
        // Arrange (migrated from RecognitionPipelineConcurrencyTests)
        using var provider = new ControlledAsrService { ThrowOnReadStreamForSession = "session-1" };
        var observer = new RecordingRecognitionObserver();
        var track = new AudioTrack(16000 * 10);
        var pipeline = new RecognitionPipeline(TestContextFactory.CreateAssistantContext(), provider, observer, track, logger: NullLogger.Instance);
        using var runCts = new CancellationTokenSource();
        observer.OnStarted = (turnId, sessionId) => Assert.True(pipeline.TryAcceptStartedSession(turnId, sessionId, out _, out _));

        // Act 1: Stream fault publishes failure once and cancels provider without deadlock.
        RecognitionSession? first = pipeline.OpenSession(turnId: 1, operationId: 101, runCts.Token, AudioSegment.Empty, 0, out bool overflow1);
        Assert.NotNull(first);
        Assert.False(overflow1);
        await pipeline.StartProviderSessionAsync(first, runCts.Token);
        RecognitionOutcome faultOutcome = await observer.WaitForFailureAsync(TimeSpan.FromSeconds(5));

        Assert.Equal(1, faultOutcome.TurnId);
        Assert.Equal(RecognitionOutcomeKind.Failed, faultOutcome.Kind);
        Assert.Equal("stream-failed", faultOutcome.Failure.MessageKey);
        Assert.Equal(1, observer.FailureCount);
        Assert.Equal(1, provider.CancelCount);

        RecognitionOutcome duplicate = await pipeline.FinishAsync(1, "session-1", TimeSpan.FromMilliseconds(100), runCts.Token);
        Assert.True(duplicate.AlreadyPublished);
        Assert.Equal(1, observer.FailureCount);

        // Act 2: Subsequent turn succeeds normally.
        provider.ThrowOnReadStreamForSession = null;
        provider.FinishText = "第二回合正常";
        RecognitionSession? second = pipeline.OpenSession(turnId: 2, operationId: 102, runCts.Token, AudioSegment.Empty, 0, out bool overflow2);
        Assert.NotNull(second);
        Assert.False(overflow2);
        await pipeline.StartProviderSessionAsync(second, runCts.Token);
        var seg = new AudioSegment(1, 0, 2);
        track.Write([0.3f, 0.4f], in seg);
        Assert.True(((IAudioSegmentSink)second).TryWriteSegment(in seg));
        RecognitionOutcome secondOutcome = await pipeline.FinishAsync(2, "session-2", TimeSpan.FromMilliseconds(120), runCts.Token);

        // Assert
        Assert.Equal(RecognitionOutcomeKind.Completed, secondOutcome.Kind);
        Assert.Equal("第二回合正常", secondOutcome.Text);
        Assert.False(secondOutcome.AlreadyPublished);
    }

    [Fact]
    public async Task RecognitionPipeline_AudioFeedFailure_SurvivesPublishFailureAndServesNextTurn()
    {
        using var provider = new ControlledAsrService { ThrowOnFeedForSession = "session-1" };
        var observer = new RecordingRecognitionObserver { ThrowOnFailurePublish = true };
        var track = new AudioTrack(16000 * 10);
        var pipeline = new RecognitionPipeline(TestContextFactory.CreateAssistantContext(), provider, observer, track, logger: NullLogger.Instance);
        using var runCts = new CancellationTokenSource();
        observer.OnStarted = (turnId, sessionId) => Assert.True(pipeline.TryAcceptStartedSession(turnId, sessionId, out _, out _));

        RecognitionSession? first = pipeline.OpenSession(turnId: 1, operationId: 201, runCts.Token, AudioSegment.Empty, 0, out _);
        Assert.NotNull(first);
        var seg1 = new AudioSegment(1, 0, 2);
        track.Write([0.5f, 0.5f], in seg1);
        Assert.True(pipeline.TryAdvanceAudio(1, in seg1));
        await pipeline.StartProviderSessionAsync(first, runCts.Token);
        await provider.WaitForCancelAsync("session-1", TimeSpan.FromSeconds(5));

        provider.ThrowOnFeedForSession = null;
        observer.ThrowOnFailurePublish = false;
        provider.FinishText = "恢复后识别成功";
        RecognitionSession? second = pipeline.OpenSession(turnId: 2, operationId: 202, runCts.Token, AudioSegment.Empty, 0, out _);
        Assert.NotNull(second);
        var seg2 = new AudioSegment(1, 2, 4);
        track.Write([0.7f, 0.8f], in seg2);
        Assert.True(pipeline.TryAdvanceAudio(2, in seg2));
        await pipeline.StartProviderSessionAsync(second, runCts.Token);
        RecognitionOutcome secondOutcome = await pipeline.FinishAsync(2, "session-2", TimeSpan.FromMilliseconds(80), runCts.Token);

        Assert.Equal(RecognitionOutcomeKind.Completed, secondOutcome.Kind);
        Assert.Equal("恢复后识别成功", secondOutcome.Text);
        Assert.Contains(provider.GetFedAudio("session-2"), static chunk => chunk.Length == 2 && Math.Abs(chunk[0] - 0.7f) < 1e-6f);
    }

    [Fact]
    public async Task RecognitionPipeline_InitialAndLiveAudio_FlowInSingleChannelFifoOrderAndCaptureSnapshot()
    {
        using var provider = new ControlledAsrService();
        var observer = new RecordingRecognitionObserver();
        var track = new AudioTrack(16000 * 10);
        var pipeline = new RecognitionPipeline(TestContextFactory.CreateAssistantContext(), provider, observer, track, captureAudio: true, NullLogger.Instance);
        using var runCts = new CancellationTokenSource();
        observer.OnStarted = (turnId, sessionId) => Assert.True(pipeline.TryAcceptStartedSession(turnId, sessionId, out _, out _));

        var seg1 = new AudioSegment(1, 0, 1);
        var seg2 = new AudioSegment(1, 1, 2);
        var seg3 = new AudioSegment(1, 2, 3);
        track.Write([1.0f], in seg1);
        track.Write([2.0f], in seg2);

        RecognitionSession? session = pipeline.OpenSession(turnId: 1, operationId: 301, runCts.Token, seg1, 0, out bool overflow);
        Assert.NotNull(session);
        Assert.False(overflow);
        Assert.True(pipeline.TryAdvanceAudio(1, in seg2));

        await pipeline.StartProviderSessionAsync(session, runCts.Token);
        track.Write([3.0f], in seg3);
        Assert.True(pipeline.TryAdvanceAudio(1, in seg3));
        RecognitionOutcome outcome = await pipeline.FinishAsync(1, "session-1", TimeSpan.FromMilliseconds(60), runCts.Token);

        Assert.Equal(RecognitionOutcomeKind.Completed, outcome.Kind);
        Assert.Equal([1.0f, 2.0f, 3.0f], provider.GetAllSamples("session-1"));
        float[]? snapshot = observer.GetSnapshot(1);
        Assert.NotNull(snapshot);
        Assert.Equal([1.0f, 2.0f, 3.0f], snapshot);
    }

    [Fact]
    public void RecognitionPipeline_InitialAudioSampleLimitOverflow_FailsFastAndReportsCapacityOverflow()
    {
        using var provider = new ControlledAsrService();
        var observer = new RecordingRecognitionObserver();
        var track = new AudioTrack(16000 * 10);
        var pipeline = new RecognitionPipeline(TestContextFactory.CreateAssistantContext(), provider, observer, track, logger: NullLogger.Instance);

        var oversized = new AudioSegment(1, 0, RecognitionSession.MaxInitialAudioSamples + 1L);
        RecognitionSession? session = pipeline.OpenSession(turnId: 1, operationId: 401, CancellationToken.None, oversized, 0, out bool capacityOverflow);

        Assert.Null(session);
        Assert.True(capacityOverflow);
        Assert.Null(pipeline.GetActiveSession(1));
    }

    [Theory]
    [InlineData(255)]
    [InlineData(256)]
    [InlineData(257)]
    [InlineData(320)]
    public async Task RecognitionPipeline_InitialAudioManyChunks_PreservesExactSequenceBeforeLiveChannel(int chunkCount)
    {
        using var provider = new ControlledAsrService();
        var observer = new RecordingRecognitionObserver();
        var track = new AudioTrack(16000 * 10);
        var pipeline = new RecognitionPipeline(TestContextFactory.CreateAssistantContext(), provider, observer, track, logger: NullLogger.Instance);
        using var runCts = new CancellationTokenSource();
        observer.OnStarted = (turnId, sessionId) => Assert.True(pipeline.TryAcceptStartedSession(turnId, sessionId, out _, out _));

        float[] initialSamples = Enumerable.Range(1, chunkCount).Select(static i => (float)i).ToArray();
        var initialSeg = new AudioSegment(1, 0, chunkCount);
        track.Write(initialSamples, in initialSeg);
        RecognitionSession? session = pipeline.OpenSession(turnId: 1, operationId: 410 + chunkCount, runCts.Token, initialSeg, 0, out bool overflow);
        Assert.NotNull(session);
        Assert.False(overflow);

        var live1 = new AudioSegment(1, chunkCount, chunkCount + 1);
        track.Write([10_000f], in live1);
        Assert.True(pipeline.TryAdvanceAudio(1, in live1));
        await pipeline.StartProviderSessionAsync(session, runCts.Token);
        var live2 = new AudioSegment(1, chunkCount + 1, chunkCount + 2);
        track.Write([20_000f], in live2);
        Assert.True(pipeline.TryAdvanceAudio(1, in live2));
        RecognitionOutcome outcome = await pipeline.FinishAsync(1, "session-1", TimeSpan.FromMilliseconds(100), runCts.Token);

        Assert.Equal(RecognitionOutcomeKind.Completed, outcome.Kind);
        float[] expected = Enumerable.Range(1, chunkCount).Select(static i => (float)i).Concat([10_000f, 20_000f]).ToArray();
        Assert.Equal(expected, provider.GetAllSamples("session-1"));
    }

    [Fact]
    public async Task RecognitionPipeline_SamePcmDifferentInitialChunking_ProducesIdenticalSampleSequence()
    {
        float[] pcm = Enumerable.Range(0, 1024).Select(static i => (i + 1) * 0.001f).ToArray();
        Assert.Equal(pcm, await FeedSplitAsync(chunkSize: 2));
        Assert.Equal(pcm, await FeedSplitAsync(chunkSize: 256));

        async Task<float[]> FeedSplitAsync(int chunkSize)
        {
            using var provider = new ControlledAsrService();
            var observer = new RecordingRecognitionObserver();
            var track = new AudioTrack(16000 * 10);
            var pipeline = new RecognitionPipeline(TestContextFactory.CreateAssistantContext(), provider, observer, track, logger: NullLogger.Instance);
            observer.OnStarted = (turnId, sessionId) => Assert.True(pipeline.TryAcceptStartedSession(turnId, sessionId, out _, out _));

            for (int offset = 0; offset < pcm.Length; offset += chunkSize)
            {
                int len = Math.Min(chunkSize, pcm.Length - offset);
                var seg = new AudioSegment(1, offset, offset + len);
                track.Write(pcm.AsSpan(offset, len), in seg);
            }

            RecognitionSession? session = pipeline.OpenSession(1, 450, CancellationToken.None, new AudioSegment(1, 0, pcm.Length), 0, out bool overflow);
            Assert.NotNull(session);
            Assert.False(overflow);
            await pipeline.StartProviderSessionAsync(session, CancellationToken.None);
            RecognitionOutcome outcome = await pipeline.FinishAsync(1, "session-1", TimeSpan.FromMilliseconds(64), CancellationToken.None);
            Assert.Equal(RecognitionOutcomeKind.Completed, outcome.Kind);
            return provider.GetAllSamples("session-1");
        }
    }

    [Fact]
    public async Task RecognitionSession_ClearPendingAudioDuringInitialDrain_AbortsRemainingInitialChunks()
    {
        using var provider = new ControlledAsrService();
        using var allowFirstChunkFinish = new ManualResetEventSlim(false);
        var firstChunkEntered = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        int feedCalls = 0;
        provider.OnFeedAudio = _ =>
        {
            if (Interlocked.Increment(ref feedCalls) == 1)
            {
                firstChunkEntered.TrySetResult(true);
                allowFirstChunkFinish.Wait(TimeSpan.FromSeconds(5));
            }
        };

        var track = new AudioTrack(16000 * 5);
        float[] initialPcm = new float[8192];
        Array.Fill(initialPcm, 1f, 0, 4096);
        Array.Fill(initialPcm, 2f, 4096, 4096);
        var initialSeg = new AudioSegment(1, 0, 8192);
        track.Write(initialPcm, in initialSeg);

        var session = new RecognitionSession(turnId: 1, operationId: 1, track, new ManualTimeProvider());
        Assert.True(session.TryAttachInitialSegment(in initialSeg));
        Assert.True(session.TryAttach("clear-initial-1"));
        Assert.True(session.TryStartFeeding(provider));

        await firstChunkEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));
        session.ClearPendingAudio();
        allowFirstChunkFinish.Set();

        var liveSeg = new AudioSegment(1, 8192, 8193);
        track.Write([99f], in liveSeg);
        Assert.True(session.TryAdvanceAudio(in liveSeg));
        await session.BeginFinishAndDrainAsync(provider, TimeSpan.FromSeconds(5), CancellationToken.None);
        session.MarkTerminal();

        float[] fed = provider.GetAllSamples("clear-initial-1");
        Assert.Equal(4097, fed.Length);
        Assert.Equal(1f, fed[0]);
        Assert.Equal(1f, fed[4095]);
        Assert.Equal(99f, fed[4096]);
    }

    [Fact]
    public async Task RecognitionPipeline_SpeechEndedBeforeReadyWithOver256InitialChunks_DrainsAllAudioBeforeFinish()
    {
        using var provider = new ControlledAsrService();
        var observer = new RecordingRecognitionObserver();
        var track = new AudioTrack(16000 * 10);
        var pipeline = new RecognitionPipeline(TestContextFactory.CreateAssistantContext(), provider, observer, track, logger: NullLogger.Instance);
        observer.OnStarted = (turnId, sessionId) => Assert.True(pipeline.TryAcceptStartedSession(turnId, sessionId, out _, out _));

        float[] initialSamples = Enumerable.Range(1, 260).Select(static i => (float)i).ToArray();
        var initialSeg = new AudioSegment(1, 0, 260);
        track.Write(initialSamples, in initialSeg);
        RecognitionSession? session = pipeline.OpenSession(1, 460, CancellationToken.None, initialSeg, 0, out bool overflow);
        Assert.NotNull(session);
        Assert.False(overflow);

        var liveSeg = new AudioSegment(1, 260, 261);
        track.Write([900f], in liveSeg);
        Assert.True(pipeline.TryAdvanceAudio(1, in liveSeg));
        Assert.True(pipeline.TryMarkSpeechEnded(1, TimeSpan.FromMilliseconds(500), out string? readyBeforeStart));
        Assert.Null(readyBeforeStart);

        await pipeline.StartProviderSessionAsync(session, CancellationToken.None);
        RecognitionOutcome outcome = await pipeline.FinishAsync(1, "session-1", TimeSpan.FromMilliseconds(500), CancellationToken.None);

        Assert.Equal(RecognitionOutcomeKind.Completed, outcome.Kind);
        float[] expected = Enumerable.Range(1, 260).Select(static i => (float)i).Append(900f).ToArray();
        Assert.Equal(expected, provider.GetAllSamples("session-1"));
    }

    [Fact]
    public async Task RecognitionPipeline_FinishSessionUnrequestedTimeout_ReportsFailedWhileRequestedCancelReportsCancelled()
    {
        using var provider = new ControlledAsrService();
        var observer = new RecordingRecognitionObserver();
        var track = new AudioTrack(16000 * 5);
        var pipeline = new RecognitionPipeline(TestContextFactory.CreateAssistantContext(), provider, observer, track, logger: NullLogger.Instance);
        observer.OnStarted = (turnId, sessionId) => Assert.True(pipeline.TryAcceptStartedSession(turnId, sessionId, out _, out _));

        provider.ThrowOnFinishForSession = "session-1";
        provider.FinishExceptionFactory = static () => new TaskCanceledException("Simulated ASR HTTP timeout.");
        RecognitionSession? first = pipeline.OpenSession(1, 901, CancellationToken.None, AudioSegment.Empty, 0, out _);
        Assert.NotNull(first);
        await pipeline.StartProviderSessionAsync(first, CancellationToken.None);

        RecognitionOutcome timeoutOutcome = await pipeline.FinishAsync(1, "session-1", TimeSpan.FromMilliseconds(150), CancellationToken.None);
        Assert.Equal(RecognitionOutcomeKind.Failed, timeoutOutcome.Kind);
        Assert.Equal("VBX-CTRL-013", timeoutOutcome.Failure.Code);
        Assert.Equal("session-failed", timeoutOutcome.Failure.MessageKey);
        Assert.Equal(1, provider.CancelCount);

        using var cancelCts = new CancellationTokenSource();
        provider.ThrowOnFinishForSession = null;
        RecognitionSession? second = pipeline.OpenSession(2, 902, cancelCts.Token, AudioSegment.Empty, 0, out _);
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
        var observer = new RecordingRecognitionObserver();
        var track = new AudioTrack(1024);
        var initSeg = new AudioSegment(1, 0, 1);
        track.Write([0.5f], in initSeg);
        var pipeline = new RecognitionPipeline(TestContextFactory.CreateAssistantContext(), provider, observer, track, logger: NullLogger.Instance);

        RecognitionSession? session = pipeline.OpenSession(1, 501, CancellationToken.None, initSeg, 0, out _);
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
        var observer = new RecordingRecognitionObserver();
        var track = new AudioTrack(1024);
        var initSeg = new AudioSegment(1, 0, 1);
        track.Write([0.1f], in initSeg);
        var pipeline = new RecognitionPipeline(TestContextFactory.CreateAssistantContext(), provider, observer, track, logger: NullLogger.Instance);

        RecognitionSession? first = pipeline.OpenSession(7, 601, CancellationToken.None, AudioSegment.Empty, 0, out _);
        Assert.NotNull(first);

        Assert.Throws<InvalidOperationException>(() => pipeline.OpenSession(7, 602, CancellationToken.None, initSeg, 0, out _));
        Assert.Null(pipeline.AbandonTurn(7));
        Assert.True(first.IsTerminal);
    }

    [Fact]
    public async Task RecognitionSession_BoundedChannelOverflow_ReturnsFalseAndCleansUpSafely()
    {
        using var provider = new ControlledAsrService();
        using var blockFeed = new ManualResetEventSlim(false);
        var firstFeedEntered = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        provider.OnFeedAudio = _ =>
        {
            firstFeedEntered.TrySetResult(true);
            blockFeed.Wait(TimeSpan.FromSeconds(5));
        };

        var track = new AudioTrack(4096);
        var session = new RecognitionSession(1, 1, track, new ManualTimeProvider());
        Assert.True(session.TryAttach("overflow-1"));
        Assert.True(session.TryStartFeeding(provider));

        var firstSeg = new AudioSegment(1, 0, 2);
        track.Write([0.1f, 0.2f], in firstSeg);
        Assert.True(session.TryAdvanceAudio(in firstSeg));
        await firstFeedEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));

        for (int i = 0; i < RecognitionSession.ChannelCapacity; i++)
        {
            var seg = new AudioSegment(1, 2 + i * 2, 4 + i * 2);
            track.Write([0.3f, 0.4f], in seg);
            Assert.True(session.TryAdvanceAudio(in seg));
        }

        var overflowSeg = new AudioSegment(1, 2 + RecognitionSession.ChannelCapacity * 2, 4 + RecognitionSession.ChannelCapacity * 2);
        track.Write([0.5f, 0.6f], in overflowSeg);
        Assert.False(session.TryAdvanceAudio(in overflowSeg));

        blockFeed.Set();
        await session.BeginCancelAndDrainAsync(TimeSpan.FromSeconds(5));
        session.MarkTerminal();
    }

    [Fact]
    public async Task RecognitionSession_ConcurrentPreviewAndFinish_EnforcesEo20NoPreviewAfterFinishGate()
    {
        var observer = new RecordingRecognitionObserver();
        using var provider = new ControlledAsrService();
        var track = new AudioTrack(1024);
        var session = new RecognitionSession(1, 1, track, new ManualTimeProvider());
        Assert.True(session.TryAttach("eo20-session"));
        Assert.True(session.TryStartFeeding(provider));
        session.OpenPreview(observer);

        var firstPreviewPublished = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        using var stopSpam = new CancellationTokenSource();
        Task previewSpammer = Task.Run(() =>
        {
            int seq = 0;
            while (!stopSpam.IsCancellationRequested)
            {
                session.TryPublishPreview(new AsrResult { Text = $"预览{++seq}" }, observer);
                if (seq == 1)
                    firstPreviewPublished.TrySetResult();
            }
        });

        await firstPreviewPublished.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await session.BeginFinishAndDrainAsync(provider, TimeSpan.FromSeconds(5), CancellationToken.None);
        observer.RecordSpoke("最终文本");
        stopSpam.Cancel();
        await previewSpammer;
        session.MarkTerminal();

        IReadOnlyList<string> events = observer.OrderedEvents;
        int spokeIndex = -1;
        for (int i = 0; i < events.Count; i++)
        {
            if (events[i].StartsWith("Spoke:", StringComparison.Ordinal))
            {
                spokeIndex = i;
                break;
            }
        }

        Assert.True(spokeIndex >= 0);
        Assert.DoesNotContain(events.Skip(spokeIndex + 1), static e => e.StartsWith("Speaking:", StringComparison.Ordinal));
    }

    [Fact]
    public async Task RecognitionSession_SlowFinishAfterRingWraparound_PreservesHotCachedConversationAudio()
    {
        // Migrated from AudioBufferPipelineRegressionTests
        var track = new AudioTrack(1000);
        var finishEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var allowFinish = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        using var provider = new ControlledAsrService { FinishText = "ok", FinishEntered = finishEntered, AllowFinish = allowFinish };
        var session = new RecognitionSession(1, 1, track, new ManualTimeProvider(), captureAudio: true);
        Assert.True(session.TryAttach("snap-1"));
        Assert.True(session.TryStartFeeding(provider));

        float[] utterance = Enumerable.Range(1, 800).Select(static i => i * 0.001f).ToArray();
        var seg = new AudioSegment(1, 0, 800);
        track.Write(utterance, in seg);
        Assert.True(session.TryAdvanceAudio(in seg));
        await provider.WaitForSamplesAsync("snap-1", 800, TimeSpan.FromSeconds(5));

        await session.BeginFinishAndDrainAsync(provider, TimeSpan.FromSeconds(5), CancellationToken.None);
        Task<AsrResult?> slowFinish = provider.FinishSessionAsync("snap-1", CancellationToken.None);
        await finishEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));

        track.Write(Enumerable.Repeat(-9f, 1000).ToArray(), new AudioSegment(1, 800, 1800));
        track.Write(Enumerable.Repeat(-8f, 1000).ToArray(), new AudioSegment(1, 1800, 2800));
        Assert.True(track.GetBounds().RetainedStartSample >= 1800);

        allowFinish.TrySetResult();
        AsrResult? finishResult = await slowFinish.WaitAsync(TimeSpan.FromSeconds(5));
        ReadOnlyMemory<float> snapshot = session.TakeAudioSnapshot();
        session.MarkTerminal();

        Assert.Equal("ok", finishResult?.Text);
        Assert.Equal(utterance, snapshot.ToArray());
    }

    [Fact]
    public async Task RecognitionSession_DiscontinuitySkippedFrames_NeverFeedsGapSamplesToAsr()
    {
        var track = new AudioTrack(4096);
        using var provider = new ControlledAsrService();
        var session = new RecognitionSession(1, 1, track, new ManualTimeProvider());
        Assert.True(session.TryAttach("gap-1"));
        Assert.True(session.TryStartFeeding(provider));

        var seg1 = new AudioSegment(1, 0, 320);
        var skipped = new AudioSegment(1, 320, 640);
        var seg2 = new AudioSegment(1, 640, 960);
        AudioWriteResult w1 = track.Write(Enumerable.Repeat(0.25f, 320).ToArray(), in seg1);

        Assert.True(session.TryAdvanceAudio(in seg1, w1.TimelineGeneration));
        await provider.WaitForSamplesAsync("gap-1", 320, TimeSpan.FromSeconds(5));

        _ = track.Write(Enumerable.Repeat(9.99f, 320).ToArray(), in skipped, hasDiscontinuity: true);
        AudioWriteResult w2 = track.Write(Enumerable.Repeat(0.75f, 320).ToArray(), in seg2);
        Assert.True(w2.TimelineGeneration > w1.TimelineGeneration);
        Assert.True(session.TryAdvanceAudio(in seg2, w2.TimelineGeneration));
        await session.BeginFinishAndDrainAsync(provider, TimeSpan.FromSeconds(5), CancellationToken.None);
        session.MarkTerminal();

        Assert.Null(session.AudioFeedFailure);
        float[] fed = provider.GetAllSamples("gap-1");
        Assert.Equal(640, fed.Length);
        Assert.All(fed.Take(320), static s => Assert.Equal(0.25f, s));
        Assert.All(fed.Skip(320), static s => Assert.Equal(0.75f, s));
    }

    [Theory]
    [InlineData(AudioReadStatus.Overrun)]
    [InlineData(AudioReadStatus.EpochChanged)]
    [InlineData(AudioReadStatus.Discontinuity)]
    public async Task RecognitionSession_TrackReadFailure_SetsAudioFeedFailureFailFast(AudioReadStatus expectedFailure)
    {
        var track = new AudioTrack(1024);
        using var provider = new ControlledAsrService();
        using var pauseChunk1 = new ManualResetEventSlim(false);
        var enteredChunk1 = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        int calls = 0;
        provider.OnFeedAudio = _ =>
        {
            if (Interlocked.Increment(ref calls) == 1)
            {
                enteredChunk1.TrySetResult();
                pauseChunk1.Wait(TimeSpan.FromSeconds(5));
            }
        };

        var session = new RecognitionSession(1, 1, track, new ManualTimeProvider());
        var seg1 = new AudioSegment(1, 0, 256);
        var seg2 = new AudioSegment(1, 256, 512);
        AudioWriteResult w1 = track.Write(Enumerable.Repeat(0.1f, 256).ToArray(), in seg1);
        AudioWriteResult w2 = track.Write(Enumerable.Repeat(0.2f, 256).ToArray(), in seg2);

        Assert.True(session.TryAttach("fail-1"));
        Assert.True(session.TryStartFeeding(provider));
        Assert.True(session.TryAdvanceAudio(in seg1, w1.TimelineGeneration));
        Assert.True(session.TryAdvanceAudio(in seg2, w2.TimelineGeneration));
        await enteredChunk1.Task.WaitAsync(TimeSpan.FromSeconds(5));

        if (expectedFailure == AudioReadStatus.Overrun)
        {
            track.Write(Enumerable.Repeat(0.9f, 1024).ToArray(), new AudioSegment(1, 512, 1536));
            track.Write(Enumerable.Repeat(0.9f, 1024).ToArray(), new AudioSegment(1, 1536, 2560));
        }
        else if (expectedFailure == AudioReadStatus.EpochChanged)
        {
            track.Write(Enumerable.Repeat(0.9f, 256).ToArray(), new AudioSegment(2, 0, 256));
        }
        else
        {
            track.Write(Enumerable.Repeat(0.9f, 256).ToArray(), new AudioSegment(1, 512, 768), hasDiscontinuity: true);
        }

        pauseChunk1.Set();
        await session.BeginFinishAndDrainAsync(provider, TimeSpan.FromSeconds(5), CancellationToken.None);
        session.MarkTerminal();

        InvalidOperationException failure = Assert.IsType<InvalidOperationException>(session.AudioFeedFailure);
        Assert.Contains(expectedFailure.ToString(), failure.Message, StringComparison.Ordinal);
    }

    [Fact]
    public async Task RecognitionSession_ClearPendingAudioDuringConcurrentTrackReset_DoesNotFaultAndDeliversSubsequentAudio()
    {
        var track = new AudioTrack(16_000);
        using var provider = new ControlledAsrService();
        using var pauseChunk1 = new ManualResetEventSlim(false);
        var enteredChunk1 = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        int feedCalls = 0;
        provider.OnFeedAudio = _ =>
        {
            if (Interlocked.Increment(ref feedCalls) == 1)
            {
                enteredChunk1.TrySetResult();
                pauseChunk1.Wait(TimeSpan.FromSeconds(5));
            }
        };

        var session = new RecognitionSession(1, 1, track, new ManualTimeProvider());
        var initialSeg = new AudioSegment(1, 0, 8192);
        track.Write(Enumerable.Repeat(0.1f, 8192).ToArray(), in initialSeg);
        Assert.True(session.TryAttachInitialSegment(in initialSeg));
        Assert.True(session.TryAttach("clear-reset-1"));
        Assert.True(session.TryStartFeeding(provider));
        await enteredChunk1.Task.WaitAsync(TimeSpan.FromSeconds(5));

        session.ClearPendingAudio();
        track.Reset();
        var postClearSeg = new AudioSegment(2, 0, 64);
        AudioWriteResult postWrite = track.Write(Enumerable.Repeat(0.9f, 64).ToArray(), in postClearSeg);
        Assert.True(session.TryAdvanceAudio(in postClearSeg, postWrite.TimelineGeneration));

        pauseChunk1.Set();
        await session.BeginFinishAndDrainAsync(provider, TimeSpan.FromSeconds(5), CancellationToken.None);
        session.MarkTerminal();

        Assert.Null(session.AudioFeedFailure);
        float[] fed = provider.GetAllSamples("clear-reset-1");
        Assert.Equal(4096 + 64, fed.Length);
        Assert.All(fed.Skip(4096), static s => Assert.Equal(0.9f, s));
    }

    [Fact]
    public void RecognitionSession_PreviewObserverThrows_ObjectDisposedDoesNotCommitDedupeAndInvalidOpPropagates()
    {
        var track = new AudioTrack(1024);
        var session = new RecognitionSession(1, 1, track, new ManualTimeProvider());
        var observer = new FaultingPreviewObserver { NextException = new ObjectDisposedException("dispatcher") };
        session.OpenPreview(observer);

        // 1. ObjectDisposedException is swallowed AND _lastPublishedPreview is NOT committed, so the same text retries cleanly once healthy.
        session.TryPublishPreview(new AsrResult { Text = "你好" }, observer);
        Assert.Equal(1, observer.PublishAttemptCount);
        Assert.Empty(observer.PublishedTexts);

        observer.NextException = null;
        session.TryPublishPreview(new AsrResult { Text = "你好" }, observer);
        Assert.Equal(2, observer.PublishAttemptCount);
        Assert.Equal(["你好"], observer.PublishedTexts);

        // 2. Broad InvalidOperationException MUST NOT be swallowed.
        observer.NextException = new InvalidOperationException("host-bug");
        Assert.Throws<InvalidOperationException>(() => session.TryPublishPreview(new AsrResult { Text = "下一句" }, observer));
        session.MarkTerminal();
    }

    [Fact]
    public void RecognitionSession_AbandonBeforeAttach_DisposesTurnTokenLeaseImmediately()
    {
        var track = new AudioTrack(1024);
        int disposed = 0;
        var lease = new CallbackDisposable(() => Interlocked.Increment(ref disposed));
        var session = new RecognitionSession(1, 1, track, new ManualTimeProvider(), turnTokenLease: lease);

        Assert.Null(session.Abandon());
        Assert.Equal(1, Volatile.Read(ref disposed));

        session.MarkTerminal();
        Assert.Equal(1, Volatile.Read(ref disposed));
    }

    [Fact]
    public async Task RecognitionSession_ConcurrentOpenAndTryPublishPreview_PreservesStrictOrderWithoutDuplicates()
    {
        var track = new AudioTrack(1024);
        var session = new RecognitionSession(1, 1, track, new ManualTimeProvider());
        var enteredFirstPublish = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var releaseFirstPublish = new ManualResetEventSlim(false);
        var observer = new BlockingPreviewObserver(enteredFirstPublish, releaseFirstPublish);

        // Pending snapshot A arrives before OpenPreview; OpenPreview starts publishing A outside _previewLock.
        session.TryPublishPreview(new AsrResult { Text = "第一句" }, observer);
        Task openTask = Task.Run(() => session.OpenPreview(observer));
        await enteredFirstPublish.Task.WaitAsync(TimeSpan.FromSeconds(5));

        // While A is publishing outside the lock, B arrives and MUST be drained strictly after A (never out of order, never duplicate).
        session.TryPublishPreview(new AsrResult { Text = "第二句" }, observer);
        session.TryPublishPreview(new AsrResult { Text = "第二句" }, observer);
        releaseFirstPublish.Set();
        await openTask.WaitAsync(TimeSpan.FromSeconds(5));

        Assert.Equal(["第一句", "第二句"], observer.PublishedTexts);
        session.MarkTerminal();
    }

    private sealed class CallbackDisposable(Action onDispose) : IDisposable
    {
        public void Dispose() => onDispose();
    }

    private sealed class BlockingPreviewObserver(TaskCompletionSource enteredFirst, ManualResetEventSlim releaseFirst)
        : Capabilities.Recognition.Contracts.IRecognitionObserver
    {
        private int _calls;
        public List<string> PublishedTexts { get; } = [];

        public Task<bool> PublishRecognitionStartedAsync(long turnId, long operationId, string providerSessionId, CancellationToken ct)
            => Task.FromResult(true);
        public Task PublishRecognitionFailedAsync(Capabilities.Recognition.Models.RecognitionOutcome outcome, CancellationToken ct)
            => Task.CompletedTask;
        public void OnAudioSnapshotCaptured(long turnId, ReadOnlyMemory<float> samples) { }
        public bool TryResolvePreviewSpeaker(long turnId, out Api.Users.AssistantUserIdentity speaker)
        {
            speaker = new Api.Users.AssistantUserIdentity("alice", "Alice", null, true);
            return true;
        }

        public void PublishUserSpeaking(long turnId, Api.Events.UserSpeakingEventArgs args)
        {
            if (Interlocked.Increment(ref _calls) == 1)
            {
                enteredFirst.TrySetResult();
                releaseFirst.Wait(TimeSpan.FromSeconds(5));
            }
            PublishedTexts.Add(args.Text);
        }
    }

    private sealed class FaultingPreviewObserver : Capabilities.Recognition.Contracts.IRecognitionObserver
    {
        public Exception? NextException { get; set; }
        public int PublishAttemptCount { get; private set; }
        public List<string> PublishedTexts { get; } = [];

        public Task<bool> PublishRecognitionStartedAsync(long turnId, long operationId, string providerSessionId, CancellationToken ct)
            => Task.FromResult(true);
        public Task PublishRecognitionFailedAsync(Capabilities.Recognition.Models.RecognitionOutcome outcome, CancellationToken ct)
            => Task.CompletedTask;
        public void OnAudioSnapshotCaptured(long turnId, ReadOnlyMemory<float> samples) { }
        public bool TryResolvePreviewSpeaker(long turnId, out Api.Users.AssistantUserIdentity speaker)
        {
            speaker = new Api.Users.AssistantUserIdentity("alice", "Alice", null, true);
            return true;
        }

        public void PublishUserSpeaking(long turnId, Api.Events.UserSpeakingEventArgs args)
        {
            PublishAttemptCount++;
            if (NextException is not null)
                throw NextException;
            PublishedTexts.Add(args.Text);
        }
    }
}
