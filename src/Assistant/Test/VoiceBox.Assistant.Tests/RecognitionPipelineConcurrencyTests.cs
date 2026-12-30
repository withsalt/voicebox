using Microsoft.Extensions.Logging.Abstractions;
using System.Runtime.CompilerServices;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Kernel;
using VoiceBox.Assistant.Kernel.Models;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.BargeIn.Policies;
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
using VoiceBox.Core.Services.AsrService;
using VoiceBox.Core.Services.AsrService.Models;
using VoiceBox.Core.Models.Buffering;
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
        Assert.Contains("ResponsePlayed:你好，我在。", harness.Events);
        Assert.NotEmpty(harness.Asr.FedChunks);
        Assert.Contains(harness.Asr.FedChunks, static chunk => chunk.Length == 800 && Math.Abs(chunk[0] - 0.35f) < 1e-6f);
    }

    [Fact]
    public async Task RecognitionPipeline_StreamFault_DoesNotDeadlockPublishesOnceAndAllowsNextTurn()
    {
        using var provider = new ControlledAsrService();
        var publisher = new RecordingRecognitionSignalPublisher();
        var track = new AudioTrack(16000 * 10);
        var pipeline = new RecognitionPipeline(provider, publisher, track, NullLogger.Instance);
        using var runCts = new CancellationTokenSource();

        provider.ThrowOnReadStreamForSession = "session-1";
        publisher.OnStarted = (turnId, sessionId) =>
        {
            bool accepted = pipeline.TryAcceptStartedSession(turnId, sessionId, out _, out _);
            Assert.True(accepted);
        };

        RecognitionSession? first = pipeline.OpenSession(turnId: 1, operationId: 101, runCts.Token, AudioSegment.Empty, 0, out bool overflow1);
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
        RecognitionSession? second = pipeline.OpenSession(turnId: 2, operationId: 102, runCts.Token, AudioSegment.Empty, 0, out bool overflow2);
        Assert.NotNull(second);
        Assert.False(overflow2);
        await pipeline.StartProviderSessionAsync(second, runCts.Token);
        var seg = new AudioSegment(1, 0, 2);
        track.Write([0.3f, 0.4f], in seg);
        Assert.True(pipeline.TryAdvanceAudio(2, in seg));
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
        var track = new AudioTrack(16000 * 10);
        var pipeline = new RecognitionPipeline(provider, publisher, track, NullLogger.Instance);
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
        RecognitionSession? first = pipeline.OpenSession(turnId: 1, operationId: 201, runCts.Token, AudioSegment.Empty, 0, out _);
        Assert.NotNull(first);
        var seg1 = new AudioSegment(1, 0, 2);
        track.Write([0.5f, 0.5f], in seg1);
        Assert.True(pipeline.TryAdvanceAudio(1, in seg1));
        await pipeline.StartProviderSessionAsync(first, runCts.Token);
        await provider.WaitForCancelAsync("session-1", TimeSpan.FromSeconds(5));

        // Second turn queued via synchronous session open must still be fed and finish cleanly.
        provider.ThrowOnFeedForSession = null;
        publisher.ThrowOnFailurePublish = false;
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
    public async Task RecognitionPipeline_InitialAndLiveAudio_FlowInSingleChannelFifoOrder()
    {
        using var provider = new ControlledAsrService();
        var publisher = new RecordingRecognitionSignalPublisher();
        var track = new AudioTrack(16000 * 10);
        var pipeline = new RecognitionPipeline(provider, publisher, track, NullLogger.Instance);
        using var runCts = new CancellationTokenSource();

        var seg1 = new AudioSegment(1, 0, 1);
        var seg2 = new AudioSegment(1, 1, 2);
        var seg3 = new AudioSegment(1, 2, 3);
        track.Write([1.0f], in seg1);
        track.Write([2.0f], in seg2);

        // Synchronously open session with initial pre-roll segment, then advance pre-start live segment into the same channel.
        RecognitionSession? session = pipeline.OpenSession(turnId: 1, operationId: 301, runCts.Token, seg1, 0, out bool overflow);
        Assert.NotNull(session);
        Assert.False(overflow);
        Assert.True(pipeline.TryAdvanceAudio(1, in seg2));

        publisher.OnStarted = (turnId, sessionId) =>
        {
            bool accepted = pipeline.TryAcceptStartedSession(turnId, sessionId, out _, out _);
            Assert.True(accepted);
        };

        await pipeline.StartProviderSessionAsync(session, runCts.Token);
        track.Write([3.0f], in seg3);
        Assert.True(pipeline.TryAdvanceAudio(1, in seg3));
        RecognitionOutcome outcome = await pipeline.FinishAsync(1, "session-1", TimeSpan.FromMilliseconds(60), runCts.Token);

        Assert.Equal(RecognitionOutcomeKind.Completed, outcome.Kind);
        float[] flattened = provider.GetFedAudio("session-1").SelectMany(static chunk => chunk).ToArray();
        Assert.Equal([1.0f, 2.0f, 3.0f], flattened);
    }

    [Fact]
    public void RecognitionPipeline_InitialAudioSampleLimitOverflow_FailsFastAndReportsCapacityOverflow()
    {
        using var provider = new ControlledAsrService();
        var publisher = new RecordingRecognitionSignalPublisher();
        var track = new AudioTrack(16000 * 10);
        var pipeline = new RecognitionPipeline(provider, publisher, track, NullLogger.Instance);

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
        var publisher = new RecordingRecognitionSignalPublisher();
        var track = new AudioTrack(16000 * 10);
        var pipeline = new RecognitionPipeline(provider, publisher, track, NullLogger.Instance);
        using var runCts = new CancellationTokenSource();
        publisher.OnStarted = (turnId, sessionId) => Assert.True(pipeline.TryAcceptStartedSession(turnId, sessionId, out _, out _));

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
        float[] actual = provider.GetFedAudio("session-1").SelectMany(static c => c).ToArray();
        float[] expected = Enumerable.Range(1, chunkCount).Select(static i => (float)i).Concat([10_000f, 20_000f]).ToArray();
        Assert.Equal(expected, actual);
    }

    [Fact]
    public async Task RecognitionPipeline_SamePcmDifferentInitialChunking_ProducesIdenticalSampleSequence()
    {
        float[] pcm = Enumerable.Range(0, 1024).Select(static i => (i + 1) * 0.001f).ToArray();
        float[] fine = await FeedSplitAsync(chunkSize: 2);
        float[] coarse = await FeedSplitAsync(chunkSize: 256);
        Assert.Equal(pcm, fine);
        Assert.Equal(pcm, coarse);

        async Task<float[]> FeedSplitAsync(int chunkSize)
        {
            using var provider = new ControlledAsrService();
            var publisher = new RecordingRecognitionSignalPublisher();
            var track = new AudioTrack(16000 * 10);
            var pipeline = new RecognitionPipeline(provider, publisher, track, NullLogger.Instance);
            publisher.OnStarted = (turnId, sessionId) => Assert.True(pipeline.TryAcceptStartedSession(turnId, sessionId, out _, out _));

            for (int offset = 0; offset < pcm.Length; offset += chunkSize)
            {
                int len = Math.Min(chunkSize, pcm.Length - offset);
                var seg = new AudioSegment(1, offset, offset + len);
                track.Write(pcm.AsSpan(offset, len), in seg);
            }

            RecognitionSession? session = pipeline.OpenSession(
                turnId: 1,
                operationId: 450,
                CancellationToken.None,
                new AudioSegment(1, 0, pcm.Length),
                0,
                out bool overflow);
            Assert.NotNull(session);
            Assert.False(overflow);
            await pipeline.StartProviderSessionAsync(session, CancellationToken.None);
            RecognitionOutcome outcome = await pipeline.FinishAsync(1, "session-1", TimeSpan.FromMilliseconds(64), CancellationToken.None);
            Assert.Equal(RecognitionOutcomeKind.Completed, outcome.Kind);
            return provider.GetFedAudio("session-1").SelectMany(static c => c).ToArray();
        }
    }

    [Fact]
    public async Task ListeningWithQuietCandidateOver256ChunksThenLoud_StartsAsrWithoutFaultAndAllowsNextTurn()
    {
        using var harness = new TestAssistantHarness();
        harness.Asr.ResultText = "第一轮恢复";
        Exception? fault = null;
        harness.Assistant.Faulted += (_, e) => Volatile.Write(ref fault, e.Exception);
        await harness.Assistant.StartAsync();

        float[] quiet = new float[512];
        Array.Fill(quiet, 0.019f);
        float[] loud = new float[512];
        Array.Fill(loud, 0.2f);

        harness.Vad.EmitSpeechStarted();
        for (int i = 0; i < 256; i++)
        {
            harness.Vad.EmitSpeaking(quiet);
            if ((i & 31) == 31)
                await Task.Delay(15);
        }
        harness.Vad.EmitSpeaking(loud);
        harness.Vad.EmitSpeechEnded(TimeSpan.FromSeconds(8.224));

        await harness.WaitForIdleAfterReplyAsync(TimeSpan.FromSeconds(5));
        Assert.Null(Volatile.Read(ref fault));
        Assert.Equal(1, harness.Asr.StartCount);
        Assert.Contains("UserSpoke:第一轮恢复", harness.Events);
        int expectedSamples = 257 * 512;
        Assert.Equal(expectedSamples, harness.Asr.FedChunks.Sum(static c => c.Length));
        Assert.Equal(0.019f, harness.Asr.FedChunks[0][0]);
        Assert.Equal(0.2f, harness.Asr.FedChunks[^1][0]);

        // Verify next turn remains fully functional.
        harness.Asr.ResultText = "第二轮正常";
        float[] nextSpeech = new float[4000];
        Array.Fill(nextSpeech, 0.25f);
        harness.Vad.EmitSpeechStarted();
        harness.Vad.EmitSpeaking(nextSpeech);
        harness.Vad.EmitSpeechEnded(TimeSpan.FromMilliseconds(250));

        DateTime deadline = DateTime.UtcNow.AddSeconds(5);
        while (DateTime.UtcNow < deadline && !harness.Events.Contains("UserSpoke:第二轮正常"))
            await Task.Delay(15);

        Assert.Null(Volatile.Read(ref fault));
        Assert.Equal(2, harness.Asr.StartCount);
        Assert.Contains("UserSpoke:第二轮正常", harness.Events);
        await harness.Assistant.StopAsync();
    }

    [Fact]
    public void BargeInDetector_UnconfirmedCandidateExceedingMaxPendingSamples_RetainsBoundedTailAndAccurateRms()
    {
        var track = new AudioTrack(16000);
        var detector = new BargeInDetector(track, minDurationMs: 100, minRms: 0.05f, sampleRate: 16000, channels: 1, maxPendingSamples: 2000);
        detector.BeginCandidate(interruptedTurnId: 0, new BargeInConfirmationSettings(100, 0.05f));

        float[] quiet = new float[1200];
        Array.Fill(quiet, 0.01f);
        var s1 = new AudioSegment(1, 0, 1200);
        track.Write(quiet, in s1);
        Assert.False(detector.AddSegment(in s1));
        Assert.Equal(1200, detector.CandidateSamples);

        // Second quiet chunk exceeds 2000-sample cap; oldest 400 samples are trimmed cleanly.
        var s2 = new AudioSegment(1, 1200, 2400);
        track.Write(quiet, in s2);
        Assert.False(detector.AddSegment(in s2));
        Assert.Equal(2000, detector.CandidateSamples);

        // Loud chunk pushes rolling window RMS over 0.05 and trims oldest samples to keep cap at 2000.
        float[] loud = new float[1000];
        Array.Fill(loud, 0.1f);
        var s3 = new AudioSegment(1, 2400, 3400);
        track.Write(loud, in s3);
        Assert.True(detector.AddSegment(in s3));
        Assert.Equal(2000, detector.CandidateSamples);

        AudioSegment pending = detector.TakePendingSegmentAndClear();
        Assert.Equal(new AudioSegment(1, 1400, 3400), pending);
        float[] flattened = new float[pending.Length];
        Assert.True(track.TryReadRange(in pending, 0, flattened, out int read, out AudioReadStatus status));
        Assert.Equal(AudioReadStatus.Ok, status);
        Assert.Equal(2000, read);
        Assert.Equal(0.01f, flattened[0]);
        Assert.Equal(0.01f, flattened[999]);
        Assert.Equal(0.1f, flattened[1000]);
        Assert.Equal(0.1f, flattened[1999]);
    }

    [Fact]
    public void BargeInDetector_OversizedSingleChunkAndMinSamplesExpansion_StayBoundedAndAccurate()
    {
        var track = new AudioTrack(16000);
        var detector = new BargeInDetector(track, minDurationMs: 100, minRms: 0.05f, sampleRate: 16000, channels: 1, maxPendingSamples: 1000);
        detector.BeginCandidate(interruptedTurnId: 0, new BargeInConfirmationSettings(50, 0.05f));

        // Seed partial head offset before delivering a single chunk larger than the cap.
        float[] seed = new float[700];
        Array.Fill(seed, 0.01f);
        var seed1 = new AudioSegment(1, 0, 700);
        track.Write(seed, in seed1);
        Assert.False(detector.AddSegment(in seed1));
        var seed2 = new AudioSegment(1, 700, 1400);
        track.Write(seed, in seed2);
        Assert.False(detector.AddSegment(in seed2));

        float[] giant = new float[1500];
        Array.Fill(giant, 0.01f, 0, 500);
        Array.Fill(giant, 0.2f, 500, 1000);
        var giantSeg = new AudioSegment(1, 1400, 2900);
        track.Write(giant, in giantSeg);
        Assert.True(detector.AddSegment(in giantSeg));
        Assert.Equal(1000, detector.CandidateSamples);
        Assert.InRange(detector.ComputeRms(), 0.199, 0.201);
        AudioSegment keptSeg = detector.TakePendingSegmentAndClear();
        float[] kept = new float[keptSeg.Length];
        Assert.True(track.TryReadRange(in keptSeg, 0, kept, out _, out _));
        Assert.Equal(1000, kept.Length);
        Assert.All(kept, static sample => Assert.Equal(0.2f, sample));

        // When MinDurationMs requires more samples than baseMaxPendingSamples, cap expands and later resets.
        detector.BeginCandidate(interruptedTurnId: 0, new BargeInConfirmationSettings(200, 0.05f));
        float[] large = new float[3200];
        Array.Fill(large, 0.1f);
        var largeSeg = new AudioSegment(1, 2900, 6100);
        track.Write(large, in largeSeg);
        Assert.True(detector.AddSegment(in largeSeg));
        Assert.Equal(3200, detector.CandidateSamples);

        detector.BeginCandidate(interruptedTurnId: 0, new BargeInConfirmationSettings(50, 0.05f));
        Assert.True(detector.AddSegment(in largeSeg));
        Assert.Equal(1000, detector.CandidateSamples);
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
        // 8192-sample initial segment spans two 4096-sample feed chunks so ClearPendingAudio interrupts chunk #2.
        float[] initialPcm = new float[8192];
        Array.Fill(initialPcm, 1f, 0, 4096);
        Array.Fill(initialPcm, 2f, 4096, 4096);
        var initialSeg = new AudioSegment(1, 0, 8192);
        track.Write(initialPcm, in initialSeg);

        var session = new RecognitionSession(turnId: 1, operationId: 1, track);
        Assert.True(session.TryAttachInitialSegment(in initialSeg));
        Assert.True(session.TryAttach("clear-initial-1"));
        Assert.True(session.TryStartFeeding(provider));

        await firstChunkEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));
        session.ClearPendingAudio();
        allowFirstChunkFinish.Set();

        // Non-cancelled session remains alive for subsequent live chunks after clearing pending audio.
        var liveSeg = new AudioSegment(1, 8192, 8193);
        track.Write([99f], in liveSeg);
        Assert.True(session.TryAdvanceAudio(in liveSeg));
        await session.BeginFinishAndDrainAsync(provider, TimeSpan.FromSeconds(5), CancellationToken.None);
        session.MarkTerminal();

        float[] fed = provider.GetFedAudio("clear-initial-1").SelectMany(static c => c).ToArray();
        Assert.Equal(4097, fed.Length);
        Assert.Equal(1f, fed[0]);
        Assert.Equal(1f, fed[4095]);
        Assert.Equal(99f, fed[4096]);
    }

    [Fact]
    public async Task RecognitionPipeline_SpeechEndedBeforeReadyWithOver256InitialChunks_DrainsAllAudioBeforeFinish()
    {
        using var provider = new ControlledAsrService();
        var publisher = new RecordingRecognitionSignalPublisher();
        var track = new AudioTrack(16000 * 10);
        var pipeline = new RecognitionPipeline(provider, publisher, track, NullLogger.Instance);
        publisher.OnStarted = (turnId, sessionId) => Assert.True(pipeline.TryAcceptStartedSession(turnId, sessionId, out _, out _));

        float[] initialSamples = Enumerable.Range(1, 260).Select(static i => (float)i).ToArray();
        var initialSeg = new AudioSegment(1, 0, 260);
        track.Write(initialSamples, in initialSeg);
        RecognitionSession? session = pipeline.OpenSession(turnId: 1, operationId: 460, CancellationToken.None, initialSeg, 0, out bool overflow);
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
        Assert.Equal(expected, provider.GetFedAudio("session-1").SelectMany(static c => c).ToArray());
    }

    [Fact]
    public async Task ListeningWithCandidateThreshold_FlushesCandidateAudioIntoSingleChannelInOrder()
    {
        using var harness = new TestAssistantHarness(options =>
        {
            options.ListeningMinDuration = TimeSpan.FromMilliseconds(100);
            options.ListeningMinRms = 0.05f;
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
        float[] flattened = harness.Asr.FedChunks.SelectMany(static c => c).ToArray();
        Assert.Equal(2400, flattened.Length);
        Assert.Equal(0.2f, flattened[0]);
        Assert.Equal(0.2f, flattened[799]);
        Assert.Equal(0.4f, flattened[800]);
        Assert.Equal(0.4f, flattened[1799]);
        Assert.Equal(0.6f, flattened[1800]);
        Assert.Equal(0.6f, flattened[2399]);
    }

    [Fact]
    public async Task SpeechBoundaryIngress_DirectSessionFeeding_BypassesMailboxPreservesOrderAndIsolatesUtterances()
    {
        using var mailbox = new ControlMailbox();
        var stateStore = new TurnStateStore();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        using var lifecycle = new AssistantLifecycle(tasks, NullLogger.Instance);
        var speakerGate = new VadSpeakerGate(speaker: null, mailbox, tasks, lifecycle, NullLogger.Instance);
        var ingress = new SpeechBoundaryIngress(mailbox, stateStore, listeningMinDurationMs: 0, listeningMinRms: 0f, nearEnd: null, speakerGate);

        var track = new AudioTrack(1024);
        var seg1 = new AudioSegment(1, 0, 1);
        var seg2 = new AudioSegment(1, 1, 2);
        var seg9 = new AudioSegment(1, 2, 3);
        track.Write([1.0f], in seg1);
        track.Write([2.0f], in seg2);
        track.Write([9.0f], in seg9);

        using var provider = new ControlledAsrService();
        var session1 = new RecognitionSession(turnId: 1, operationId: 1, track);
        Assert.True(session1.TryAttach("direct-1"));

        // Utterance 1 starts; chunk [1.0f] arrives before control plane attaches the direct session.
        ingress.OnSpeechStarted(this, new VadSpeechEventArgs(VadSpeechEventKind.SpeechStarted, seg1, seg1, TimeSpan.Zero));
        ingress.OnSpeaking(this, new VadSpeechEventArgs(VadSpeechEventKind.Speaking, seg1, seg1, TimeSpan.Zero));

        // Drain the two critical messages (SpeechStarted + SpeechAudioAvailable) produced pre-attach.
        Assert.True(mailbox.TryReadCriticalForTest(out ControlMessage startMsg1));
        Assert.Equal(ControlMessageKind.SpeechStarted, startMsg1.Kind);
        Assert.True(mailbox.TryReadCriticalForTest(out ControlMessage audioAvailMsg));
        Assert.Equal(ControlMessageKind.SpeechAudioAvailable, audioAvailMsg.Kind);
        Assert.False(mailbox.TryReadCriticalForTest(out _));

        // Attach direct session: must flush [1.0f] and route subsequent [2.0f] directly with ZERO mailbox messages!
        Assert.True(ingress.AttachDirectSession(session1, startMsg1.Value, startMsg1.OperationId));
        ingress.OnSpeaking(this, new VadSpeechEventArgs(VadSpeechEventKind.Speaking, new AudioSegment(1, 0, 2), seg2, TimeSpan.Zero));
        Assert.False(mailbox.TryReadCriticalForTest(out _));

        // Utterance 1 ends and Utterance 2 immediately starts with [9.0f] — must NEVER bleed into session1!
        ingress.OnSpeechEnded(
            this,
            new VadSpeechEventArgs(VadSpeechEventKind.SpeechEnded, new AudioSegment(1, 0, 2), AudioSegment.Empty, TimeSpan.FromMilliseconds(100)));
        ingress.OnSpeechStarted(this, new VadSpeechEventArgs(VadSpeechEventKind.SpeechStarted, seg9, seg9, TimeSpan.Zero));
        ingress.OnSpeaking(this, new VadSpeechEventArgs(VadSpeechEventKind.Speaking, seg9, seg9, TimeSpan.Zero));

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
        var speakerGate = new VadSpeakerGate(speaker: null, mailbox, tasks, lifecycle, NullLogger.Instance);
        var ingress = new SpeechBoundaryIngress(mailbox, stateStore, listeningMinDurationMs: 0, listeningMinRms: 0f, nearEnd: null, speakerGate);
        var startSeg = new AudioSegment(1, 0, 160);
        var startArgs = new VadSpeechEventArgs(VadSpeechEventKind.SpeechStarted, startSeg, startSeg, TimeSpan.Zero);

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
            ingress.OnSpeechStarted(this, startArgs);
            await batchSettled.WaitAsync(TimeSpan.FromSeconds(5));
            Assert.False(ingress.HasPendingListeningProjection);
        }

        Assert.Equal(200, Volatile.Read(ref settledCount));
        Assert.False(ingress.HasPendingListeningProjection);

        mailbox.RequestStop();
        mailbox.WaitForCompletion();

        // 2. Back-to-back utterances in one admission epoch settle individually by utteranceId (fresh mailbox without consumer).
        using var manualMailbox = new ControlMailbox();
        var manualIngress = new SpeechBoundaryIngress(manualMailbox, stateStore, listeningMinDurationMs: 0, listeningMinRms: 0f, nearEnd: null, speakerGate);
        manualIngress.OnSpeechStarted(this, startArgs);
        manualIngress.OnSpeechStarted(this, startArgs);
        Assert.True(manualMailbox.TryReadCriticalForTest(out ControlMessage first));
        Assert.True(manualMailbox.TryReadCriticalForTest(out ControlMessage second));
        Assert.True(manualIngress.HasPendingListeningProjection);
        manualIngress.SettlePendingSpeechStart(first.OperationId);
        Assert.True(manualIngress.HasPendingListeningProjection);
        manualIngress.SettlePendingSpeechStart(second.OperationId);
        Assert.False(manualIngress.HasPendingListeningProjection);

        // 3. ResetAfterWakeupInterrupt clears any pending projection immediately.
        manualIngress.OnSpeechStarted(this, startArgs);
        Assert.True(manualIngress.HasPendingListeningProjection);
        manualIngress.ResetAfterWakeupInterrupt();
        Assert.False(manualIngress.HasPendingListeningProjection);

        // 4. Closed mailbox (TryEnqueueCritical returns false) must not leave projection stuck true.
        manualMailbox.Dispose();
        manualIngress.OnSpeechStarted(this, startArgs);
        Assert.False(manualIngress.HasPendingListeningProjection);
    }

    [Fact]
    public async Task RecognitionPipeline_FinishSessionUnrequestedTimeout_ReportsFailedWhileRequestedCancelReportsCancelled()
    {
        using var provider = new ControlledAsrService();
        var publisher = new RecordingRecognitionSignalPublisher();
        var track = new AudioTrack(16000 * 5);
        var pipeline = new RecognitionPipeline(provider, publisher, track, NullLogger.Instance);
        publisher.OnStarted = (turnId, sessionId) => Assert.True(pipeline.TryAcceptStartedSession(turnId, sessionId, out _, out _));

        // 1. Provider throws TaskCanceledException (e.g. HTTP timeout) while caller token is NOT cancelled -> Failed (BUG-016).
        provider.ThrowOnFinishForSession = "session-1";
        provider.FinishExceptionFactory = static () => new TaskCanceledException("Simulated ASR HTTP timeout.");
        RecognitionSession? first = pipeline.OpenSession(turnId: 1, operationId: 901, CancellationToken.None, AudioSegment.Empty, 0, out _);
        Assert.NotNull(first);
        await pipeline.StartProviderSessionAsync(first, CancellationToken.None);

        RecognitionOutcome timeoutOutcome = await pipeline.FinishAsync(1, "session-1", TimeSpan.FromMilliseconds(150), CancellationToken.None);
        Assert.Equal(RecognitionOutcomeKind.Failed, timeoutOutcome.Kind);
        Assert.Equal("VBX-CTRL-013", timeoutOutcome.Failure.Code);
        Assert.Equal("session-failed", timeoutOutcome.Failure.MessageKey);

        // 2. Caller token IS cancelled -> Cancelled.
        using var cancelCts = new CancellationTokenSource();
        provider.ThrowOnFinishForSession = null;
        RecognitionSession? second = pipeline.OpenSession(turnId: 2, operationId: 902, cancelCts.Token, AudioSegment.Empty, 0, out _);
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
        var track = new AudioTrack(1024);
        var initSeg = new AudioSegment(1, 0, 1);
        track.Write([0.5f], in initSeg);
        var pipeline = new RecognitionPipeline(provider, publisher, track, NullLogger.Instance);

        RecognitionSession? session = pipeline.OpenSession(turnId: 1, operationId: 501, CancellationToken.None, initSeg, 0, out _);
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
        var track = new AudioTrack(1024);
        var initSeg = new AudioSegment(1, 0, 1);
        track.Write([0.1f], in initSeg);
        var pipeline = new RecognitionPipeline(provider, publisher, track, NullLogger.Instance);

        RecognitionSession? first = pipeline.OpenSession(turnId: 7, operationId: 601, CancellationToken.None, AudioSegment.Empty, 0, out _);
        Assert.NotNull(first);

        Assert.Throws<InvalidOperationException>(() => pipeline.OpenSession(turnId: 7, operationId: 602, CancellationToken.None, initSeg, 0, out _));
        _ = pipeline.AbandonTurn(7);
        first.MarkTerminal();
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
        var session = new RecognitionSession(turnId: 1, operationId: 1, track);
        Assert.True(session.TryAttach("overflow-1"));
        Assert.True(session.TryStartFeeding(provider));

        // First chunk wakes the single-reader feed task and blocks inside FeedAudio.
        var firstSeg = new AudioSegment(1, 0, 2);
        track.Write([0.1f, 0.2f], in firstSeg);
        Assert.True(session.TryAdvanceAudio(in firstSeg));
        await firstFeedEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));

        // Fill all 256 bounded channel slots while the reader is blocked.
        for (int i = 0; i < RecognitionSession.ChannelCapacity; i++)
        {
            var seg = new AudioSegment(1, 2 + i * 2, 4 + i * 2);
            track.Write([0.3f, 0.4f], in seg);
            Assert.True(session.TryAdvanceAudio(in seg));
        }

        // The 257th chunk must fail fast (VBX-CTRL-020 overflow path).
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
        var track = new AudioTrack(1024);
        var session = new RecognitionSession(turnId: 1, operationId: 1, track);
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

    private sealed class ControlledAsrService : IStreamingAsrService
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

        public void FeedAudio(ReadOnlySpan<float> samples, string sessionId)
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

                list.Add(samples.ToArray());
            }
        }

        public async IAsyncEnumerable<AsrResult> StreamResultsAsync(string sessionId, [EnumeratorCancellation] CancellationToken ct = default)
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
