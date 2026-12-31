using System.Runtime.CompilerServices;
using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.Playback;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Controllers;
using VoiceBox.Assistant.Capabilities.BargeIn.Session.Contracts;
using VoiceBox.Assistant.Capabilities.BargeIn.Session.Controllers;
using VoiceBox.Assistant.Capabilities.BargeIn.Session.Models;
using VoiceBox.Assistant.Capabilities.Playback.Controllers;
using VoiceBox.Assistant.Capabilities.Playback.Models;
using VoiceBox.Assistant.Capabilities.Recognition.Contracts;
using VoiceBox.Assistant.Capabilities.Recognition.Controllers;
using VoiceBox.Assistant.Capabilities.Recognition.Models;
using VoiceBox.Assistant.Capabilities.Speaker.Diagnostics;
using VoiceBox.Assistant.Capabilities.Speaker.Policies;
using VoiceBox.Assistant.Capabilities.Speaker.State;
using VoiceBox.Assistant.Capabilities.Speaker.Streaming;
using VoiceBox.Assistant.Capabilities.TurnBoundary.Controllers;
using VoiceBox.Assistant.Capabilities.TurnBoundary.Models;
using VoiceBox.Assistant.Capabilities.TurnBoundary.Policies;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.CoreDomain.Configuration;
using VoiceBox.Assistant.CoreDomain.Context;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Assistant.CoreDomain.State;
using VoiceBox.Assistant.Runtime.AudioPipeline;
using VoiceBox.Assistant.Runtime.Context;
using VoiceBox.Assistant.Runtime.Control;
using VoiceBox.Assistant.Runtime.Lifecycle;
using VoiceBox.Assistant.Runtime.Users;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.AsrService;
using VoiceBox.Core.Services.AsrService.Models;
using VoiceBox.Core.Services.AudioService.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

/// <summary>
/// 双轨复核（当前会话 + dsh）确认并落地的 8 项实质性修复回归测试套件。
/// 覆盖：Recognition Finish 超时收敛、BargeIn Reset/StopCapture 锁序、BUG-06 不连续帧残留、
/// BUG-18 声纹条件查询异常隔离、BUG-20 延迟会话清理受任务栅栏监管、禁用可选能力配置一致性、
/// StreamingFrameRing/SpeakerIntervalPooler 锁外无撕裂拷贝与 StreamingSpeakerWorker 抽离、ListeningTurnState 回合清态。
/// </summary>
public sealed class DualReviewAuditRegressionTests
{
    private const int SampleRate = 16000;
    private static readonly PcmFormat Format16kMono = new(SampleRate, 1);

    [Fact]
    public async Task RecognitionPipeline_FinishWithStalledFeedAudio_TimesOutAndFailsCleanly()
    {
        // Arrange: ASR provider blocks indefinitely inside FeedAudio without turn cancellation.
        var clock = new ManualTimerTimeProvider();
        using var stopSignal = new AssistantStopSignal();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        var context = new AssistantContext(Format16kMono, clock, NullLoggerFactory.Instance, tasks, stopSignal);
        var track = new AudioTrack(SampleRate * 2);
        var asr = new StallingFeedAsrService();
        var observer = new RecordingRecognitionObserver();
        var pipeline = new RecognitionPipeline(context, asr, observer, track, captureAudio: false, NullLogger.Instance)
        {
            CleanupTimeout = TimeSpan.FromSeconds(5),
        };

        float[] pcm = new float[320];
        Array.Fill(pcm, 0.2f);
        var seg = new AudioSegment(1, 0, pcm.Length);
        AudioWriteResult write = track.Write(pcm, in seg);
        RecognitionSession? session = pipeline.OpenSession(
            turnId: 1,
            operationId: 1,
            runToken: CancellationToken.None,
            initialSegment: seg,
            expectedTrackGeneration: write.TimelineGeneration,
            out bool overflow);
        Assert.False(overflow);
        Assert.NotNull(session);

        await pipeline.StartProviderSessionAsync(session, CancellationToken.None).WaitAsync(TimeSpan.FromSeconds(5));
        await asr.SessionStarted.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await asr.FeedEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));

        // Act: Trigger FinishAsync with non-cancelled token; advance virtual clock past CleanupTimeout (5s).
        Task<RecognitionOutcome> finishTask = pipeline.FinishAsync(turnId: 1, asr.LastSessionId!, TimeSpan.FromMilliseconds(20), CancellationToken.None);
        await WaitUntilAsync(() => clock.PendingTimerCount > 0, TimeSpan.FromSeconds(5));
        Assert.False(finishTask.IsCompleted);

        clock.Advance(TimeSpan.FromSeconds(6));
        RecognitionOutcome outcome = await finishTask.WaitAsync(TimeSpan.FromSeconds(5));

        // Release blocked feed thread cleanly before teardown.
        asr.ReleaseFeed.TrySetResult(true);
        await tasks.CloseAndWaitForCompletionAsync().WaitAsync(TimeSpan.FromSeconds(5));

        // Assert: Must fail cleanly via timeout instead of hanging forever.
        Assert.Equal(RecognitionOutcomeKind.Failed, outcome.Kind);
        Assert.Equal("VBX-CTRL-013", outcome.Failure.Code);
        Assert.True(session.IsTerminal);
        Assert.Equal(1, asr.CancelCount);
    }

    [Fact]
    public async Task BargeInSessionCoordinator_ResetDuringInFlightDirectFeed_WaitsForFeedBeforeResetAudio()
    {
        // Arrange: Commit an active playback barge-in turn and block inside TryAdvanceAudio on a worker thread.
        var clock = new ManualTimeProvider();
        using var stopSignal = new AssistantStopSignal();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        var context = new AssistantContext(Format16kMono, clock, NullLoggerFactory.Instance, tasks, stopSignal);
        var track = new AudioTrack(SampleRate * 4);
        var conversation = new MutableNearEndConversationState { CurrentTurnId = 2, IsSpeakingWithoutPendingCandidate = true };
        var dtd = new DeterministicDtdService(nearEnd: true, probability: 0.95f);
        var options = new VoiceAssistantBargeInOptions { MinDuration = TimeSpan.FromMilliseconds(60), StartupGuard = TimeSpan.Zero };
        using var detector = new RenderAwarePlaybackBargeInDetector(options, dtd, clock, delayEstimator: null, logger: NullLogger.Instance);
        var observer = new RecordingBargeInObserver();
        var feed = new BlockingNearEndRecognitionFeed();
        var ducker = new FakePlaybackDucker { IsActive = true };
        var coordinator = BargeInSessionCoordinator.Create(options, context, track, conversation, detector, observer, feed, ducker);

        float[] audio = new float[1600];
        Array.Fill(audio, 0.25f);
        var initialSeg = new AudioSegment(1, 0, audio.Length);
        AudioWriteResult w1 = track.Write(audio, in initialSeg);
        _ = coordinator.ObserveRecognitionAudio(in initialSeg, w1.TimelineGeneration, hasDiscontinuity: false);

        var decision = new BargeInDecision(
            BargeInAction.Interrupt,
            FrameCount: 5,
            AcceptedFrameCount: 5,
            RejectedFrameCount: 0,
            EchoLikeFrameCount: 0,
            TotalDurationMs: 100,
            AcceptedDurationMs: 100,
            RequiredDurationMs: 60,
            ScoreDurationMs: 100,
            PeakScoreDurationMs: 100,
            LastFrameRms: 0.25,
            LastRequiredRms: 0.01,
            MinRequiredRms: 0.01,
            MaxRequiredRms: 0.01,
            Reason: "interrupt",
            StreamEpoch: 1,
            StartSample: 0,
            EndSampleExclusive: audio.Length,
            LatestFrameAccepted: true,
            FirstAcceptedStartSample: 0);
        coordinator.QueueAcousticConfirmation(ownerTurnId: 1, in decision);
        Assert.True(observer.LastOperationId > 0);
        Assert.True(coordinator.TryAcquire(observer.LastOperationId, out NearEndConfirmationLease lease));
        Assert.True(coordinator.TryCommit(in lease, newTurnId: 2, expectedInterruptedTurnId: 1));

        // Write a second audio segment and start direct feed that blocks inside TryAdvanceAudio.
        var seg2 = new AudioSegment(1, audio.Length, audio.Length * 2);
        AudioWriteResult w2 = track.Write(audio, in seg2);
        MainAudioObservation obs2 = coordinator.ObserveRecognitionAudio(in seg2, w2.TimelineGeneration, hasDiscontinuity: false);

        feed.BlockNextAdvance = true;
        Task feedTask = Task.Run(() => coordinator.AdvanceFromRecognitionAudio(obs2));
        await feed.AdvanceEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));

        // Act: Invoke Reset() concurrently while TryAdvanceAudio is still in flight.
        Task resetTask = Task.Run(() => coordinator.Reset());
        Assert.NotEqual(resetTask, await Task.WhenAny(resetTask, Task.Delay(50)));
        Assert.Equal(0, feed.ResetAudioCalls);

        // Release TryAdvanceAudio and await both operations.
        feed.ReleaseAdvance.TrySetResult(true);
        await Task.WhenAll(feedTask, resetTask).WaitAsync(TimeSpan.FromSeconds(5));

        // Assert: ResetAudio must execute strictly AFTER TryAdvanceAudio finishes (zero interleaving).
        Assert.Equal(1, feed.ResetAudioCalls);
        Assert.False(feed.SawConcurrentOverlap);
        Assert.Equal(["advance-enter", "advance-exit", "reset-audio"], feed.Trace);
    }

    [Fact]
    public async Task CaptureConversationRouter_UnownedPlaybackWithDiscontinuousFrame_ReturnsSkipAndInterruptCapture()
    {
        // Arrange: Unowned playback is active and a discontinuous live segment arrives.
        var clock = new ManualTimeProvider();
        using var stopSignal = new AssistantStopSignal();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        var assistant = new AssistantContext(Format16kMono, clock, NullLoggerFactory.Instance, tasks, stopSignal);
        var stateStore = new StateStore();
        var audioBuffer = new AudioBuffer(SampleRate * 4);
        var inputGate = new InputGate();
        var faultSignal = new RuntimeFaultSignal(stateStore, inputGate, stopSignal, NullLogger.Instance);
        using var control = new ControlChannel();
        var runtime = new RuntimeContext(assistant, stateStore, audioBuffer, inputGate, faultSignal, control);
        var startupGuard = new PlaybackStartupGuard(clock);
        var config = PlaybackConfig.Create(Format16kMono, minSentenceChars: 1, maxSentenceChars: 200, preRollMs: 0, tailBufferMs: 0);
        var tts = new ControllableTtsService { HoldPlayback = true };
        var audioOut = new ControllableAudioOutput();
        await using var playback = new PlaybackCoordinator(assistant, config, tts, audioOut, startupGuard, observer: null, logger: NullLogger.Instance);
        await playback.StartAsync(CancellationToken.None);

        var acc = new SpeechCandidateAccumulator(audioBuffer.Processed, 180, 0f, SampleRate, 1);
        var candidates = new SpeechCandidateGate(acc, new BargeInConfirmationSettings(180, 0f), listeningGate: null);
        var convView = new ActiveNearEndConversationView(stateStore, candidates);
        var speakerGate = new VadSpeakerGate(runtime, session: null, singleTalkEffective: false, NullLogger.Instance);
        var vadIngress = new VadIngressBridge(control, stateStore, nearEnd: null, speakerGate, audioBuffer.Processed, Format16kMono);
        var router = new CaptureConversationRouter(
            runtime,
            new FakeVadService(),
            wakeup: null,
            convView,
            startupGuard,
            vadIngress,
            nearEnd: null,
            NullLogger.Instance,
            playback);

        // Start unowned speech so PlaybackCoordinator.IsUnownedPlaybackActive becomes true.
        SpeechPlaybackHandle handle = await playback.EnqueueSpeechAsync("测试无主播报", SpeechQueuePosition.Tail, CancellationToken.None);
        await tts.PlaybackEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.True(playback.IsUnownedPlaybackActive);

        // Act: Evaluate live feed with HasDiscontinuity = true while unowned playback is active (even with InputGate closed).
        var liveSeg = new VadLiveSegment(new AudioSegment(1, 0, 320), TrackGeneration: 1, HasDiscontinuity: true);
        VadLiveFeedDirective directive = ((IVadExecutionObserver)router).EvaluateLiveFeed(in liveSeg);

        // Cleanup playback before assertions.
        playback.StopCurrentSpeech();
        try { await handle.Completion.WaitAsync(TimeSpan.FromSeconds(5)); }
        catch (OperationCanceledException) { }
        await playback.StopAsync();

        // Assert: BUG-06 residual fixed — must return SkipAndInterruptCapture instead of SkipAndDiscontinuityReset.
        Assert.Equal(VadLiveFeedDirective.SkipAndInterruptCapture, directive);
    }

    [Fact]
    public void BargeInSessionCoordinator_ConditioningLookupThrows_DegradesGracefullyWithoutFatalDtdFault()
    {
        // Arrange: Speaker-conditioned DTD detector paired with a conditioning lookup that throws.
        var clock = new ManualTimeProvider();
        using var stopSignal = new AssistantStopSignal();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        var context = new AssistantContext(Format16kMono, clock, NullLoggerFactory.Instance, tasks, stopSignal);
        var track = new AudioTrack(SampleRate * 2);
        var conversation = new MutableNearEndConversationState();
        var dtd = new DeterministicDtdService(nearEnd: false, probability: 0.1f, supportsSpeakerConditioning: true);
        var options = new VoiceAssistantBargeInOptions();
        using var detector = new RenderAwarePlaybackBargeInDetector(options, dtd, clock, delayEstimator: null, logger: NullLogger.Instance);
        var observer = new RecordingBargeInObserver();
        var coordinator = BargeInSessionCoordinator.Create(
            options,
            context,
            track,
            conversation,
            detector,
            observer,
            new BlockingNearEndRecognitionFeed(),
            new FakePlaybackDucker(),
            conditioningLookup: new ThrowingSpeakerConditioningLookup());

        // Act
        coordinator.ApplyActiveSpeakerConditioning("alice");

        // Assert: BUG-18 — lookup failure degrades to unconditioned DTD and MUST NOT emit VBX-CTRL-006.
        Assert.Null(coordinator.FatalDetectorFault);
        Assert.Empty(observer.DataPlaneFaults);
        Assert.Equal(1, dtd.ClearSpeakerCallCount);
        Assert.False(dtd.HasActiveSpeakerProfile);
    }

    [Fact]
    public async Task UserSlotRegistry_DeferredSessionCleanupOnLateLeaseRelease_TrackedByTaskSupervisor()
    {
        // Arrange: Hold a lease across StopAsync past the 5s lease drain wait so cleanup is deferred to ReleaseLease.
        var clock = new ManualTimerTimeProvider();
        using var stopSignal = new AssistantStopSignal();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        var assistant = new AssistantContext(Format16kMono, clock, NullLoggerFactory.Instance, tasks, stopSignal);
        var stateStore = new StateStore();
        var audioBuffer = new AudioBuffer(SampleRate * 2);
        var inputGate = new InputGate();
        var faultSignal = new RuntimeFaultSignal(stateStore, inputGate, stopSignal, NullLogger.Instance);
        using var control = new ControlChannel();
        var runtime = new RuntimeContext(assistant, stateStore, audioBuffer, inputGate, faultSignal, control);

        var session = new BlockingDisposeConversationSession();
        var factory = new FakeConversationSessionFactory(_ => session);
        var options = new VoiceAssistantOptions();
        var profile = new AssistantUserProfile("alice", "Alice");
        await using var registry = new UserSlotRegistry(
            runtime,
            options,
            voiceprintMode: true,
            [profile],
            borrowedDefaultSession: null,
            factory,
            NullLogger.Instance);

        await registry.StartAsync(CancellationToken.None);
        UserSlotLease lease = await registry.AcquireAdapterLeaseAsync("alice", CancellationToken.None);

        // Stop registry while lease is still held; advance virtual clock > 5s so StopAsync defers cleanup.
        Task stopTask = registry.StopAsync();
        await WaitUntilAsync(() => clock.PendingTimerCount > 0, TimeSpan.FromSeconds(5));
        clock.Advance(TimeSpan.FromSeconds(6));
        await stopTask.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.False(session.DisposeEntered.Task.IsCompleted);

        // Act: Release the lease before closing task supervisor, then await CloseAndWaitForCompletionAsync.
        lease.Dispose();
        await session.DisposeEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));

        Task supervisorDrain = tasks.CloseAndWaitForCompletionAsync();
        Assert.NotEqual(supervisorDrain, await Task.WhenAny(supervisorDrain, Task.Delay(50)));

        session.AllowDisposeFinish.TrySetResult(true);
        await supervisorDrain.WaitAsync(TimeSpan.FromSeconds(5));

        // Assert: BUG-20 — supervisor waited for the deferred session cleanup task before closing.
        Assert.True(session.DisposeCompleted);
    }

    [Fact]
    public async Task VoiceAssistantBuilder_PoisonedDisabledOptionalOptions_BuildsStartsAndStopsCleanly()
    {
        // Arrange: Do NOT register Wakeup, BargeIn, or SpeakerVerification, and poison all three disabled sections.
        var record = new FakeAudioRecordService();
        var play = new FakeAudioPlayService();
        var vad = new FakeVadService();
        var asr = new FakeAsrService();
        var conv = new FakeConversationSession();
        var tts = new FakeTtsService();

        VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
            .UseAudio(record, play)
            .UseVad(vad)
            .UseAsr(asr)
            .UseConversation(conv)
            .UseTts(tts)
            .UseOptions(o =>
            {
                o.Wakeup.PreRoll = TimeSpan.FromDays(1000);
                o.BargeIn.MinDuration = TimeSpan.Zero;
                o.BargeIn.StartupGuard = TimeSpan.FromMilliseconds(-50);
                o.BargeIn.MinRms = -1f;
                o.Speaker.RegistryDirectory = "   ";
            })
            .Build();

        // Act & Assert
        await using (assistant)
        {
            await assistant.StartAsync();
            Assert.Equal(AssistantState.Idle, assistant.State);
            await assistant.StopAsync();
            Assert.Equal(AssistantState.Stopped, assistant.State);
        }
    }

    [Theory]
    [InlineData(false, true, 100_000, 180, 560_000)]
    [InlineData(true, false, 0, 100_000, 560_000)]
    [InlineData(false, false, 100_000, 100_000, 560_000)]
    public void AudioBufferCapacityCalculator_DisabledWakeupOrBargeIn_IgnoresDisabledOptionWindows(
        bool wakeupEnabled,
        bool bargeInEnabled,
        int wakeupPreRollMs,
        int bargeInMinMs,
        int expectedSamples)
    {
        // Arrange
        var options = new VoiceAssistantOptions();
        options.Wakeup.PreRoll = TimeSpan.FromMilliseconds(wakeupPreRollMs);
        options.BargeIn.MinDuration = TimeSpan.FromMilliseconds(bargeInMinMs);

        // Act
        int actual = AudioBufferCapacityCalculator.CalculateProcessedCapacitySamples(
            Format16kMono,
            options,
            capabilityRequirements: default,
            wakeupEnabled: wakeupEnabled,
            bargeInEnabled: bargeInEnabled);

        // Assert
        Assert.Equal(expectedSamples, actual);
    }

    [Fact]
    public void StreamingFrameRing_AreSlotsIntact_DetectsExactCapacityBoundaryWrapAndClear()
    {
        // Arrange: Small ring (capacity = 4 steps) to deterministically test wrap-around and Clear().
        const int dim = 4;
        var ring = new StreamingFrameRing(capacitySteps: 4, frameEmbeddingDim: dim, stepSamples: 320, stepSupportSamples: 400);
        var h = new float[dim];
        var w = new float[dim];
        Array.Fill(h, 1f);
        Array.Fill(w, 1f);
        float[] q = [0.9f];
        float[] rms = [0.2f];

        long clearV0 = ring.ClearVersion;
        ring.AppendSteps(streamEpoch: 1, resetGen: 1, firstStepStartSample: 0, stepCount: 1, h, w, q, rms);
        ring.AppendSteps(streamEpoch: 1, resetGen: 1, firstStepStartSample: 320, stepCount: 1, h, w, q, rms);
        ring.AppendSteps(streamEpoch: 1, resetGen: 1, firstStepStartSample: 640, stepCount: 1, h, w, q, rms);
        ring.AppendSteps(streamEpoch: 1, resetGen: 1, firstStepStartSample: 960, stepCount: 1, h, w, q, rms);

        // Act & Assert: 4 written steps in capacity 4 => oldestKeptOrd 0 is still intact.
        Assert.True(ring.AreSlotsIntact(clearV0, oldestKeptOrd: 0));
        Assert.True(ring.AreSlotsIntact(clearV0, oldestKeptOrd: 1));

        // 5th step wraps over slot 0 (oldestKeptOrd=0 invalidated, oldestKeptOrd=1 still intact).
        ring.AppendSteps(streamEpoch: 1, resetGen: 1, firstStepStartSample: 1280, stepCount: 1, h, w, q, rms);
        Assert.False(ring.AreSlotsIntact(clearV0, oldestKeptOrd: 0));
        Assert.True(ring.AreSlotsIntact(clearV0, oldestKeptOrd: 1));

        // Clear increments ClearVersion and immediately invalidates all prior selections.
        ring.Clear();
        Assert.False(ring.AreSlotsIntact(clearV0, oldestKeptOrd: 1));
    }

    [Fact]
    public async Task StreamingSpeakerLane_LockFreePoolIntervalWithExtractedWorker_ProducesValidNormalizedEmbeddingAndHalfSplit()
    {
        // Arrange: Run StreamingSpeakerLane (backed by extracted StreamingSpeakerWorker) and verify lock-free PoolInterval.
        var clock = new ManualTimeProvider();
        var encoder = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4, chunkSamples: 1280, stepSamples: 320);
        float[] expectedDir = FakeSpeakerService.Normalize([0.8f, 0.6f, 0f, 0f]);
        encoder.SetCaptureEmbedding(expectedDir);

        var options = new VoiceAssistantSpeakerOptions();
        var purposes = new SpeakerPurposeSet(Wakeup: true, BargeInCommand: true, SingleTalk: true);
        var policy = SpeakerDecisionPolicy.Create(encoder, options, SampleRate, audioChannels: 1, purposes, wakeupPreRollMs: 0);
        var diagnostics = new SpeakerVerificationDiagnostics(NullLogger.Instance, clock);
        var competitors = new SpeakerCompetitorBank(maxPrototypes: 4, sampleRate: SampleRate, windowSamples: SampleRate, renderActiveRms: 0.01f);
        using var lane = new StreamingSpeakerLane(encoder, policy, competitors, diagnostics, clock, NullLogger.Instance);
        lane.Start();

        try
        {
            float[] chunk = new float[1280];
            Array.Fill(chunk, 0.25f);
            long pos = 0;
            for (int i = 0; i < 12; i++)
            {
                var range = new CaptureRange(
                    StreamEpoch: 1,
                    StartSequenceNumber: i + 1,
                    EndSequenceNumber: i + 1,
                    StartSample: pos,
                    EndSampleExclusive: pos + chunk.Length,
                    TimestampTicks: (i + 1) * TimeSpan.TicksPerMillisecond * 80);
                var frame = new IdentityCaptureFrame(
                    range,
                    SampleRate,
                    Channels: 1,
                    chunk,
                    HasDiscontinuity: false,
                    FrontendFingerprint: "test-frontend");
                Assert.True(lane.AppendPrimaryFrame(in frame, out _, out _, out _));
                pos += chunk.Length;
            }

            lane.RequestFlush(streamEpoch: 1, targetEndSample: pos);
            await WaitUntilAsync(() => lane.GetBounds().EncodedWatermark >= pos, TimeSpan.FromSeconds(5));

            // Act: Pool interval via lock-free materialization path.
            Span<float> full = stackalloc float[4];
            Span<float> h1 = stackalloc float[4];
            Span<float> h2 = stackalloc float[4];
            SpeakerIntervalPooler.PoolResult result = lane.PoolInterval(
                streamEpoch: 1,
                poolStart: 0,
                poolEnd: pos,
                useNearEndMask: false,
                preferLinearAec: false,
                minPooledSteps: 4,
                halfSplitMinSteps: 8,
                full,
                h1,
                h2);

            // Assert
            Assert.True(result.HasEmbedding);
            Assert.True(result.HasHalfSplit);
            Assert.True(result.EffectiveSteps >= 8);
            Assert.InRange(SpeakerEmbeddingMath.CosineSimilarity(full, expectedDir), 0.999f, 1.001f);
            Assert.InRange(SpeakerEmbeddingMath.CosineSimilarity(h1, expectedDir), 0.999f, 1.001f);
            Assert.InRange(SpeakerEmbeddingMath.CosineSimilarity(h2, expectedDir), 0.999f, 1.001f);
        }
        finally
        {
            await lane.StopAsync();
        }
    }

    [Fact]
    public void ListeningTurnState_ClearTurnState_ClearsMatchingTurnAndPreservesOtherTurns()
    {
        // Arrange
        var state = new ListeningTurnState
        {
            SkipSingleTalkForWakeupReplay = true,
            WakeupReplayUserId = "alice",
            CandidateSingleTalkAuthorization = TurnAuthorizationStatus.Authorized,
            CandidateSingleTalkUserId = "alice",
            ParkedSingleTalk = new ListeningTurnState.ParkedRecognition(TurnId: 7, Text: "你好", TimeSpan.FromMilliseconds(300)),
        };
        var followUp = new WakeupFollowUp(
            Id: 10,
            WakeupGeneration: 1,
            AdmissionEpoch: 1,
            Keyword: "小助手",
            Duration: TimeSpan.FromMilliseconds(400),
            UserId: "alice",
            StreamEpoch: 1,
            WakeEndSample: 1600,
            DeadlineSample: 16000,
            SeamlessAuthEndSample: 8000,
            ReplayStartSample: 0);
        state.SetActiveTurnWakeup(turnId: 7, in followUp);

        // Act 1: Clearing a different turn clears candidate authorization but preserves turn 7's active wakeup & parked speech.
        state.ClearTurnState(turnId: 8);
        Assert.False(state.SkipSingleTalkForWakeupReplay);
        Assert.Null(state.CandidateSingleTalkAuthorization);
        Assert.Equal(7, state.ActiveTurnWakeupTurnId);
        Assert.NotNull(state.ParkedSingleTalk);

        // Act 2: Clearing matching turn 7 clears active turn wakeup, parked single talk, and candidate authorization.
        state.ClearTurnState(turnId: 7);
        Assert.Equal(0, state.ActiveTurnWakeupTurnId);
        Assert.False(state.ActiveTurnWakeupFollowUp.IsValid);
        Assert.Null(state.ParkedSingleTalk);
    }

    private static async Task WaitUntilAsync(Func<bool> predicate, TimeSpan timeout)
    {
        DateTime deadline = DateTime.UtcNow + timeout;
        while (!predicate())
        {
            if (DateTime.UtcNow >= deadline)
                throw new TimeoutException("Timed out waiting for condition.");
            await Task.Delay(5).ConfigureAwait(false);
        }
    }

    private sealed class ManualTimerTimeProvider : TimeProvider
    {
        private readonly Lock _sync = new();
        private readonly List<VirtualTimer> _timers = [];
        private long _nowTicks;

        public override long TimestampFrequency => TimeSpan.TicksPerSecond;

        public int PendingTimerCount
        {
            get { lock (_sync) return _timers.Count; }
        }

        public override DateTimeOffset GetUtcNow()
        {
            lock (_sync)
                return new DateTimeOffset(2026, 1, 1, 0, 0, 0, TimeSpan.Zero).AddTicks(_nowTicks);
        }

        public override long GetTimestamp() => Volatile.Read(ref _nowTicks);

        public override ITimer CreateTimer(TimerCallback callback, object? state, TimeSpan dueTime, TimeSpan period)
        {
            var timer = new VirtualTimer(this, callback, state);
            timer.Change(dueTime, period);
            return timer;
        }

        public void Advance(TimeSpan delta)
        {
            List<VirtualTimer> due = [];
            lock (_sync)
            {
                _nowTicks += delta.Ticks;
                for (int i = _timers.Count - 1; i >= 0; i--)
                {
                    VirtualTimer timer = _timers[i];
                    if (timer.DueTicks <= _nowTicks)
                    {
                        _timers.RemoveAt(i);
                        due.Add(timer);
                    }
                }
            }

            foreach (VirtualTimer timer in due)
                timer.Fire();
        }

        private sealed class VirtualTimer(ManualTimerTimeProvider owner, TimerCallback callback, object? state) : ITimer
        {
            private bool _disposed;
            public long DueTicks { get; private set; } = long.MaxValue;

            public bool Change(TimeSpan dueTime, TimeSpan period)
            {
                lock (owner._sync)
                {
                    if (_disposed)
                        return false;
                    owner._timers.Remove(this);
                    if (dueTime == Timeout.InfiniteTimeSpan)
                    {
                        DueTicks = long.MaxValue;
                        return true;
                    }

                    DueTicks = owner._nowTicks + Math.Max(0L, dueTime.Ticks);
                    owner._timers.Add(this);
                    return true;
                }
            }

            public void Fire() => callback(state);

            public void Dispose()
            {
                lock (owner._sync)
                {
                    _disposed = true;
                    owner._timers.Remove(this);
                }
            }

            public ValueTask DisposeAsync()
            {
                Dispose();
                return ValueTask.CompletedTask;
            }
        }
    }

    private sealed class StallingFeedAsrService : IStreamingAsrService
    {
        private int _cancelCount;
        public TaskCompletionSource<bool> SessionStarted { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);
        public TaskCompletionSource<bool> FeedEntered { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);
        public TaskCompletionSource<bool> ReleaseFeed { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);
        public string? LastSessionId { get; private set; }
        public int CancelCount => Volatile.Read(ref _cancelCount);

        public Task<SessionInfo> StartSessionAsync(CancellationToken ct = default)
        {
            LastSessionId = "stall-asr-1";
            SessionStarted.TrySetResult(true);
            return Task.FromResult(new SessionInfo(LastSessionId));
        }

        public void FeedAudio(ReadOnlySpan<float> samples, string sessionId)
        {
            FeedEntered.TrySetResult(true);
            ReleaseFeed.Task.GetAwaiter().GetResult();
        }

        public async IAsyncEnumerable<AsrResult> StreamResultsAsync(string sessionId, [EnumeratorCancellation] CancellationToken ct = default)
        {
            await Task.CompletedTask;
            yield break;
        }

        public Task<AsrResult?> FinishSessionAsync(string sessionId, CancellationToken ct = default)
            => Task.FromResult<AsrResult?>(new AsrResult { Text = "unreachable" });

        public Task CancelSessionAsync(string sessionId, CancellationToken ct = default)
        {
            Interlocked.Increment(ref _cancelCount);
            return Task.CompletedTask;
        }

        public void Dispose() { }
    }

    private sealed class RecordingRecognitionObserver : IRecognitionObserver
    {
        public Task<bool> PublishRecognitionStartedAsync(long turnId, long operationId, string providerSessionId, CancellationToken cancellationToken)
            => Task.FromResult(true);

        public Task PublishRecognitionFailedAsync(RecognitionOutcome outcome, CancellationToken cancellationToken) => Task.CompletedTask;

        public void OnAudioSnapshotCaptured(long turnId, ReadOnlyMemory<float> samples) { }

        public bool TryResolvePreviewSpeaker(long turnId, out AssistantUserIdentity speaker)
        {
            speaker = AssistantUserIdentity.Default;
            return true;
        }

        public void PublishUserSpeaking(long turnId, UserSpeakingEventArgs args) { }
    }

    private sealed class RecordingBargeInObserver : IBargeInSessionObserver
    {
        private long _nextOpId;
        private long _lastOperationId;
        public long LastOperationId => Volatile.Read(ref _lastOperationId);
        public List<AssistantFailure> DataPlaneFaults { get; } = [];

        public long NextOperationId() => Interlocked.Increment(ref _nextOpId);

        public bool TrySubmitBargeInConfirmed(long operationId)
        {
            Volatile.Write(ref _lastOperationId, operationId);
            return true;
        }

        public void NotifyNearEndSpeechEnded(long turnId, TimeSpan speechDuration) { }

        public void NotifyDataPlaneFault(AssistantFailure failure) => DataPlaneFaults.Add(failure);

        public void NotifySpeakerRejected(in SpeakerVerificationResult verdict) { }
    }

    private sealed class BlockingNearEndRecognitionFeed : INearEndRecognitionFeed
    {
        private readonly Lock _traceLock = new();
        private int _inAdvance;
        private int _resetCalls;

        public bool BlockNextAdvance { get; set; }
        public TaskCompletionSource<bool> AdvanceEntered { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);
        public TaskCompletionSource<bool> ReleaseAdvance { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);
        public bool SawConcurrentOverlap { get; private set; }
        public int ResetAudioCalls => Volatile.Read(ref _resetCalls);
        public List<string> Trace { get; } = [];

        public bool TryAdvanceAudio(long turnId, in AudioSegment segment, long expectedTrackGeneration = 0)
        {
            if (BlockNextAdvance)
            {
                Interlocked.Exchange(ref _inAdvance, 1);
                lock (_traceLock)
                    Trace.Add("advance-enter");
                AdvanceEntered.TrySetResult(true);
                ReleaseAdvance.Task.GetAwaiter().GetResult();
                lock (_traceLock)
                    Trace.Add("advance-exit");
                Interlocked.Exchange(ref _inAdvance, 0);
            }

            return true;
        }

        public bool HasAttachedSession(long turnId) => true;

        public void ResetAudio(long turnId)
        {
            if (Volatile.Read(ref _inAdvance) != 0)
                SawConcurrentOverlap = true;
            Interlocked.Increment(ref _resetCalls);
            lock (_traceLock)
                Trace.Add("reset-audio");
        }
    }

    private sealed class ThrowingSpeakerConditioningLookup : ISpeakerConditioningLookup
    {
        public bool TryGetConditioningEmbedding(string userId, out ReadOnlyMemory<float> embedding)
            => throw new InvalidOperationException("Simulated speaker conditioning lookup fault.");
    }

    private sealed class BlockingDisposeConversationSession : IConversationSession
    {
        public string ConversationId { get; } = "blocking-dispose-session";
        public TaskCompletionSource<bool> DisposeEntered { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);
        public TaskCompletionSource<bool> AllowDisposeFinish { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);
        public bool DisposeCompleted { get; private set; }

        public async IAsyncEnumerable<ConversationEvent> StreamAsync(
            ConversationRequest request,
            [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            await Task.CompletedTask;
            yield break;
        }

        public async ValueTask DisposeAsync()
        {
            DisposeEntered.TrySetResult(true);
            await AllowDisposeFinish.Task.ConfigureAwait(false);
            DisposeCompleted = true;
        }
    }
}
