using System.Runtime.CompilerServices;
using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.Playback;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Policies;
using VoiceBox.Assistant.Capabilities.BargeIn.Session.Controllers;
using VoiceBox.Assistant.Capabilities.BargeIn.Session.Models;
using VoiceBox.Assistant.Capabilities.BargeIn.Session.State;
using VoiceBox.Assistant.Capabilities.Playback.Controllers;
using VoiceBox.Assistant.Capabilities.Playback.Formatting;
using VoiceBox.Assistant.Capabilities.Playback.Models;
using VoiceBox.Assistant.Capabilities.Recognition.Contracts;
using VoiceBox.Assistant.Capabilities.Recognition.Controllers;
using VoiceBox.Assistant.Capabilities.Recognition.Models;
using VoiceBox.Assistant.Capabilities.Response.Adapters;
using VoiceBox.Assistant.Capabilities.Response.Controllers;
using VoiceBox.Assistant.Capabilities.Response.Models;
using VoiceBox.Assistant.Capabilities.Speaker.Contracts;
using VoiceBox.Assistant.Capabilities.Speaker.Policies;
using VoiceBox.Assistant.Capabilities.Speaker.State;
using VoiceBox.Assistant.Capabilities.TurnBoundary.Buffering;
using VoiceBox.Assistant.Capabilities.TurnBoundary.Controllers;
using VoiceBox.Assistant.Capabilities.TurnBoundary.Models;
using VoiceBox.Assistant.Capabilities.TurnBoundary.Policies;
using VoiceBox.Assistant.Capabilities.Wakeup.Controllers;
using VoiceBox.Assistant.Composition.Configuration;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.CoreDomain.Configuration;
using VoiceBox.Assistant.CoreDomain.Context;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Assistant.CoreDomain.State;
using VoiceBox.Assistant.Runtime.AudioPipeline;
using VoiceBox.Assistant.Runtime.Context;
using VoiceBox.Assistant.Runtime.Control;
using VoiceBox.Assistant.Runtime.Diagnostics;
using VoiceBox.Assistant.Runtime.Events;
using VoiceBox.Assistant.Runtime.Lifecycle;
using VoiceBox.Assistant.Runtime.Users;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.AsrService.Models;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.TtsService;
using VoiceBox.Core.Services.TtsService.Models;
using VoiceBox.Core.Services.WakeupService.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

/// <summary>
/// 双轨蓝图一致性复核后落地的 P1/P2 并发、数据面与状态机回归测试套件（强断言、确定性同步）。
/// </summary>
public sealed class BlueprintConformanceRegressionTests
{
    private const int SampleRate = 16000;
    private static readonly PcmFormat Format16kMono = new(SampleRate, 1);

    [Fact]
    public async Task RecognitionSession_ClosePreviewPermanently_WaitsForInFlightPreviewPublisherBeforeFinish()
    {
        // Arrange (EO-20 / dsh P1 2.1)
        var track = new AudioTrack(SampleRate * 2);
        var clock = new ManualTimeProvider();
        var session = new RecognitionSession(turnId: 1, operationId: 1, track, clock);
        var asr = new FakeAsrService();
        var observer = new BlockingPreviewRecognitionObserver();
        session.OpenPreview(observer);

        // Act: Start a preview publish on a background thread and block inside PublishUserSpeaking.
        Task publishTask = Task.Run(() => session.TryPublishPreview(new AsrResult { Text = "你好" }, observer));
        await observer.PublishEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));

        Task finishTask = Task.Run(() => session.BeginFinishAndDrainAsync(asr, TimeSpan.FromMilliseconds(50), CancellationToken.None));

        // Assert: BeginFinishAndDrainAsync MUST wait for the in-flight preview publisher before proceeding.
        Assert.NotEqual(finishTask, await Task.WhenAny(finishTask, Task.Delay(50)));

        observer.ReleasePublish.TrySetResult();
        await publishTask.WaitAsync(TimeSpan.FromSeconds(5));
        await finishTask.WaitAsync(TimeSpan.FromSeconds(5));

        // Post-close preview attempt must be dropped completely.
        session.TryPublishPreview(new AsrResult { Text = "迟到预览" }, observer);
        Assert.Equal(["你好"], observer.PublishedTexts);
    }

    [Fact]
    public async Task Bug06_UnownedPlaybackDuringActivePlaybackBargeIn_DoesNotResetVadOrEmitCaptureInterrupted()
    {
        // Arrange (BUG-06 residual / dsh P1 2.2)
        var clock = new ManualTimeProvider();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        using var stopSignal = new AssistantStopSignal();
        var assistantContext = new AssistantContext(Format16kMono, clock, NullLoggerFactory.Instance, tasks, stopSignal);
        var stateStore = new StateStore();
        Assert.True(stateStore.TryAdvancePhase(LifecyclePhase.Starting, out _, out _));
        Assert.True(stateStore.TryAdvancePhase(LifecyclePhase.Running, out _, out AssistantSnapshot running));
        Assert.True(stateStore.TryCommitTurnState(running.TurnVersion, TurnState.Initial with
        {
            TurnId = 5,
            NextTurnOrdinal = 6,
            ConversationState = AssistantState.Listening,
            IsPlaybackBargeIn = true,
        }, out _, out _));

        var audioBuffer = new AudioBuffer(SampleRate * 4);
        var gate = new InputGate();
        gate.Open();
        var faults = new RuntimeFaultSignal(stateStore, gate, stopSignal, NullLogger.Instance);
        using var control = new ControlChannel();
        var runtime = new RuntimeContext(assistantContext, stateStore, audioBuffer, gate, faults, control);

        var tts = new ControllableTtsService { HoldPlayback = true };
        var audioOutput = new ControllableAudioOutput { AutoComplete = false };
        var startupGuard = new PlaybackStartupGuard(clock);
        var playbackConfig = PlaybackConfig.Create(Format16kMono, minSentenceChars: 1, preRollMs: 0, tailBufferMs: 0, startupGuardMs: 0);
        await using var playback = new PlaybackCoordinator(
            assistantContext,
            playbackConfig,
            tts,
            audioOutput,
            startupGuard,
            observer: null,
            logger: NullLogger.Instance);
        await playback.StartAsync(CancellationToken.None);

        SpeechPlaybackHandle unowned = await playback.EnqueueSpeechAsync("宿主提示音。", SpeechQueuePosition.Tail, CancellationToken.None);
        await tts.PlaybackEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.True(playback.IsUnownedPlaybackActive);

        var vad = new RecordingVadService();
        var speakerGate = new VadSpeakerGate(runtime, session: null, singleTalkEffective: false, NullLogger.Instance);
        var vadIngress = new VadIngressBridge(control, stateStore, nearEnd: null, speakerGate);
        var candidates = new SpeechCandidateGate(
            new SpeechCandidateAccumulator(audioBuffer.Processed, 180, 0.01f, SampleRate, 1),
            new BargeInConfirmationSettings(180, 0.01f),
            listeningGate: null);
        var conversationView = new ActiveNearEndConversationView(stateStore, candidates);
        var router = new CaptureConversationRouter(
            runtime,
            vad,
            wakeup: null,
            conversationView,
            startupGuard,
            vadIngress,
            nearEnd: null,
            NullLogger.Instance,
            playback);
        long initialEpoch = vadIngress.AdmissionEpoch;

        // Act: Feed live processed capture frames while unowned playback AND active playback barge-in coexist.
        float[] pcm = Wave0TestHelpers.CreateSpeechWave(320);
        for (int i = 0; i < 3; i++)
        {
            long start = i * 320L;
            var seg = new AudioSegment(1, start, start + 320);
            AudioWriteResult write = audioBuffer.Processed.Write(pcm, in seg);
            var header = new ProcessedCaptureHeader(new CaptureRange(1, i, i, start, start + 320, i * 20L), SampleRate, 1, 0, false);
            router.OnProcessedCapture(in header, pcm, in write);
        }

        // Assert: Active playback barge-in MUST NOT be reset or interrupted by unowned playback.
        Assert.Equal(3, vad.FeedCount);
        Assert.Equal(0, vad.ResetCount);
        Assert.Equal(initialEpoch, vadIngress.AdmissionEpoch);
        Assert.False(control.TryReadCriticalForTest(out _));

        playback.StopCurrentSpeech();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => unowned.Completion);
    }

    [Fact]
    public async Task Bug09_BackgroundPreemption_DistinguishesBeforeVsAfterFirstHardwareWrite()
    {
        // Arrange (BUG-09 residual / dsh P1 2.3)
        var clock = new ManualTimeProvider();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        using var stopSignal = new AssistantStopSignal();
        var assistantContext = new AssistantContext(Format16kMono, clock, NullLoggerFactory.Instance, tasks, stopSignal);
        var stateStore = new StateStore();
        Assert.True(stateStore.TryAdvancePhase(LifecyclePhase.Starting, out _, out _));
        Assert.True(stateStore.TryAdvancePhase(LifecyclePhase.Running, out _, out AssistantSnapshot running));
        Assert.True(stateStore.TryCommitTurnState(running.TurnVersion, TurnState.Initial with
        {
            ConversationState = AssistantState.Idle,
            WakeMode = AssistantWakeMode.ContinuousConversation,
            SessionFocusUserId = "alice",
        }, out _, out _));

        var tts = new GateControlledTtsService();
        var audioOutput = new ControllableAudioOutput { AutoComplete = false };
        var startupGuard = new PlaybackStartupGuard(clock);
        var playbackConfig = PlaybackConfig.Create(Format16kMono, minSentenceChars: 1, preRollMs: 0, tailBufferMs: 0, startupGuardMs: 0);
        await using var playback = new PlaybackCoordinator(
            assistantContext,
            playbackConfig,
            tts,
            audioOutput,
            startupGuard,
            observer: null,
            logger: NullLogger.Instance);
        await playback.StartAsync(CancellationToken.None);

        var host = new RecordingResponseSessionHost { CurrentTurnId = 1 };
        var resolver = new FakeResponseUserResolver(new ConversationResponseAdapter(new FakeConversationSession(), SampleRate, 1));
        var responses = new ResponseCoordinator(assistantContext, resolver, playback, host, NullLogger.Instance);

        // Act 1: Preempt while TTS synthesis is blocked BEFORE first hardware PCM write.
        tts.BlockBeforeFirstChunk = true;
        Task<BackgroundTurnOutcome> beforeAudioTask = responses.RunBackgroundTextTurnAsync(
            turnId: 1,
            operationId: 101,
            userId: "alice",
            text: "未出声即被抢占的后台通知。",
            CancellationToken.None);
        await tts.SynthesisEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));
        _ = playback.StopOwnedPlayback(1);
        Assert.True(host.CancelTurn(1));
        BackgroundTurnOutcome beforeAudioOutcome = await beforeAudioTask.WaitAsync(TimeSpan.FromSeconds(5));

        // Assert 1: Preemption before audible hardware write MUST classify as PreemptedBeforeSpeaking (requeueable).
        Assert.Equal(BackgroundTurnOutcome.PreemptedBeforeSpeaking, beforeAudioOutcome);
        Assert.Equal(0, audioOutput.EnqueuedAfterLastClear);

        // Act 2: Allow first PCM chunk to commit to hardware output, then preempt while still playing.
        tts.Reset();
        tts.BlockAfterFirstChunk = true;
        host.CurrentTurnId = 2;
        Task<BackgroundTurnOutcome> afterAudioTask = responses.RunBackgroundTextTurnAsync(
            turnId: 2,
            operationId: 102,
            userId: "alice",
            text: "已出声后被打断的后台通知。",
            CancellationToken.None);
        await tts.FirstChunkYielded.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await Wave0TestHelpers.WaitUntilAsync(() => audioOutput.IsPlaying, TimeSpan.FromSeconds(5));
        _ = playback.StopOwnedPlayback(2);
        Assert.True(host.CancelTurn(2));
        BackgroundTurnOutcome afterAudioOutcome = await afterAudioTask.WaitAsync(TimeSpan.FromSeconds(5));

        // Assert 2: Preemption after first hardware write committed MUST classify as InterruptedDuringPlayback.
        Assert.Equal(BackgroundTurnOutcome.InterruptedDuringPlayback, afterAudioOutcome);
    }

    [Fact]
    public async Task Bug05_UserSlotRegistry_StopAsyncWaitsForActiveLeaseBeforeDisposingOwnedSession()
    {
        // Arrange (BUG-05(②) residual / dsh P1 2.4 & 4.2)
        var clock = new ManualTimeProvider();
        var state = new StateStore();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        var session = new FakeConversationSession();
        var factory = new SingleSessionTrackingFactory(session);
        var runtime = TestContextFactory.CreateRuntimeContext(
            assistant: TestContextFactory.CreateAssistantContext(time: clock, tasks: tasks),
            state: state);
        await using var registry = new UserSlotRegistry(
            runtime,
            new VoiceAssistantOptions(),
            voiceprintMode: true,
            [new AssistantUserProfile("alice", "Alice")],
            borrowedDefaultSession: null,
            factory,
            NullLogger.Instance);
        await registry.StartAsync(CancellationToken.None);

        UserSlotLease lease = await registry.AcquireAdapterLeaseAsync("alice", CancellationToken.None);
        Assert.Equal(1, registry.GetActiveLeaseCountForTest("alice"));

        // Act: Begin StopAsync while lease is still held.
        Task stopTask = registry.StopAsync();
        await Task.Yield();

        // Assert: Owned session MUST NOT be disposed while an active lease is still held.
        Assert.False(stopTask.IsCompleted);
        Assert.False(session.Disposed);

        lease.Dispose();
        await stopTask.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.True(session.Disposed);
        Assert.Equal(0, registry.GetActiveLeaseCountForTest("alice"));
    }

    [Fact]
    public async Task Bug04_TurnCoordinator_RetireTurnAndFence_PublishesFenceBeforeActiveTurnDetach()
    {
        // Arrange (dsh 4.5)
        var clock = new ManualTimeProvider();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        using var stopSignal = new AssistantStopSignal();
        var assistantContext = new AssistantContext(Format16kMono, clock, NullLoggerFactory.Instance, tasks, stopSignal);
        var stateStore = new StateStore();
        Assert.True(stateStore.TryAdvancePhase(LifecyclePhase.Starting, out _, out _));
        Assert.True(stateStore.TryAdvancePhase(LifecyclePhase.Running, out _, out _));
        var audioBuffer = new AudioBuffer(SampleRate * 2);
        var gate = new InputGate();
        var faults = new RuntimeFaultSignal(stateStore, gate, stopSignal, NullLogger.Instance);
        using var control = new ControlChannel();
        var runtime = new RuntimeContext(assistantContext, stateStore, audioBuffer, gate, faults, control);
        using var activeTurn = new ActiveTurnHolder();

        var options = new VoiceAssistantOptions();
        await using var userSlots = new UserSlotRegistry(
            runtime,
            options,
            voiceprintMode: false,
            [options.Users.DefaultUser],
            borrowedDefaultSession: new FakeConversationSession(),
            sessionFactory: null,
            NullLogger.Instance);
        await userSlots.StartAsync(CancellationToken.None);

        await using var events = new AssistantEventDispatcher(new object(), stateStore, NullLogger.Instance, control, faults, userSlots, startWorker: false);
        var receivedDeltas = new List<string>();
        events.ResponseTextDelta += (_, e) => receivedDeltas.Add(e.Text);

        var startupGuard = new PlaybackStartupGuard(clock);
        var echoGuard = new PlaybackTextEchoGuard();
        var journal = new BargeInDecisionJournal(0, 0f, Format16kMono, NullLogger.Instance);
        var candidates = new SpeechCandidateGate(
            new SpeechCandidateAccumulator(audioBuffer.Processed, 180, 0.01f, SampleRate, 1),
            new BargeInConfirmationSettings(180, 0.01f),
            listeningGate: null);
        var speakerGate = new VadSpeakerGate(runtime, session: null, singleTalkEffective: false, NullLogger.Instance);
        var vadIngress = new VadIngressBridge(control, stateStore, nearEnd: null, speakerGate);
        var conversationView = new ActiveNearEndConversationView(stateStore, candidates);
        var captureRouter = new CaptureConversationRouter(
            runtime,
            new RecordingVadService(),
            wakeup: null,
            conversationView,
            startupGuard,
            vadIngress,
            nearEnd: null,
            NullLogger.Instance);
        var recognition = new RecognitionPipeline(
            assistantContext,
            new FakeAsrService(),
            new RecognitionRuntimeObserver(control, activeTurn, events),
            audioBuffer.Processed,
            logger: NullLogger.Instance);
        var playbackConfig = PlaybackConfig.Create(Format16kMono, minSentenceChars: 1, preRollMs: 0, tailBufferMs: 0, startupGuardMs: 0);
        await using var playback = new PlaybackCoordinator(
            assistantContext,
            playbackConfig,
            new FakeTtsService(),
            new ControllableAudioOutput(),
            startupGuard,
            observer: null,
            logger: NullLogger.Instance);
        var responseHost = new ResponseRuntimeHost(runtime, activeTurn, events);
        var responses = new ResponseCoordinator(assistantContext, userSlots, playback, responseHost, NullLogger.Instance);
        await using var backgroundDelivery = new BackgroundDeliveryController(
            runtime,
            userSlots,
            responses,
            options,
            voiceprintMode: false,
            control,
            NullLogger.Instance);
        var coordinator = new TurnCoordinator(
            runtime,
            activeTurn,
            events,
            userSlots,
            backgroundDelivery,
            recognition,
            responses,
            playback,
            startupGuard,
            echoGuard,
            candidates,
            vadIngress,
            captureRouter,
            speakerGate,
            journal,
            options,
            identityRequired: false);

        // Act: Begin turn 1, retire it via RetireTurnAndFence, then enqueue a stale turn-1 delta and start dispatcher.
        coordinator.BeginTurnAndFence(1, "default");
        coordinator.RetireTurnAndFence(1, cancelTurnCts: true);
        events.PublishResponseTextDelta(
            new ResponseTextDeltaEventArgs { Text = "陈旧增量", IsThinking = false, User = options.Users.DefaultUser.ToUserIdentity(false) },
            turnId: 1);
        events.Start();
        await events.DrainAsync();

        // Assert: FIFO TurnFence(1) was enqueued before detach and dropped the stale turn-1 delta.
        Assert.Empty(receivedDeltas);
    }

    [Fact]
    public async Task CaptureTurnFlow_ThinkingBargeInRejectedByPolicy_ClearsCandidateAndAvoidsRepeatedRejections()
    {
        // Arrange (dsh 4.4: AllowContinuousConversationSwitch=false rejects bob during alice's Thinking turn and clears candidate)
        var clock = new ManualTimeProvider();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        using var stopSignal = new AssistantStopSignal();
        var assistantContext = new AssistantContext(Format16kMono, clock, NullLoggerFactory.Instance, tasks, stopSignal);
        var stateStore = new StateStore();
        Assert.True(stateStore.TryAdvancePhase(LifecyclePhase.Starting, out _, out _));
        Assert.True(stateStore.TryAdvancePhase(LifecyclePhase.Running, out _, out AssistantSnapshot running));
        Assert.True(stateStore.TryCommitTurnState(running.TurnVersion, TurnState.Initial with
        {
            TurnId = 1,
            NextTurnOrdinal = 2,
            ConversationState = AssistantState.Thinking,
            WakeMode = AssistantWakeMode.ContinuousConversation,
            ActiveUserId = "alice",
            SessionFocusUserId = "alice",
        }, out _, out _));

        var audioBuffer = new AudioBuffer(SampleRate * 4);
        var gate = new InputGate();
        gate.Open();
        var faults = new RuntimeFaultSignal(stateStore, gate, stopSignal, NullLogger.Instance);
        using var control = new ControlChannel();
        var runtime = new RuntimeContext(assistantContext, stateStore, audioBuffer, gate, faults, control);
        using var activeTurn = new ActiveTurnHolder();

        var options = new VoiceAssistantOptions();
        options.Users.AllowContinuousConversationSwitch = false;
        await using var userSlots = new UserSlotRegistry(
            runtime,
            options,
            voiceprintMode: true,
            [new AssistantUserProfile("alice", "Alice"), new AssistantUserProfile("bob", "Bob")],
            borrowedDefaultSession: null,
            new FakeConversationSessionFactory(),
            NullLogger.Instance);
        await userSlots.StartAsync(CancellationToken.None);

        await using var events = new AssistantEventDispatcher(new object(), stateStore, NullLogger.Instance, control, faults, userSlots, startWorker: true);
        var rejections = new List<SpeakerRejectedEventArgs>();
        events.SpeakerRejected += (_, e) => rejections.Add(e);

        var startupGuard = new PlaybackStartupGuard(clock);
        var echoGuard = new PlaybackTextEchoGuard();
        var journal = new BargeInDecisionJournal(0, 0f, Format16kMono, NullLogger.Instance);
        var candidates = new SpeechCandidateGate(
            new SpeechCandidateAccumulator(audioBuffer.Processed, 100, 0.01f, SampleRate, 1),
            new BargeInConfirmationSettings(100, 0.01f),
            listeningGate: null);
        var bobSession = new ScriptedSpeakerCandidateSession(_ => new SpeakerVerificationResult(
            SpeakerVerificationStatus.Match,
            Score: 5.0f,
            Threshold: 2.0f,
            StreamEpoch: 1,
            EvidenceStartSample: 0,
            EvidenceEndSampleExclusive: 3200,
            Reason: SpeakerVerificationReason.HighConfidenceMatch,
            ObservedWindows: 1,
            MatchedWindows: 1,
            RequiredMatches: 1,
            MatchedUserId: "bob"));
        var speakerGate = new VadSpeakerGate(runtime, bobSession, singleTalkEffective: true, NullLogger.Instance);
        var conversationView = new ActiveNearEndConversationView(stateStore, candidates);
        var recognition = new RecognitionPipeline(
            assistantContext,
            new FakeAsrService(),
            new RecognitionRuntimeObserver(control, activeTurn, events),
            audioBuffer.Processed,
            logger: NullLogger.Instance);
        var playbackConfig = PlaybackConfig.Create(Format16kMono, minSentenceChars: 1, preRollMs: 0, tailBufferMs: 0, startupGuardMs: 0);
        await using var playback = new PlaybackCoordinator(
            assistantContext,
            playbackConfig,
            new FakeTtsService(),
            new ControllableAudioOutput(),
            startupGuard,
            observer: null,
            logger: NullLogger.Instance);
        var nearEnd = Capabilities.BargeIn.Session.Controllers.BargeInSessionCoordinator.Create(
            options.BargeIn,
            assistantContext,
            audioBuffer.Processed,
            conversationView,
            new ScriptedPlaybackBargeInDetector { TriggerInterrupt = false },
            new RecordingBargeInSessionObserver(),
            new RecognitionPipelineNearEndFeedAdapter(recognition),
            playback,
            logger: NullLogger.Instance);
        var vadIngress = new VadIngressBridge(control, stateStore, nearEnd, speakerGate);
        var captureRouter = new CaptureConversationRouter(
            runtime,
            new RecordingVadService(),
            wakeup: null,
            conversationView,
            startupGuard,
            vadIngress,
            nearEnd,
            NullLogger.Instance);
        var responseHost = new ResponseRuntimeHost(runtime, activeTurn, events);
        var responses = new ResponseCoordinator(assistantContext, userSlots, playback, responseHost, NullLogger.Instance);
        await using var backgroundDelivery = new BackgroundDeliveryController(
            runtime,
            userSlots,
            responses,
            options,
            voiceprintMode: true,
            control,
            NullLogger.Instance);
        var coordinator = new TurnCoordinator(
            runtime,
            activeTurn,
            events,
            userSlots,
            backgroundDelivery,
            recognition,
            responses,
            playback,
            startupGuard,
            echoGuard,
            candidates,
            vadIngress,
            captureRouter,
            speakerGate,
            journal,
            options,
            identityRequired: true,
            nearEnd: nearEnd);

        // Act: Bob speaks enough audio to confirm Thinking barge-in, then sends a second segment.
        float[] pcm = Wave0TestHelpers.CreateSpeechWave(3200);
        var seg1 = new AudioSegment(1, 0, 3200);
        var seg2 = new AudioSegment(1, 3200, 6400);
        _ = audioBuffer.Processed.Write(pcm, in seg1);
        _ = audioBuffer.Processed.Write(pcm, in seg2);

        vadIngress.OnSpeechStarted(this, new Core.Services.VadService.Models.VadSpeechEventArgs(
            Core.Services.VadService.Models.VadSpeechEventKind.SpeechStarted,
            seg1,
            seg1,
            TimeSpan.Zero));
        Assert.True(control.TryReadCriticalForTest(out ControlMessage startedMsg));
        _ = coordinator.HandleMessage(startedMsg);
        vadIngress.OnSpeaking(this, new Core.Services.VadService.Models.VadSpeechEventArgs(
            Core.Services.VadService.Models.VadSpeechEventKind.Speaking,
            seg1,
            seg1,
            TimeSpan.FromMilliseconds(200)));
        _ = coordinator.HandleMessage(ControlMessage.SpeechAudioAvailable());

        // Candidate must already be cleared after policy rejection.
        Assert.False(candidates.IsCandidateActive);

        vadIngress.OnSpeaking(this, new Core.Services.VadService.Models.VadSpeechEventArgs(
            Core.Services.VadService.Models.VadSpeechEventKind.Speaking,
            seg2,
            seg2,
            TimeSpan.FromMilliseconds(400)));
        _ = coordinator.HandleMessage(ControlMessage.SpeechAudioAvailable());
        await events.DrainAsync();

        // Assert: Rejected strictly once (no repeated spam on subsequent segments), alice remains in Thinking.
        Assert.Single(rejections);
        Assert.Equal(SpeakerRejectionStage.BargeIn, rejections[0].Stage);
        Assert.Equal(AssistantState.Thinking, stateStore.Current.ConversationState);
        Assert.Equal("alice", stateStore.Current.SessionFocusUserId);
    }

    [Fact]
    public void UtteranceSegmentBuffer_TryReadAdmittedDropsOlderUtterances_AndStaleAttachPreservesNewerEpoch()
    {
        // Arrange (dsh 5.1)
        var buffer = new UtteranceSegmentBuffer(capacity: 8);
        var u1 = new AudioSegment(1, 0, 320);
        var u2 = new AudioSegment(1, 320, 640);
        var e2 = new AudioSegment(2, 0, 320);

        Assert.True(buffer.TryWriteOrBuffer(1, utteranceId: 1, inSpeech: true, in u1, out _, out _, out _, out _));
        Assert.True(buffer.TryWriteOrBuffer(1, utteranceId: 2, inSpeech: true, in u2, out _, out _, out _, out _));

        // Act 1: Reading for utterance 2 MUST drop stale utterance 1 rather than returning it.
        Assert.True(buffer.HasDeferredFor(currentAdmissionEpoch: 1, maxUtteranceId: 2));
        Assert.True(buffer.TryReadAdmitted(currentAdmissionEpoch: 1, maxUtteranceId: 2, out AudioSegment read));
        Assert.Equal(u2, read);
        Assert.Equal(0, buffer.Count);

        // Act 2: Stale control-thread attach for epoch 1 MUST NOT discard buffered epoch 2 audio.
        Assert.True(buffer.TryWriteOrBuffer(2, utteranceId: 1, inSpeech: true, in e2, out _, out _, out _, out _));
        var sink = new RecordingAudioSegmentSink(maxAccepted: 8);
        Assert.True(buffer.AttachDirectSink(
            sink,
            ownerTurnId: 1,
            admissionEpoch: 1,
            utteranceId: 1,
            currentAdmissionEpoch: 2,
            currentUtteranceId: 1,
            inSpeech: true,
            sinkIsClosing: false));

        // Assert 2: Epoch 2 segment survived intact and sink was not attached to stale epoch.
        Assert.Empty(sink.Segments);
        Assert.False(buffer.HasDirectSink);
        Assert.Equal(1, buffer.Count);
        Assert.True(buffer.TryReadAdmitted(currentAdmissionEpoch: 2, maxUtteranceId: 1, out AudioSegment survived));
        Assert.Equal(e2, survived);
    }

    [Fact]
    public void SentenceSplitter_MaxCharsOne_PreservesUtf16SurrogatePairWithoutSplitting()
    {
        // Arrange (dsh 5.9)
        var splitter = new SentenceSplitter(minChars: 1, maxChars: 1);

        // Act
        IReadOnlyList<string> emitted = splitter.Push("\U00020000A");
        string? flushed = splitter.Flush();

        // Assert: Surrogate pair stays intact as a single scalar, never split into lone surrogates.
        Assert.Equal(["\U00020000"], emitted);
        Assert.Equal("A", flushed);
    }

    [Fact]
    public void SpeakerCompetitorBank_SameEpochDiscontinuity_ResetsRenderRingWithoutMixingPreAndPostGap()
    {
        // Arrange (dsh 5.15)
        var bank = new SpeakerCompetitorBank(maxPrototypes: 4, sampleRate: SampleRate, windowSamples: SampleRate, renderActiveRms: 0.01f);
        var scheduler = new CountingCompetitorScheduler();
        float[] halfWindow = Wave0TestHelpers.CreateSpeechWave(SampleRate / 2, amplitude: 0.25f);

        // Act: Feed 500ms, then feed 500ms with resetTimeline=true on the same streamEpoch=1.
        bank.ObserveRender(1, halfWindow, renderRms: 0.2f, playbackActive: true, scheduler, resetTimeline: false);
        bank.ObserveRender(1, halfWindow, renderRms: 0.2f, playbackActive: true, scheduler, resetTimeline: true);

        // Assert: Pre-gap audio was cleared, so render ring only holds 500ms (<1000ms) and did NOT schedule mixed extraction.
        Assert.Equal(0, scheduler.RenderScheduleCount);

        // Feeding another 500ms post-gap now fills a clean 1000ms window and schedules once.
        bank.ObserveRender(1, halfWindow, renderRms: 0.2f, playbackActive: true, scheduler, resetTimeline: false);
        Assert.Equal(1, scheduler.RenderScheduleCount);
    }

    [Fact]
    public void NearEndCaptureState_ReserveFeedAfterFinalizationClaimed_ReturnsNotHandled()
    {
        // Arrange (dsh 5.8)
        var state = new NearEndCaptureState();
        var origin = new NearEndCaptureState.SpeechOrigin(1, 0);
        state.Start(turnId: 7, streamEpoch: 1, firstFeedSample: 320, speechDurationMs: 200, preRollSource: "test", preRollSamples: 320, in origin);
        state.BeginDrain(streamEpoch: 1, endSampleExclusive: 320, hasDiscontinuity: false, timeoutSamples: 3200);
        Assert.True(state.TryClaimEndFinalization(out _, out _));

        // Act: Attempt to reserve a feed after finalization has already been claimed.
        var obs = new MainAudioObservation(
            Generation: 1,
            StreamEpoch: 1,
            StartSample: 320,
            EndSample: 640,
            HasDiscontinuity: false,
            TrackGeneration: 1);
        NearEndCaptureState.FeedDecision decision = state.ReserveFeed(in obs, currentGeneration: 1, currentStreamEpoch: 1);

        // Assert
        Assert.False(decision.Handled);
        Assert.False(decision.Reservation.IsValid);
    }

    [Fact]
    public void WakeupSessionGate_UnavailableSpeakerEvaluation_ReportsUnavailableReasonNotDefaultPending()
    {
        // Arrange (dsh 5.3)
        var clock = new ManualTimeProvider();
        using var stopSignal = new AssistantStopSignal();
        var context = new AssistantContext(Format16kMono, clock, NullLoggerFactory.Instance, new NoOpRuntimeTaskTracker(), stopSignal);
        var wakeup = new FakeWakeupService();
        var rejectingSession = new AlwaysFalseEvaluateSpeakerSession();
        var observer = new RecordingWakeupGateObserver();
        using var gate = new WakeupSessionGate(
            context,
            wakeup,
            preRollSamples: 4000,
            idleTimeout: TimeSpan.FromSeconds(10),
            speakerSession: rejectingSession,
            observer: observer);
        gate.Start();

        // Act: Feed audio, trigger wakeup on next feed, feed subsequent audio to evaluate speaker.
        float[] pcm = Wave0TestHelpers.CreateSpeechWave(1600);
        var header1 = new ProcessedCaptureHeader(new CaptureRange(1, 1, 1, 0, 1600, 0), SampleRate, 1, 0, false);
        wakeup.EmitOnNextFeed = true;
        _ = gate.OnAudio(in header1, pcm);
        var header2 = new ProcessedCaptureHeader(new CaptureRange(1, 2, 2, 1600, 3200, 100), SampleRate, 1, 0, false);
        _ = gate.OnAudio(in header2, pcm);

        // Assert: Observer received explicit Unavailable / NotReady instead of default Pending / None.
        Assert.Single(observer.Rejections);
        Assert.Equal(SpeakerVerificationStatus.Unavailable, observer.Rejections[0].Status);
        Assert.Equal(SpeakerVerificationReason.NotReady, observer.Rejections[0].Reason);
        Assert.Equal(
            SpeakerRejectionReason.Unavailable,
            SpeakerRejectionMapper.Map(observer.Rejections[0].Status, observer.Rejections[0].Reason));
    }

    [Fact]
    public async Task ControlChannel_DrainBeforeConsumerStart_RejectsWaitersAndSettlesProbeAdmissions_AndLoopStartThrows()
    {
        // Arrange (dsh 4.6)
        var probe = new VoiceAssistantBenchmarkProbe();
        using var channel = new ControlChannel(observer: probe);
        Assert.True(channel.TryEnqueueCritical(ControlMessage.BargeInConfirmed(1), trackInterruptionAdmission: true));
        Assert.False(probe.InterruptionAdmissionsSettled);

        ValueTask<ControlVerdict> queuedNormal = channel.EnqueueAsync(ControlMessage.TurnCompleted(1, false));

        // Act: Drain before consumer starts.
        await channel.DrainAndCloseIngressAsync();
        ControlVerdict verdict = await queuedNormal;

        // Assert: Queued waiter rejected, probe interruption admission settled, and attaching a loop now fails fast even without RequestStop.
        Assert.False(verdict.Accepted);
        Assert.True(probe.InterruptionAdmissionsSettled);

        var loop = new ControlLoop(channel, new NoopControlMessageHandler());
        Assert.Throws<InvalidOperationException>(() => loop.EnsureStarted());
    }

    [Fact]
    public void BargeInSessionCoordinator_ObserveEndpointSpeechEnded_ClearsPendingCandidateWithoutActiveCapture()
    {
        // Arrange (Round-2 P1-1: false-alarm VAD burst without active barge-in must clear HasPendingCandidate so echo learning resumes)
        var clock = new ManualTimeProvider();
        using var stopSignal = new AssistantStopSignal();
        var assistantContext = new AssistantContext(Format16kMono, clock, NullLoggerFactory.Instance, new NoOpRuntimeTaskTracker(), stopSignal);
        var stateStore = new StateStore();
        var audioBuffer = new AudioBuffer(SampleRate * 2);
        var candidates = new SpeechCandidateGate(
            new SpeechCandidateAccumulator(audioBuffer.Processed, 180, 0.01f, SampleRate, 1),
            new BargeInConfirmationSettings(180, 0.01f),
            listeningGate: null);
        var conversationView = new ActiveNearEndConversationView(stateStore, candidates);
        var recognition = new RecognitionPipeline(
            assistantContext,
            new FakeAsrService(),
            new BlockingPreviewRecognitionObserver(),
            audioBuffer.Processed,
            logger: NullLogger.Instance);
        var nearEnd = BargeInSessionCoordinator.Create(
            new VoiceAssistantBargeInOptions(),
            assistantContext,
            audioBuffer.Processed,
            conversationView,
            new ScriptedPlaybackBargeInDetector { TriggerInterrupt = false },
            new RecordingBargeInSessionObserver(),
            new RecognitionPipelineNearEndFeedAdapter(recognition),
            new FakePlaybackDucker(),
            logger: NullLogger.Instance);

        float[] pcm = Wave0TestHelpers.CreateSpeechWave(320);
        var seg = new AudioSegment(1, 0, 320);
        AudioWriteResult write = audioBuffer.Processed.Write(pcm, in seg);
        _ = nearEnd.ObserveRecognitionAudio(in seg, write.TimelineGeneration, hasDiscontinuity: false);

        // Act: Endpoint speech starts then ends with no active barge-in capture.
        nearEnd.ObserveEndpointSpeechStarted(seg);
        Assert.True(nearEnd.GetProcessingState().HasPendingCandidate);
        nearEnd.ObserveEndpointSpeechEnded();

        // Assert
        Assert.False(nearEnd.GetProcessingState().HasPendingCandidate);
    }

    [Fact]
    public async Task CaptureTurnFlow_HandleSpeechEnded_DrainsAllDeferredSegmentsBeyondBatchCap()
    {
        // Arrange (Round-2 P1-2: terminal HandleSpeechEnded must drain >MaxDrainSegmentsPerDispatch (8) segments during PendingSpeaker single-talk)
        var clock = new ManualTimeProvider();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        using var stopSignal = new AssistantStopSignal();
        var assistantContext = new AssistantContext(Format16kMono, clock, NullLoggerFactory.Instance, tasks, stopSignal);
        var stateStore = new StateStore();
        Assert.True(stateStore.TryAdvancePhase(LifecyclePhase.Starting, out _, out _));
        Assert.True(stateStore.TryAdvancePhase(LifecyclePhase.Running, out _, out AssistantSnapshot running));
        Assert.True(stateStore.TryCommitTurnState(running.TurnVersion, TurnState.Initial with
        {
            ConversationState = AssistantState.Idle,
            WakeMode = AssistantWakeMode.ContinuousConversation,
        }, out _, out _));

        var audioBuffer = new AudioBuffer(SampleRate * 4);
        var gate = new InputGate();
        gate.Open();
        var faults = new RuntimeFaultSignal(stateStore, gate, stopSignal, NullLogger.Instance);
        using var control = new ControlChannel();
        var runtime = new RuntimeContext(assistantContext, stateStore, audioBuffer, gate, faults, control);
        using var activeTurn = new ActiveTurnHolder();

        var options = new VoiceAssistantOptions();
        await using var userSlots = new UserSlotRegistry(
            runtime,
            options,
            voiceprintMode: true,
            [new AssistantUserProfile("alice", "Alice")],
            borrowedDefaultSession: null,
            new FakeConversationSessionFactory(),
            NullLogger.Instance);
        await userSlots.StartAsync(CancellationToken.None);

        await using var events = new AssistantEventDispatcher(new object(), stateStore, NullLogger.Instance, control, faults, userSlots, startWorker: true);
        var asr = new FakeAsrService();
        var recognition = new RecognitionPipeline(
            assistantContext,
            asr,
            new RecognitionRuntimeObserver(control, activeTurn, events),
            audioBuffer.Processed,
            logger: NullLogger.Instance);
        var startupGuard = new PlaybackStartupGuard(clock);
        var echoGuard = new PlaybackTextEchoGuard();
        var journal = new BargeInDecisionJournal(0, 0f, Format16kMono, NullLogger.Instance);
        var candidates = new SpeechCandidateGate(
            new SpeechCandidateAccumulator(audioBuffer.Processed, 180, 0.01f, SampleRate, 1),
            new BargeInConfirmationSettings(180, 0.01f),
            listeningGate: null);
        // Keep SingleTalk pending so VadIngressBridge buffers all speaking segments instead of attaching direct sink.
        var pendingSession = new ScriptedSpeakerCandidateSession(_ => new SpeakerVerificationResult(
            SpeakerVerificationStatus.Pending,
            Score: 0f,
            Threshold: 2f,
            StreamEpoch: 1,
            EvidenceStartSample: 0,
            EvidenceEndSampleExclusive: 0,
            Reason: SpeakerVerificationReason.None,
            ObservedWindows: 0,
            MatchedWindows: 0,
            RequiredMatches: 1));
        var speakerGate = new VadSpeakerGate(runtime, pendingSession, singleTalkEffective: true, NullLogger.Instance);
        var vadIngress = new VadIngressBridge(control, stateStore, nearEnd: null, speakerGate);
        var conversationView = new ActiveNearEndConversationView(stateStore, candidates);
        var captureRouter = new CaptureConversationRouter(
            runtime,
            new RecordingVadService(),
            wakeup: null,
            conversationView,
            startupGuard,
            vadIngress,
            nearEnd: null,
            NullLogger.Instance);
        var playbackConfig = PlaybackConfig.Create(Format16kMono, minSentenceChars: 1, preRollMs: 0, tailBufferMs: 0, startupGuardMs: 0);
        await using var playback = new PlaybackCoordinator(
            assistantContext,
            playbackConfig,
            new FakeTtsService(),
            new ControllableAudioOutput(),
            startupGuard,
            observer: null,
            logger: NullLogger.Instance);
        var responseHost = new ResponseRuntimeHost(runtime, activeTurn, events);
        var responses = new ResponseCoordinator(assistantContext, userSlots, playback, responseHost, NullLogger.Instance);
        await using var backgroundDelivery = new BackgroundDeliveryController(
            runtime,
            userSlots,
            responses,
            options,
            voiceprintMode: true,
            control,
            NullLogger.Instance);
        var coordinator = new TurnCoordinator(
            runtime,
            activeTurn,
            events,
            userSlots,
            backgroundDelivery,
            recognition,
            responses,
            playback,
            startupGuard,
            echoGuard,
            candidates,
            vadIngress,
            captureRouter,
            speakerGate,
            journal,
            options,
            identityRequired: true);

        const int totalSegments = 12;
        const int chunkSamples = 320;
        float[] pcm = Wave0TestHelpers.CreateSpeechWave(chunkSamples);
        for (int i = 0; i < totalSegments; i++)
        {
            var seg = new AudioSegment(1, i * chunkSamples, (i + 1) * chunkSamples);
            _ = audioBuffer.Processed.Write(pcm, in seg);
        }

        // Act: Start utterance, push 12 speaking segments into UtteranceSegmentBuffer, then dispatch SpeechEnded without intermediate drains.
        var firstSeg = new AudioSegment(1, 0, chunkSamples);
        vadIngress.OnSpeechStarted(this, new Core.Services.VadService.Models.VadSpeechEventArgs(
            Core.Services.VadService.Models.VadSpeechEventKind.SpeechStarted,
            firstSeg,
            firstSeg,
            TimeSpan.Zero));
        Assert.True(control.TryReadCriticalForTest(out ControlMessage startedMsg));
        _ = coordinator.HandleMessage(startedMsg);

        // Let ASR start, accept RecognitionStarted on the control plane while SingleTalk remains PendingSpeaker
        // so VadIngressBridge buffers all speaking segments in UtteranceSegmentBuffer instead of attaching a direct sink.
        await Wave0TestHelpers.WaitUntilAsync(() => asr.StartCount == 1, TimeSpan.FromSeconds(5));
        _ = coordinator.HandleMessage(ControlMessage.RecognitionStarted(1, "asr-1"));
        for (int i = 0; i < totalSegments; i++)
        {
            var seg = new AudioSegment(1, i * chunkSamples, (i + 1) * chunkSamples);
            vadIngress.OnSpeaking(this, new Core.Services.VadService.Models.VadSpeechEventArgs(
                Core.Services.VadService.Models.VadSpeechEventKind.Speaking,
                seg,
                seg,
                TimeSpan.FromMilliseconds((i + 1) * 20)));
        }

        var fullSeg = new AudioSegment(1, 0, totalSegments * chunkSamples);
        vadIngress.OnSpeechEnded(this, new Core.Services.VadService.Models.VadSpeechEventArgs(
            Core.Services.VadService.Models.VadSpeechEventKind.SpeechEnded,
            fullSeg,
            AudioSegment.Empty,
            TimeSpan.FromMilliseconds(totalSegments * 20)));

        ControlMessage endedMsg = default;
        while (control.TryReadCriticalForTest(out ControlMessage msg))
        {
            if (msg.Kind == ControlMessageKind.SpeechEnded)
                endedMsg = msg;
        }
        Assert.Equal(ControlMessageKind.SpeechEnded, endedMsg.Kind);
        _ = coordinator.HandleMessage(endedMsg);

        // Assert: ALL 12 segments (3840 samples) must be drained into RecognitionSession -> FakeAsrService, not truncated at 8 (2560 samples).
        int expectedSamples = totalSegments * chunkSamples;
        await Wave0TestHelpers.WaitUntilAsync(() => asr.FinishCount == 1, TimeSpan.FromSeconds(5));
        Assert.Equal(expectedSamples, asr.FedChunks.Sum(chunk => chunk.Length));
        control.FailAllPending();
        await tasks.CloseAndWaitForCompletionAsync().WaitAsync(TimeSpan.FromSeconds(5));
    }

    [Fact]
    public async Task RecognitionSession_DrainPendingPreviews_DoesNotLoseConcurrentPreviewAtExitBoundary()
    {
        // Arrange (Round-2 P1-3: concurrent TryPublishPreview while publisher holds _publishingPreview must be drained, never stranded)
        var track = new AudioTrack(SampleRate * 2);
        var clock = new ManualTimeProvider();
        var session = new RecognitionSession(turnId: 1, operationId: 1, track, clock);
        var observer = new FirstPublishBlockingRecognitionObserver();
        session.OpenPreview(observer);

        // Act: Start publishing preview #1 and block inside PublishUserSpeaking; enqueue preview #2 concurrently while publishing is active.
        Task publishFirst = Task.Run(() => session.TryPublishPreview(new AsrResult { Text = "第一段" }, observer));
        await observer.FirstPublishEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));

        session.TryPublishPreview(new AsrResult { Text = "第二段" }, observer);
        observer.ReleaseFirstPublish.TrySetResult();
        await publishFirst.WaitAsync(TimeSpan.FromSeconds(5));

        // Assert: Publisher must drain the queued second preview before releasing _publishingPreview.
        Assert.Equal(["第一段", "第二段"], observer.PublishedTexts);
    }

    [Fact]
    public async Task Bug09_BackgroundPreemption_AfterPlayAsyncNormalReturnBeforePublishCompleted_ClassifiesAsInterrupted()
    {
        // Arrange (Round-2 P1-4: cancellation after PlayAsync returns normally must not replay already-spoken background text)
        var clock = new ManualTimeProvider();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        using var stopSignal = new AssistantStopSignal();
        var assistantContext = new AssistantContext(Format16kMono, clock, NullLoggerFactory.Instance, tasks, stopSignal);
        var tts = new GateControlledTtsService();
        var audioOutput = new ControllableAudioOutput { AutoComplete = true };
        var startupGuard = new PlaybackStartupGuard(clock);
        var playbackConfig = PlaybackConfig.Create(Format16kMono, minSentenceChars: 1, preRollMs: 0, tailBufferMs: 0, startupGuardMs: 0);
        await using var playback = new PlaybackCoordinator(
            assistantContext,
            playbackConfig,
            tts,
            audioOutput,
            startupGuard,
            observer: null,
            logger: NullLogger.Instance);
        await playback.StartAsync(CancellationToken.None);

        var innerHost = new RecordingResponseSessionHost { CurrentTurnId = 1 };
        var preemptingHost = new PreemptOnPublishCompletedHost(innerHost);
        var resolver = new FakeResponseUserResolver(new ConversationResponseAdapter(new FakeConversationSession(), SampleRate, 1));
        var responses = new ResponseCoordinator(assistantContext, resolver, playback, preemptingHost, NullLogger.Instance);

        // Act: PlayAsync completes normally, then PublishPlaybackCompletedAsync is preempted by a Critical-lane barge-in.
        BackgroundTurnOutcome outcome = await responses.RunBackgroundTextTurnAsync(
            turnId: 1,
            operationId: 201,
            userId: "alice",
            text: "已完成播放的后台通知。",
            CancellationToken.None);

        // Assert: Classified as InterruptedDuringPlayback (never PreemptedBeforeSpeaking / requeued for replay).
        Assert.True(preemptingHost.PublishCompletedInvoked);
        Assert.Equal(BackgroundTurnOutcome.InterruptedDuringPlayback, outcome);
    }

    [Fact]
    public async Task UserSlotRegistry_SessionActivatedThrows_ReleasesAcquiredLease()
    {
        // Arrange (Round-2 P1-5: throwing SessionActivated subscriber must not leak _activeLeases)
        var clock = new ManualTimeProvider();
        var state = new StateStore();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        var session = new BackgroundOutputFakeSession();
        var runtime = TestContextFactory.CreateRuntimeContext(
            assistant: TestContextFactory.CreateAssistantContext(time: clock, tasks: tasks),
            state: state);
        await using var registry = new UserSlotRegistry(
            runtime,
            new VoiceAssistantOptions(),
            voiceprintMode: true,
            [new AssistantUserProfile("alice", "Alice")],
            borrowedDefaultSession: null,
            new SingleSessionTrackingFactory(session),
            NullLogger.Instance);
        registry.SessionActivated += (_, _) => throw new InvalidOperationException("Simulated subscriber failure.");
        await registry.StartAsync(CancellationToken.None);

        // Act & Assert
        await Assert.ThrowsAsync<InvalidOperationException>(() => registry.AcquireAdapterLeaseAsync("alice", CancellationToken.None).AsTask());
        Assert.Equal(0, registry.GetActiveLeaseCountForTest("alice"));
        await registry.StopAsync().WaitAsync(TimeSpan.FromSeconds(2));
        Assert.True(session.Disposed);
    }

    [Fact]
    public async Task UserSlotRegistry_StopAsyncLeaseWaitTimeout_DefersOwnedSessionDisposalUntilLeaseRelease()
    {
        // Arrange (Round-2 P2-4: 5s lease drain timeout must NOT dispose an owned session while an active lease is still held)
        var clock = new ManualTimeProvider();
        var state = new StateStore();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        var session = new FakeConversationSession();
        var runtime = TestContextFactory.CreateRuntimeContext(
            assistant: TestContextFactory.CreateAssistantContext(time: clock, tasks: tasks),
            state: state);
        await using var registry = new UserSlotRegistry(
            runtime,
            new VoiceAssistantOptions(),
            voiceprintMode: true,
            [new AssistantUserProfile("alice", "Alice")],
            borrowedDefaultSession: null,
            new SingleSessionTrackingFactory(session),
            NullLogger.Instance);
        await registry.StartAsync(CancellationToken.None);

        UserSlotLease lease = await registry.AcquireAdapterLeaseAsync("alice", CancellationToken.None);

        // Act: Start StopAsync, then advance ManualTimeProvider past the 5-second drain window while lease is still held.
        Task stopTask = registry.StopAsync();
        await Task.Delay(30);
        Assert.False(stopTask.IsCompleted);
        clock.Advance(TimeSpan.FromSeconds(6));
        await stopTask.WaitAsync(TimeSpan.FromSeconds(5));

        // Assert 1: StopAsync finished boundedly WITHOUT use-after-dispose of the still-leased owned session.
        Assert.False(session.Disposed);
        Assert.Equal(1, registry.GetActiveLeaseCountForTest("alice"));

        // Act 2 & Assert 2: Releasing the final lease triggers deferred disposal cleanly.
        lease.Dispose();
        await Wave0TestHelpers.WaitUntilAsync(() => session.Disposed, TimeSpan.FromSeconds(5));
        Assert.Equal(0, registry.GetActiveLeaseCountForTest("alice"));
    }

    [Fact]
    public void SpeakerCompetitorBank_SameEpochDiscontinuityOnSilentOrEmptyFrame_ResetsRenderAndEchoTimelines()
    {
        // Arrange (Round-2 P2-2: same-epoch discontinuity on silent/empty frame must reset both render ring and echo run)
        var bank = new SpeakerCompetitorBank(maxPrototypes: 4, sampleRate: SampleRate, windowSamples: SampleRate, renderActiveRms: 0.01f);
        var scheduler = new CountingCompetitorScheduler();
        float[] halfWindow = Wave0TestHelpers.CreateSpeechWave(SampleRate / 2, amplitude: 0.25f);
        float[] silentFrame = new float[320];

        // Feed 500ms of render + 500ms of pure echo.
        bank.ObserveRender(1, halfWindow, renderRms: 0.2f, playbackActive: true, scheduler, resetTimeline: false);
        bank.ObserveEchoQuality(new ResolvedNearEndQuality(1, 0, SampleRate / 2, 0.05f, false, true), playbackActive: true, scheduler);

        // Act: Discontinuity arrives on a silent frame (RenderRms=0 < renderActiveRms) AND via ResetTimeline().
        bank.ObserveRender(1, silentFrame, renderRms: 0f, playbackActive: true, scheduler, resetTimeline: true);

        // Feed another 500ms post-gap render + 500ms post-gap pure echo on the SAME streamEpoch=1.
        bank.ObserveRender(1, halfWindow, renderRms: 0.2f, playbackActive: true, scheduler, resetTimeline: false);
        bank.ObserveEchoQuality(
            new ResolvedNearEndQuality(1, SampleRate / 2, SampleRate, 0.05f, false, true),
            playbackActive: true,
            scheduler);

        // Assert: Neither render nor echo scheduled mixed pre+post gap extraction.
        Assert.Equal(0, scheduler.RenderScheduleCount);
        Assert.Equal(0, scheduler.EchoScheduleCount);

        // Feeding another 500ms completes clean post-gap 1000ms windows for both render and echo.
        bank.ObserveRender(1, halfWindow, renderRms: 0.2f, playbackActive: true, scheduler, resetTimeline: false);
        bank.ObserveEchoQuality(
            new ResolvedNearEndQuality(1, SampleRate, SampleRate + SampleRate / 2, 0.05f, false, true),
            playbackActive: true,
            scheduler);
        Assert.Equal(1, scheduler.RenderScheduleCount);
        Assert.Equal(1, scheduler.EchoScheduleCount);
    }

    [Fact]
    public async Task SpeakerCaptureSink_UsesPlaybackActivitySnapshotDuringSentenceGap()
    {
        // Arrange (Round-2 P2-3: SpeakerCaptureSink must sync PlaybackCoordinator.Activity.IsActive across TTS sentence gaps)
        var clock = new ManualTimeProvider();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        using var stopSignal = new AssistantStopSignal();
        var assistantContext = new AssistantContext(Format16kMono, clock, NullLoggerFactory.Instance, tasks, stopSignal);
        var tts = new GateControlledTtsService { BlockBeforeFirstChunk = true };
        var audioOutput = new ControllableAudioOutput { AutoComplete = false };
        var startupGuard = new PlaybackStartupGuard(clock);
        var playbackConfig = PlaybackConfig.Create(Format16kMono, minSentenceChars: 1, preRollMs: 0, tailBufferMs: 0, startupGuardMs: 0);
        await using var playback = new PlaybackCoordinator(
            assistantContext,
            playbackConfig,
            tts,
            audioOutput,
            startupGuard,
            observer: null,
            logger: NullLogger.Instance);
        await playback.StartAsync(CancellationToken.None);

        var speaker = new RecordingSpeakerVerifier();
        var sink = new SpeakerCaptureSink(speaker, playback);
        SpeechPlaybackHandle handle = await playback.EnqueueSpeechAsync("句间合成等待。", SpeechQueuePosition.Tail, CancellationToken.None);
        await tts.SynthesisEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));

        // Hardware queue is idle (IsPlaybackActive=false), while active request keeps Activity.IsActive=true.
        Assert.False(playback.IsPlaybackActive);
        Assert.True(playback.Activity.IsActive);

        // Act
        var frame = new IdentityCaptureFrame(
            new CaptureRange(1, 0, 0, 0, 320, 0),
            SampleRate,
            1,
            new float[320],
            HasDiscontinuity: false,
            FrontendFingerprint: "test");
        sink.OnIdentityCapture(in frame);

        // Assert
        Assert.Equal([true], speaker.PlaybackActiveHistory);
        playback.StopCurrentSpeech();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => handle.Completion);
    }

    [Theory]
    [InlineData(-0.01f)]
    [InlineData(1.01f)]
    [InlineData(float.NaN)]
    [InlineData(float.PositiveInfinity)]
    public void VoiceAssistantValidator_InvalidSpeakerSpeculativeDuckGain_ThrowsArgumentException(float invalidGain)
    {
        // Arrange (Round-2 P2-5)
        var options = new VoiceAssistantOptions();
        var tuning = new AssistantTuning
        {
            BargeIn = new BargeInTuning { SpeakerSpeculativeDuckGain = invalidGain },
        };

        // Act & Assert
        Assert.Throws<ArgumentException>(() => VoiceAssistantValidator.ValidateAllTuning(tuning, options, nameof(tuning)));
    }

    [Fact]
    public void Bug15_TurnStateMachine_TryReturnToIdleWithFocusRestore_RestoresPriorSessionFocus()
    {
        // Arrange (dsh 4.1: rollback after Step-5 focus switch must restore prior owner focus instead of stranding failed barge-in user)
        TurnState speakingAlice = TurnState.Initial with
        {
            TurnId = 1,
            NextTurnOrdinal = 2,
            ConversationState = AssistantState.Speaking,
            WakeMode = AssistantWakeMode.ContinuousConversation,
            ActiveUserId = "alice",
            SessionFocusUserId = "alice",
        };
        Assert.True(TurnStateMachine.TryAcceptPlaybackBargeIn(
            speakingAlice,
            ownerTurnId: 1,
            newTurnId: 2,
            out TurnState listeningBob,
            activeUserId: "bob",
            TurnUserAuthSource.BargeInVoiceprint));
        Assert.Equal("bob", listeningBob.SessionFocusUserId);

        // Act
        Assert.True(TurnStateMachine.TryReturnToIdle(
            listeningBob,
            turnId: 2,
            out TurnState rolledBack,
            restoreSessionFocus: true,
            restoredSessionFocusUserId: "alice"));

        // Assert
        Assert.Equal(AssistantState.Idle, rolledBack.ConversationState);
        Assert.Null(rolledBack.ActiveUserId);
        Assert.Equal("alice", rolledBack.SessionFocusUserId);
    }

    private sealed class BlockingPreviewRecognitionObserver : IRecognitionObserver
    {
        private readonly Lock _sync = new();
        private readonly List<string> _texts = [];

        public TaskCompletionSource PublishEntered { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);
        public TaskCompletionSource ReleasePublish { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);
        public IReadOnlyList<string> PublishedTexts { get { lock (_sync) return [.. _texts]; } }

        public Task<bool> PublishRecognitionStartedAsync(long turnId, long operationId, string providerSessionId, CancellationToken cancellationToken)
            => Task.FromResult(true);
        public Task PublishRecognitionFailedAsync(RecognitionOutcome outcome, CancellationToken cancellationToken) => Task.CompletedTask;
        public void OnAudioSnapshotCaptured(long turnId, ReadOnlyMemory<float> samples) { }
        public bool TryResolvePreviewSpeaker(long turnId, out AssistantUserIdentity speaker)
        {
            speaker = new AssistantUserIdentity("default", "Default", null, false);
            return true;
        }

        public void PublishUserSpeaking(long turnId, UserSpeakingEventArgs args)
        {
            PublishEntered.TrySetResult();
            if (!ReleasePublish.Task.Wait(TimeSpan.FromSeconds(5)))
                throw new TimeoutException("Test did not release PublishUserSpeaking.");
            lock (_sync)
                _texts.Add(args.Text);
        }
    }

    private sealed class GateControlledTtsService : IStreamingTtsService
    {
        public int OutputSampleRate => SampleRate;
        public int OutputChannels => 1;
        public bool BlockBeforeFirstChunk { get; set; }
        public bool BlockAfterFirstChunk { get; set; }
        public TaskCompletionSource SynthesisEntered { get; private set; } = new(TaskCreationOptions.RunContinuationsAsynchronously);
        public TaskCompletionSource FirstChunkYielded { get; private set; } = new(TaskCreationOptions.RunContinuationsAsynchronously);

        public void Reset()
        {
            BlockBeforeFirstChunk = false;
            BlockAfterFirstChunk = false;
            SynthesisEntered = new(TaskCreationOptions.RunContinuationsAsynchronously);
            FirstChunkYielded = new(TaskCreationOptions.RunContinuationsAsynchronously);
        }

        public IReadOnlyList<TtsVoice> ListVoices() => [new TtsVoice { Name = "test" }];
        public TtsVoice? GetDefaultVoice() => new TtsVoice { Name = "test" };
        public Task<TtsResult> SynthesizeAsync(string text, TtsSynthesisOptions? options = null, CancellationToken ct = default)
            => Task.FromResult(new TtsResult { Samples = new float[320], SampleRate = SampleRate, Channels = 1, Voice = "test" });

        public async IAsyncEnumerable<TtsAudioChunk> SynthesizeStreamAsync(
            string text,
            TtsSynthesisOptions? options = null,
            [EnumeratorCancellation] CancellationToken ct = default)
        {
            SynthesisEntered.TrySetResult();
            if (BlockBeforeFirstChunk)
                await Task.Delay(Timeout.InfiniteTimeSpan, ct).ConfigureAwait(false);

            yield return new TtsAudioChunk
            {
                Samples = new float[320],
                SampleRate = SampleRate,
                Channels = 1,
                IsFinal = !BlockAfterFirstChunk,
                EmittedSeconds = 0.02,
            };
            FirstChunkYielded.TrySetResult();

            if (BlockAfterFirstChunk)
                await Task.Delay(Timeout.InfiniteTimeSpan, ct).ConfigureAwait(false);
        }

        public void Dispose() { }
    }

    private sealed class SingleSessionTrackingFactory(IConversationSession session) : IConversationSessionFactory
    {
        public ValueTask<IConversationSession> CreateSessionAsync(ConversationUser user, CancellationToken cancellationToken = default)
            => ValueTask.FromResult(session);
    }

    private sealed class BackgroundOutputFakeSession : IConversationSession, IConversationBackgroundOutput
    {
        public string ConversationId => "bg-fake";
        public bool Disposed { get; private set; }
        public Task StartAsync(CancellationToken cancellationToken = default) => Task.CompletedTask;
        public Task StopAsync() => Task.CompletedTask;
        public async IAsyncEnumerable<ConversationEvent> StreamAsync(
            ConversationRequest request,
            [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            await Task.CompletedTask;
            yield break;
        }
        public async IAsyncEnumerable<ConversationBackgroundMessage> ReadBackgroundMessagesAsync(
            [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            await Task.CompletedTask;
            yield break;
        }
        public ValueTask DisposeAsync()
        {
            Disposed = true;
            return ValueTask.CompletedTask;
        }
    }

    private sealed class CountingCompetitorScheduler : ICompetitorExtractionScheduler
    {
        public int RenderScheduleCount { get; private set; }
        public int EchoScheduleCount { get; private set; }
        public void ScheduleRenderCompetitor(long streamEpoch, float[] rentedSamples, int length)
        {
            RenderScheduleCount++;
            System.Buffers.ArrayPool<float>.Shared.Return(rentedSamples);
        }
        public void ScheduleEchoCompetitor(long streamEpoch, long startSample, long endSampleExclusive) => EchoScheduleCount++;
    }

    private sealed class FirstPublishBlockingRecognitionObserver : IRecognitionObserver
    {
        private readonly Lock _sync = new();
        private readonly List<string> _texts = [];
        private int _calls;

        public TaskCompletionSource FirstPublishEntered { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);
        public TaskCompletionSource ReleaseFirstPublish { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);
        public IReadOnlyList<string> PublishedTexts { get { lock (_sync) return [.. _texts]; } }

        public Task<bool> PublishRecognitionStartedAsync(long turnId, long operationId, string providerSessionId, CancellationToken cancellationToken)
            => Task.FromResult(true);
        public Task PublishRecognitionFailedAsync(RecognitionOutcome outcome, CancellationToken cancellationToken) => Task.CompletedTask;
        public void OnAudioSnapshotCaptured(long turnId, ReadOnlyMemory<float> samples) { }
        public bool TryResolvePreviewSpeaker(long turnId, out AssistantUserIdentity speaker)
        {
            speaker = new AssistantUserIdentity("default", "Default", null, false);
            return true;
        }

        public void PublishUserSpeaking(long turnId, UserSpeakingEventArgs args)
        {
            if (Interlocked.Increment(ref _calls) == 1)
            {
                FirstPublishEntered.TrySetResult();
                if (!ReleaseFirstPublish.Task.Wait(TimeSpan.FromSeconds(5)))
                    throw new TimeoutException("Test did not release first PublishUserSpeaking.");
            }
            lock (_sync)
                _texts.Add(args.Text);
        }
    }

    private sealed class PreemptOnPublishCompletedHost(RecordingResponseSessionHost inner) : Capabilities.Response.Contracts.IResponseSessionHost
    {
        public bool PublishCompletedInvoked { get; private set; }

        public bool IsCurrentOperation(long turnId, long operationId) => inner.IsCurrentOperation(turnId, operationId);
        public bool TryAcquireOperationToken(long turnId, long operationId, out IDisposable? lease, out CancellationToken turnToken)
            => inner.TryAcquireOperationToken(turnId, operationId, out lease, out turnToken);
        public ValueTask<bool> TryTransitionToSpeakingAsync(long turnId, long operationId, CancellationToken cancellationToken)
            => inner.TryTransitionToSpeakingAsync(turnId, operationId, cancellationToken);
        public bool TryPublishTextDelta(long turnId, long operationId, ResponseTextDeltaEventArgs args)
            => inner.TryPublishTextDelta(turnId, operationId, args);
        public ValueTask PublishResponseGeneratedAsync(long turnId, long operationId, string text, CancellationToken cancellationToken)
            => inner.PublishResponseGeneratedAsync(turnId, operationId, text, cancellationToken);
        public ValueTask PublishResponseTerminatedAsync(long turnId, long operationId, bool isFailure)
            => inner.PublishResponseTerminatedAsync(turnId, operationId, isFailure);
        public ValueTask PublishPlaybackCompletedAsync(
            long turnId,
            long operationId,
            string spokenText,
            TimeSpan duration,
            CancellationToken cancellationToken)
        {
            PublishCompletedInvoked = true;
            _ = inner.CancelTurn(turnId);
            throw new OperationCanceledException("Simulated Critical-lane preemption before PublishPlaybackCompletedAsync.");
        }
    }

    private sealed class RecordingSpeakerVerifier : ISpeakerVerifier
    {
        public List<bool> PlaybackActiveHistory { get; } = [];
        public IdentityCaptureDescriptor Descriptor => new("test", SampleRate, 1, "post-aec", "none", "none", "none", "test");
        public SpeakerDecisionPolicy Policy => throw new NotSupportedException();
        public AudioRetentionRequirement RetentionRequirement => new(0);
        public IReadOnlyList<AssistantUserProfile> EnrolledUsers => [];
        public string? ConditioningModelId => null;
        public string? ConditioningModelDigest => null;
        public bool TryGetConditioningEmbedding(string userId, out ReadOnlyMemory<float> embedding)
        {
            embedding = ReadOnlyMemory<float>.Empty;
            return false;
        }
        public void Start() { }
        public Task StopAsync(CancellationToken cancellationToken = default) => Task.CompletedTask;
        public void ResetEchoCompetitors() { }
        public void SetPlaybackActive(bool active) => PlaybackActiveHistory.Add(active);
        public void OnIdentityCapture(in IdentityCaptureFrame frame) { }
        public void ObserveNearEndQuality(in ResolvedNearEndQuality quality) { }
        public void ObserveLinearAecAudio(long streamEpoch, long startSample, long endSampleExclusive, ReadOnlySpan<float> audio, bool isConverged) { }
        public SpeakerCandidateId NewCandidateId() => new(1);
        public TimeSpan GetInferenceTimeout(SpeakerVerificationPurpose purpose) => TimeSpan.FromSeconds(1);
        public void Cancel(SpeakerCandidateId candidateId) { }
        public SpeakerVerificationResult Evaluate(in SpeakerEvidenceQuery query) => default;
        public Task<SpeakerVerificationResult> WaitForDecisionAsync(
            SpeakerEvidenceQuery query,
            TimeSpan timeout,
            CancellationToken cancellationToken = default) => Task.FromResult(default(SpeakerVerificationResult));
        public Task? EvidenceChanged => null;
        public void Dispose() { }
    }

    private sealed class AlwaysFalseEvaluateSpeakerSession : CoreDomain.Contracts.ISpeakerCandidateSession
    {
        public bool IsActive => false;
        public SpeakerVerificationPurpose? ActivePurpose => null;
        public SpeakerCandidateId CandidateId => default;
        public long OwnerTurnId => 0;
        public int EnrolledUserCount => 1;
        public string? SingleEnrolledUserId => "alice";
        public Task? EvidenceChanged => null;
        public bool IsEnrolledUser(string userId) => userId == "alice";
        public SpeakerCandidateId NewCandidateId() => new(1);
        public long Begin(SpeakerVerificationPurpose purpose, long ownerTurnId = 0) => 1;
        public long BeginDeferred(SpeakerCandidateId candidateId, in SpeakerCandidateAnchor anchor, out SpeakerCandidateRetirement retirement)
        {
            retirement = SpeakerCandidateRetirement.None;
            return 1;
        }
        public long UpsertAnchored(in SpeakerCandidateAnchor anchor) => 1;
        public void Reset() { }
        public SpeakerCandidateRetirement ResetDeferred(bool cancelCandidate = true) => SpeakerCandidateRetirement.None;
        public void ExecuteRetirement(in SpeakerCandidateRetirement retirement) { }
        public bool TryCloseIfCurrent(long generation) => false;
        public bool IsCurrent(long generation) => false;
        public bool TryGetCurrentGeneration(out long generation) { generation = 0; return false; }
        public bool TryGetSnapshot(long generation, out SpeakerCandidateSnapshot snapshot) { snapshot = default; return false; }
        public bool TryExtendRange(long generation, long streamEpoch, long endSampleExclusive, bool hasDiscontinuity, out bool invalidFrame)
        {
            invalidFrame = false;
            return false;
        }
        public bool TryExtendContiguousRange(long generation, long streamEpoch, long startSample, long endSampleExclusive, out bool rangeInvalid)
        {
            rangeInvalid = false;
            return false;
        }
        public void MarkStrongUpstreamEvidence(long generation) { }
        public void TryMarkInputComplete(long streamEpoch, long endSampleExclusive) { }
        public bool TryCompleteInput(out long generation, out SpeakerVerificationPurpose purpose, out bool hasRange, out SpeakerEvidenceQuery query)
        {
            generation = 0;
            purpose = default;
            hasRange = false;
            query = default;
            return false;
        }
        public bool TryEvaluate(long generation, out SpeakerCandidateEvaluation evaluation, bool enforceCompleteBudget = false)
        {
            evaluation = default;
            return false;
        }
        public bool TryStartStreamingWait(
            long generation,
            Task updateSignal,
            TimeSpan initialRemaining,
            CancellationToken linkedToken,
            out Task<SpeakerCandidateEvaluation?> waitTask)
        {
            waitTask = null!;
            return false;
        }
        public bool TryStartCompletionWait(long generation, CancellationToken linkedToken, out Task<SpeakerCandidateEvaluation?> waitTask)
        {
            waitTask = null!;
            return false;
        }
    }

    private sealed class NoopControlMessageHandler : IControlMessageHandler
    {
        public ControlVerdict HandleMessage(ControlMessage message) => new(Accepted: true, StateChanged: false);
        public void HandleTerminalFault(AssistantFailure failure) { }
    }
}
