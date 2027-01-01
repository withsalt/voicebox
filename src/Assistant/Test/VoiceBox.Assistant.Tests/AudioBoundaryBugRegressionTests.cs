using System.Collections.Concurrent;
using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Capabilities.AudioFrontend.Adapters;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Contracts;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Controllers;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Models;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Policies;
using VoiceBox.Assistant.Capabilities.BargeIn.Session.Contracts;
using VoiceBox.Assistant.Capabilities.BargeIn.Session.Controllers;
using VoiceBox.Assistant.Capabilities.BargeIn.Session.Models;
using VoiceBox.Assistant.Capabilities.Playback.Controllers;
using VoiceBox.Assistant.Capabilities.Playback.Models;
using VoiceBox.Assistant.Capabilities.Recognition.Controllers;
using VoiceBox.Assistant.Capabilities.Response.Controllers;
using VoiceBox.Assistant.Capabilities.Speaker.Contracts;
using VoiceBox.Assistant.Capabilities.Speaker.Diagnostics;
using VoiceBox.Assistant.Capabilities.Speaker.Policies;
using VoiceBox.Assistant.Capabilities.Speaker.State;
using VoiceBox.Assistant.Capabilities.Speaker.Streaming;
using VoiceBox.Assistant.Capabilities.TurnBoundary.Buffering;
using VoiceBox.Assistant.Capabilities.TurnBoundary.Controllers;
using VoiceBox.Assistant.Capabilities.TurnBoundary.Models;
using VoiceBox.Assistant.Capabilities.TurnBoundary.Policies;
using VoiceBox.Assistant.Capabilities.Wakeup.Controllers;
using VoiceBox.Assistant.Capabilities.Wakeup.Models;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.CoreDomain.Configuration;
using VoiceBox.Assistant.CoreDomain.Context;
using VoiceBox.Assistant.CoreDomain.Contracts;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Assistant.CoreDomain.State;
using VoiceBox.Assistant.Runtime.AudioPipeline;
using VoiceBox.Assistant.Runtime.Context;
using VoiceBox.Assistant.Runtime.Control;
using VoiceBox.Assistant.Runtime.Diagnostics;
using VoiceBox.Assistant.Runtime.Events;
using VoiceBox.Assistant.Runtime.Users;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.VadService.Models;
using VoiceBox.Core.Services.WakeupService;
using VoiceBox.Core.Services.WakeupService.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class AudioBoundaryBugRegressionTests
{
    private const int SampleRate = 16000;
    private static readonly PcmFormat Format16kMono = new(SampleRate, 1);

    // =========================================================================
    // B-01: RenderAwarePlaybackBargeInDetector 复位后 360ms 致盲与 decisionEnabled 闪烁断层
    // =========================================================================

    [Fact]
    public void RenderAwareDetector_AfterResetStream_AllowsImmediateInterruptWithout360msBlindWindow()
    {
        // Arrange
        const int hop = 320;
        using var dtd = new DeterministicDtdService(nearEnd: true, probability: 0.92f) { SkipFirstFrame = false };
        using var detector = new RenderAwarePlaybackBargeInDetector(new VoiceAssistantBargeInOptions(), dtd, new ManualTimeProvider());
        float[] render = CreateSine(hop, 300f, 0.12f);
        float[] near = CreateSine(hop, 820f, 0.25f);
        float[] mic = Mix(render, 0.5f, near);

        // Act 1: 第 1 轮播报并调用 ResetStream()（模拟首轮 StartAsync 或第 2 轮新播报复位）。
        for (int i = 0; i < 6; i++)
        {
            long ticks = (i + 1) * TimeSpan.TicksPerMillisecond * 20;
            var frame = new DuplexAudioFrame(i + 1, ticks, SampleRate, 1, hop, true, render, mic, mic, near, StreamEpoch: 1, StartSample: i * hop);
            detector.Push(in frame, new RenderDelayHint(0, ticks, IsStable: true), decisionEnabled: true);
        }

        detector.ResetStream();

        // Act 2: 复位后立即送入 12 hop (240ms < 360ms 窗口，但 >= 180ms 门限)，首帧不得被毒丸标志致盲。
        for (int i = 0; i < 12; i++)
        {
            long ticks = (i + 10) * TimeSpan.TicksPerMillisecond * 20;
            var frame = new DuplexAudioFrame(i + 10, ticks, SampleRate, 1, hop, true, render, mic, mic, near, StreamEpoch: 2, StartSample: i * hop);
            detector.Push(in frame, new RenderDelayHint(0, ticks, IsStable: true), decisionEnabled: true);
        }

        BargeInDecision decision = detector.GetRecentDecision(TimeSpan.FromMilliseconds(360), minDurationMs: 180, minRms: 0.03f);

        // Assert
        Assert.Equal(BargeInAction.Interrupt, decision.Action);
        Assert.NotEqual("capture-timeline-discontinuity", decision.Reason);
        Assert.True(decision.AcceptedDurationMs >= 180, $"Expected >=180ms accepted after ResetStream, got {decision.AcceptedDurationMs}ms.");
    }

    [Fact]
    public void RenderAwareDetector_DecisionEnabledPausedAndResumed_ResetsWindowWithoutDiscontinuityPoisoning()
    {
        // Arrange
        const int hop = 320;
        using var dtd = new DeterministicDtdService(nearEnd: true, probability: 0.92f) { SkipFirstFrame = false };
        using var detector = new RenderAwarePlaybackBargeInDetector(new VoiceAssistantBargeInOptions(), dtd, new ManualTimeProvider());
        float[] render = CreateSine(hop, 300f, 0.12f);
        float[] near = CreateSine(hop, 820f, 0.25f);
        float[] mic = Mix(render, 0.5f, near);

        // Act: 连续单流上 decisionEnabled 经历 true(6 hop) -> false(6 hop) -> true(10 hop)。
        for (int i = 0; i < 22; i++)
        {
            bool decisionEnabled = i < 6 || i >= 12;
            long ticks = (i + 1) * TimeSpan.TicksPerMillisecond * 20;
            var frame = new DuplexAudioFrame(i + 1, ticks, SampleRate, 1, hop, true, render, mic, mic, near, StreamEpoch: 1, StartSample: i * hop);
            detector.Push(in frame, new RenderDelayHint(0, ticks, IsStable: true), decisionEnabled: decisionEnabled);
        }

        BargeInDecision decision = detector.GetRecentDecision(TimeSpan.FromMilliseconds(360), minDurationMs: 180, minRms: 0.03f);

        // Assert: 恢复决策后旧窗已清空，不会将暂停间隙误判为 capture-timeline-discontinuity。
        Assert.Equal(BargeInAction.Interrupt, decision.Action);
        Assert.NotEqual("capture-timeline-discontinuity", decision.Reason);
        Assert.InRange(decision.FrameCount, 9, 10);
    }

    // =========================================================================
    // B-02: InSessionWakeup 拒收保触发帧不丢连续流 + 接纳原子入队不乱序
    // =========================================================================

    [Fact]
    public async Task CaptureConversationRouter_InSessionWakeupRejectedDuringSpeech_PreservesTriggerFrameAndNoDiscontinuity()
    {
        // Arrange
        var clock = new ManualTimeProvider();
        using var stopSignal = new AssistantStopSignal();
        using var control = new ControlChannel();
        var state = new StateStore();
        Assert.True(state.TryAdvancePhase(LifecyclePhase.Starting, out _, out _));
        Assert.True(state.TryAdvancePhase(LifecyclePhase.Running, out _, out _));
        var tasks = new TrackingRuntimeTaskTracker();
        var assistant = TestContextFactory.CreateAssistantContext(time: clock, format: Format16kMono, tasks: tasks, stopSignal: stopSignal);
        var runtime = TestContextFactory.CreateRuntimeContext(assistant: assistant, state: state, control: control, stopSignal: stopSignal);
        runtime.InputGate.Open();

        using var wakeupService = new ControllableWakeupService();
        using var wakeupGate = new WakeupSessionGate(
            runtime.Assistant,
            wakeupService,
            preRollSamples: 4000,
            idleTimeout: TimeSpan.FromSeconds(30),
            speakerLeadInMs: 50,
            logger: NullLogger.Instance);
        wakeupGate.Start();

        var vad = new RecordingVadService();
        var speakerGate = new VadSpeakerGate(runtime, session: null, singleTalkEffective: false, NullLogger.Instance);
        var ingress = new VadIngressBridge(control, state, nearEnd: null, speakerGate);
        var conversation = CreateConversationView(state, runtime.AudioBuffer.Processed);
        var startupGuard = new PlaybackStartupGuard(clock);
        var router = new CaptureConversationRouter(runtime, vad, wakeupGate, conversation, startupGuard, ingress, nearEnd: null, NullLogger.Instance);

        // 先通过一次正常唤醒进入 ContinuousConversation，并消费初始唤醒控制消息。
        float[] initPcm = CreateConstant(1600, 0.05f);
        PushProcessed(router, runtime.AudioBuffer, seq: 1, epoch: 1, start: 0, initPcm);
        wakeupService.ArmWakeupOnNextFeed("你好小智", startTimeMs: 0, durationMs: 80);
        PushProcessed(router, runtime.AudioBuffer, seq: 2, epoch: 1, start: 1600, initPcm);
        await tasks.DrainAllAsync(TimeSpan.FromSeconds(5));
        while (control.TryReadCriticalForTest(out _)) { }
        Assert.Equal(AssistantWakeMode.ContinuousConversation, wakeupGate.Mode);

        int resetsBefore = vad.ResetCount;
        vad.FedChunks.Clear();

        // Act: 连续送入 5 帧 [3200..4800)；在第 3 帧 [3840..4160) 触发 InSessionWakeup，紧接送第 4 帧并由控制面拒收，再送第 5 帧。
        PushProcessed(router, runtime.AudioBuffer, seq: 3, epoch: 1, start: 3200, CreateConstant(320, 0.1f));
        PushProcessed(router, runtime.AudioBuffer, seq: 4, epoch: 1, start: 3520, CreateConstant(320, 0.2f));

        wakeupService.ArmWakeupOnNextFeed("你好小智", startTimeMs: 200, durationMs: 80);
        PushProcessed(router, runtime.AudioBuffer, seq: 5, epoch: 1, start: 3840, CreateConstant(320, 0.3f));
        PushProcessed(router, runtime.AudioBuffer, seq: 6, epoch: 1, start: 4160, CreateConstant(320, 0.4f));

        Assert.True(control.TryReadCriticalForTest(out ControlMessage wakeupMsg));
        Assert.Equal(ControlMessageKind.WakeupObserved, wakeupMsg.Kind);
        Assert.True(wakeupMsg.OperationId > 0);
        router.CancelPendingInSessionWakeup(wakeupMsg.OperationId);

        PushProcessed(router, runtime.AudioBuffer, seq: 7, epoch: 1, start: 4480, CreateConstant(320, 0.5f));
        await tasks.DrainAllAsync(TimeSpan.FromSeconds(5));

        // Assert: 触发帧 [3840..4160) 与后续帧完整保序送入 VAD，零断层、零额外 VAD Reset。
        Assert.Equal(resetsBefore, vad.ResetCount);
        (AudioSegment Segment, float FirstSample)[] fed = vad.FedChunks.ToArray();
        Assert.Equal(5, fed.Length);
        Assert.Equal((new AudioSegment(1, 3200, 3520), 0.1f), fed[0]);
        Assert.Equal((new AudioSegment(1, 3520, 3840), 0.2f), fed[1]);
        Assert.Equal((new AudioSegment(1, 3840, 4160), 0.3f), fed[2]);
        Assert.Equal((new AudioSegment(1, 4160, 4480), 0.4f), fed[3]);
        Assert.Equal((new AudioSegment(1, 4480, 4800), 0.5f), fed[4]);
    }

    [Fact]
    public async Task CaptureConversationRouter_CompleteInSessionWakeup_ConcurrentLiveFramesNeverReorderBeforeReplay()
    {
        // Arrange
        var clock = new ManualTimeProvider();
        using var stopSignal = new AssistantStopSignal();
        using var control = new ControlChannel();
        var state = new StateStore();
        Assert.True(state.TryAdvancePhase(LifecyclePhase.Starting, out _, out _));
        Assert.True(state.TryAdvancePhase(LifecyclePhase.Running, out _, out _));
        var tasks = new TrackingRuntimeTaskTracker();
        var assistant = TestContextFactory.CreateAssistantContext(time: clock, format: Format16kMono, tasks: tasks, stopSignal: stopSignal);
        var runtime = TestContextFactory.CreateRuntimeContext(assistant: assistant, state: state, control: control, stopSignal: stopSignal);
        runtime.InputGate.Open();

        using var wakeupService = new ControllableWakeupService();
        using var wakeupGate = new WakeupSessionGate(
            runtime.Assistant,
            wakeupService,
            preRollSamples: 4000,
            idleTimeout: TimeSpan.FromSeconds(30),
            speakerLeadInMs: 50,
            logger: NullLogger.Instance);
        wakeupGate.Start();

        using var insideReset = new ManualResetEventSlim(false);
        using var allowReset = new ManualResetEventSlim(false);
        var vad = new RecordingVadService();
        var speakerGate = new VadSpeakerGate(runtime, session: null, singleTalkEffective: false, NullLogger.Instance);
        var ingress = new VadIngressBridge(control, state, nearEnd: null, speakerGate);
        var conversation = CreateConversationView(state, runtime.AudioBuffer.Processed);
        var startupGuard = new PlaybackStartupGuard(clock);
        var router = new CaptureConversationRouter(runtime, vad, wakeupGate, conversation, startupGuard, ingress, nearEnd: null, NullLogger.Instance);

        float[] initPcm = CreateConstant(1600, 0.05f);
        PushProcessed(router, runtime.AudioBuffer, seq: 1, epoch: 1, start: 0, initPcm);
        wakeupService.ArmWakeupOnNextFeed("你好小智", startTimeMs: 0, durationMs: 80);
        PushProcessed(router, runtime.AudioBuffer, seq: 2, epoch: 1, start: 1600, initPcm);
        await tasks.DrainAllAsync(TimeSpan.FromSeconds(5));
        while (control.TryReadCriticalForTest(out _)) { }

        // 让下一次重放 Reset 暂停，验证并发到达的实时帧严格排在 Replay + trailing 之后。
        vad.FedChunks.Clear();
        vad.PauseOnResetIndex = vad.ResetCount + 1;
        vad.PauseInsideResetNumberReached = insideReset;
        vad.AllowResetContinue = allowReset;

        // Act: 送入 [3200..6400) 并在本帧触发 InSessionWakeup (wake=[3200..4480), replay=[5440..6400))，
        // 暂存尾随帧 [6400..6720)，确认接纳后立即并发送入实时帧 [6720..7040)。
        wakeupService.ArmWakeupOnNextFeed("你好小智", startTimeMs: 0, durationMs: 80);
        PushProcessed(router, runtime.AudioBuffer, seq: 3, epoch: 1, start: 3200, CreateConstant(3200, 0.3f));
        PushProcessed(router, runtime.AudioBuffer, seq: 4, epoch: 1, start: 6400, CreateConstant(320, 0.4f));

        Assert.True(control.TryReadCriticalForTest(out ControlMessage wakeupMsg));
        var dec = (WakeupAudioDecision)wakeupMsg.Payload!;
        Assert.Equal(new AudioSegment(1, 5440, 6400), dec.ReplaySegment);
        long muteToken = ingress.ResetAfterWakeupInterrupt(muteUntilWakeupReplay: true);
        router.CompleteInSessionWakeup(
            wakeupMsg.OperationId,
            dec.ReplaySegment,
            dec.WakeAnchor,
            replayToken: muteToken,
            wakeupUserId: dec.MatchedUserId,
            wakeupKeyword: dec.Wakeup!.Keyword,
            wakeupDuration: TimeSpan.FromMilliseconds(dec.Wakeup.DurationMs),
            wakeEndSample: dec.WakeEndSample,
            wakeupGeneration: dec.WakeupGeneration,
            postWakeGuardEndSample: dec.PostWakeGuardEndSample);

        try
        {
            Assert.True(insideReset.Wait(TimeSpan.FromSeconds(5)));
            PushProcessed(router, runtime.AudioBuffer, seq: 5, epoch: 1, start: 6720, CreateConstant(320, 0.5f));
        }
        finally
        {
            allowReset.Set();
        }
        await tasks.DrainAllAsync(TimeSpan.FromSeconds(5));

        // Assert: 严格顺序 Replay [5440..6400) -> 尾随帧 [6400..6720) -> 并发实时帧 [6720..7040)，且无多余不连续复位。
        (AudioSegment Segment, float FirstSample)[] fed = vad.FedChunks.ToArray();
        Assert.Equal(3, fed.Length);
        Assert.Equal((new AudioSegment(1, 5440, 6400), 0.3f), fed[0]);
        Assert.Equal((new AudioSegment(1, 6400, 6720), 0.4f), fed[1]);
        Assert.Equal((new AudioSegment(1, 6720, 7040), 0.5f), fed[2]);
        Assert.Equal(vad.PauseOnResetIndex, vad.ResetCount);
    }

    // =========================================================================
    // B-03: post-AEC 等待解耦、停更回退、缺席锁存与失配抑制即时结算
    // =========================================================================

    [Fact]
    public void RenderAwareDetector_PostAecStopsMidStream_FallsBackAfterMaxWaitWithout1620msStall()
    {
        // Arrange
        const int hop = 320;
        using var dtd = new DeterministicDtdService(nearEnd: true, probability: 0.92f) { SkipFirstFrame = false };
        using var detector = new RenderAwarePlaybackBargeInDetector(new VoiceAssistantBargeInOptions(), dtd, new ManualTimeProvider());
        float[] render = CreateSine(hop, 300f, 0.12f);
        float[] near = CreateSine(hop, 820f, 0.25f);
        float[] mic = Mix(render, 0.5f, near);

        // Act: 前 4 帧带有效 post-AEC（使 _postAecTimelineSeen=true），随后 26 帧 post-AEC 停更。
        for (int i = 0; i < 30; i++)
        {
            var raw = CreateSignalTimeline(epoch: 1, index: i, hop);
            CaptureSignalTimeline post = i < 4 ? raw : default;
            var frame = CreateTimelineFrame(i, hop, render, mic, near, raw, post);
            detector.Push(in frame, new RenderDelayHint(0, i + 1, IsStable: true), decisionEnabled: true);
        }

        BargeInDecision decision = detector.GetRecentDecision(TimeSpan.FromMilliseconds(360), minDurationMs: 180, minRms: 0.03f);

        // Assert: 30 帧 (600ms << 1620ms) 内即可按 320ms 上限回退并达成 Interrupt，不死堵 81 帧。
        Assert.Equal(BargeInAction.Interrupt, decision.Action);
        Assert.True(decision.AcceptedDurationMs >= 180);
    }

    [Fact]
    public void RenderAwareDetector_NoPostAecEver_LatchesFallbackAndSettlesImmediatelyAfterInitialWait()
    {
        // Arrange
        const int hop = 320;
        using var dtd = new DeterministicDtdService(nearEnd: true, probability: 0.92f) { SkipFirstFrame = false };
        using var detector = new RenderAwarePlaybackBargeInDetector(new VoiceAssistantBargeInOptions(), dtd, new ManualTimeProvider());
        float[] render = CreateSine(hop, 300f, 0.12f);
        float[] near = CreateSine(hop, 820f, 0.25f);
        float[] mic = Mix(render, 0.5f, near);
        Span<ResolvedNearEndQuality> qualities = stackalloc ResolvedNearEndQuality[32];

        // Act 1: 持续推送无 post-AEC 的 18 帧 (360ms > 320ms)，使缺席锁存生效。
        for (int i = 0; i < 18; i++)
        {
            var raw = CreateSignalTimeline(epoch: 1, index: i, hop);
            var frame = CreateTimelineFrame(i, hop, render, mic, near, raw, postTimeline: default);
            var req = new DtdFrameRequest(
                new RenderDelayHint(0, i + 1, IsStable: true),
                DecisionEnabled: true,
                EchoLearningEnabled: false,
                QualityObservationEnabled: true,
                IncludeDecision: false,
                DecisionWindow: TimeSpan.FromMilliseconds(360),
                MinDurationMs: 180,
                MinRms: 0.03f,
                IncludeSnapshot: false);
            _ = detector.ProcessFrame(in frame, in req, qualities);
        }

        // Act 2: 第 19 帧必须零等待当帧结算，直接产出指向当前帧末尾的 ResolvedNearEndQuality。
        var frame19 = CreateTimelineFrame(18, hop, render, mic, near, CreateSignalTimeline(epoch: 1, index: 18, hop), postTimeline: default);
        var req19 = new DtdFrameRequest(
            new RenderDelayHint(0, 19, IsStable: true),
            DecisionEnabled: true,
            EchoLearningEnabled: false,
            QualityObservationEnabled: true,
            IncludeDecision: true,
            DecisionWindow: TimeSpan.FromMilliseconds(360),
            MinDurationMs: 180,
            MinRms: 0.03f,
            IncludeSnapshot: false);
        DtdFrameResult result19 = detector.ProcessFrame(in frame19, in req19, qualities);

        // Assert
        Assert.Equal(1, result19.ResolvedQualityCount);
        Assert.Equal(frame19.EndSampleExclusive, qualities[0].EndSampleExclusive);
        Assert.Equal(BargeInAction.Interrupt, result19.Decision.Action);
    }

    [Fact]
    public void RenderAwareDetector_PostAecMismatchSuppressed_SettlesImmediatelyWithoutWaiting()
    {
        // Arrange
        const int hop = 320;
        using var dtd = new DeterministicDtdService(nearEnd: true, probability: 0.92f) { SkipFirstFrame = false };
        using var detector = new RenderAwarePlaybackBargeInDetector(new VoiceAssistantBargeInOptions(), dtd, new ManualTimeProvider());
        float[] render = CreateSine(hop, 300f, 0.12f);
        float[] near = CreateSine(hop, 820f, 0.25f);
        float[] mic = Mix(render, 0.5f, near);
        Span<ResolvedNearEndQuality> qualities = stackalloc ResolvedNearEndQuality[32];

        // Act: 前 2 帧 post-AEC 正常 (epoch=1)，随后 3 帧 post-AEC 持续错位 (epoch=99) 触发 _postAecMismatchSuppressed。
        DtdFrameResult lastResult = default;
        long lastQualityEnd = -1;
        for (int i = 0; i < 5; i++)
        {
            var raw = CreateSignalTimeline(epoch: 1, index: i, hop);
            var post = i < 2 ? raw : CreateSignalTimeline(epoch: 99, index: i, hop);
            var frame = CreateTimelineFrame(i, hop, render, mic, near, raw, post);
            var req = new DtdFrameRequest(
                new RenderDelayHint(0, i + 1, IsStable: true),
                DecisionEnabled: true,
                EchoLearningEnabled: false,
                QualityObservationEnabled: true,
                IncludeDecision: true,
                DecisionWindow: TimeSpan.FromMilliseconds(360),
                MinDurationMs: 180,
                MinRms: 0.03f,
                IncludeSnapshot: false);
            lastResult = detector.ProcessFrame(in frame, in req, qualities);
            if (lastResult.ResolvedQualityCount > 0)
                lastQualityEnd = qualities[lastResult.ResolvedQualityCount - 1].EndSampleExclusive;
        }

        // Assert: 失配抑制生效后立即结清挂起观测，无需苦等 65 帧。
        Assert.True(lastResult.ResolvedQualityCount >= 1);
        Assert.Equal(5L * hop, lastQualityEnd);
        Assert.Equal(5, lastResult.Decision.FrameCount);
    }

    // =========================================================================
    // B-04: 停播后无 VAD 接管（MinRms=0 底噪 / 持续高噪声）兜底收尾防卡死
    // =========================================================================

    [Fact]
    public void BargeInSessionCoordinator_PostStopZeroMinRmsWithNoiseFloor_FinalizesWithinBoundedFallbackTimeout()
    {
        // Arrange: MinRms=0f，停播后无 VAD 接管，仅输入 RMS=0.002f 底噪（>1e-4 但 <0.01 停播保底门限）。
        const int hop = 320;
        var clock = new ManualTimeProvider();
        var track = new AudioTrack(SampleRate * 35);
        var conversation = new MutableNearEndConversationState { CurrentTurnId = 1, IsSpeakingWithoutPendingCandidate = true };
        var observer = new RecordingBargeInSessionObserver();
        using var stopSignal = new AssistantStopSignal();
        using var detector = new StubPlaybackBargeInDetector();
        var coordinator = BargeInSessionCoordinator.Create(
            new VoiceAssistantBargeInOptions { MinRms = 0f, StartupGuard = TimeSpan.Zero },
            TestContextFactory.CreateAssistantContext(time: clock, format: Format16kMono, stopSignal: stopSignal),
            track,
            conversation,
            detector,
            observer,
            new NoopNearEndFeed(),
            new FakePlaybackDucker(),
            logger: NullLogger.Instance);

        CommitActiveBargeInWithoutVad(coordinator, track, conversation, hop);
        float[] zeroRender = new float[hop];
        float[] noiseFloor = CreateConstant(hop, 0.002f);

        // Act: 停播 (playbackTransportActive=false) 后持续送入 40 帧 (800ms) 底噪。
        for (int i = 1; i <= 40; i++)
        {
            long start = (long)i * hop;
            var seg = new AudioSegment(1, start, start + hop);
            AudioWriteResult written = track.Write(noiseFloor, in seg);
            MainAudioObservation obs = coordinator.ObserveRecognitionAudio(in seg, written.TimelineGeneration, hasDiscontinuity: false);
            coordinator.AdvanceFromRecognitionAudio(obs);

            var duplex = CreateDuplexFrame(i + 1, 1, start, zeroRender, noiseFloor, noiseFloor);
            coordinator.ObserveDuplexAudio(
                in duplex,
                playbackStartupGuardActive: false,
                latestNearEndSpeech: false,
                acousticPathChangeGuardActive: false,
                out _,
                out _,
                playbackTransportActive: false);
        }

        // Assert: 底噪按静音计数，在 ActiveNearEndEndSilenceMs (520ms) 后自动收敛结单。
        Assert.False(coordinator.HasActiveCapture);
        Assert.Single(observer.EndedTurns);
        Assert.True(observer.EndedTurns.TryPeek(out (long TurnId, TimeSpan SpeechDuration) ended));
        Assert.Equal(2L, ended.TurnId);
    }

    [Fact]
    public void BargeInSessionCoordinator_PostStopDefaultMinRmsWithContinuousLoudNoiseWithoutVad_FinalizesAtFallbackCap()
    {
        // Arrange: 默认 MinRms=0.03f，停播后无 VAD 接管且持续高底噪 RMS=0.05f（高于 MinRms）。
        const int hop = 320;
        var clock = new ManualTimeProvider();
        var track = new AudioTrack(SampleRate * 35);
        var conversation = new MutableNearEndConversationState { CurrentTurnId = 1, IsSpeakingWithoutPendingCandidate = true };
        var observer = new RecordingBargeInSessionObserver();
        using var stopSignal = new AssistantStopSignal();
        using var detector = new StubPlaybackBargeInDetector();
        var coordinator = BargeInSessionCoordinator.Create(
            new VoiceAssistantBargeInOptions { MinRms = 0.03f, StartupGuard = TimeSpan.Zero },
            TestContextFactory.CreateAssistantContext(time: clock, format: Format16kMono, stopSignal: stopSignal),
            track,
            conversation,
            detector,
            observer,
            new NoopNearEndFeed(),
            new FakePlaybackDucker(),
            logger: NullLogger.Instance);

        CommitActiveBargeInWithoutVad(coordinator, track, conversation, hop);
        float[] zeroRender = new float[hop];
        float[] loudNoise = CreateConstant(hop, 0.05f);

        // Act: 停播后持续送入 90 帧 (1800ms > 1560ms 无 VAD 兜底上限) 高噪声，且期间无任何 VAD 回调。
        for (int i = 1; i <= 90; i++)
        {
            long start = (long)i * hop;
            var seg = new AudioSegment(1, start, start + hop);
            AudioWriteResult written = track.Write(loudNoise, in seg);
            MainAudioObservation obs = coordinator.ObserveRecognitionAudio(in seg, written.TimelineGeneration, hasDiscontinuity: false);
            coordinator.AdvanceFromRecognitionAudio(obs);

            var duplex = CreateDuplexFrame(i + 1, 1, start, zeroRender, loudNoise, loudNoise);
            coordinator.ObserveDuplexAudio(
                in duplex,
                playbackStartupGuardActive: false,
                latestNearEndSpeech: false,
                acousticPathChangeGuardActive: false,
                out _,
                out _,
                playbackTransportActive: false);
        }

        // Assert: 达到停播无 VAD 兜底上限后强制进入 Drain 并结单，绝不永久卡死。
        Assert.False(coordinator.HasActiveCapture);
        Assert.Single(observer.EndedTurns);
    }

    [Fact]
    public void BargeInSessionCoordinator_PostStopNoVadFallbackDrain_DuplexAheadOfRecognitionDoesNotSelfCancelLivelock()
    {
        // Arrange: 模拟真实双管线时序——ObserveDuplexAudio 领先 AdvanceFromRecognitionAudio 1 帧，
        // 使兜底超时触发 BeginDrain 时 ClaimFinalization 返回 None（停留在 Status.Draining），且持续高噪声不断到达。
        const int hop = 320;
        var clock = new ManualTimeProvider();
        var track = new AudioTrack(SampleRate * 35);
        var conversation = new MutableNearEndConversationState { CurrentTurnId = 1, IsSpeakingWithoutPendingCandidate = true };
        var observer = new RecordingBargeInSessionObserver();
        using var stopSignal = new AssistantStopSignal();
        using var detector = new StubPlaybackBargeInDetector();
        var coordinator = BargeInSessionCoordinator.Create(
            new VoiceAssistantBargeInOptions { MinRms = 0.03f, StartupGuard = TimeSpan.Zero },
            TestContextFactory.CreateAssistantContext(time: clock, format: Format16kMono, stopSignal: stopSignal),
            track,
            conversation,
            detector,
            observer,
            new NoopNearEndFeed(),
            new FakePlaybackDucker(),
            logger: NullLogger.Instance);

        CommitActiveBargeInWithoutVad(coordinator, track, conversation, hop);
        float[] zeroRender = new float[hop];
        float[] loudNoise = CreateConstant(hop, 0.05f);

        // Act: 每轮先推双工（领先主采集 1 帧）再推进上一帧主采集；在超过 1560ms (78 帧) 后继续送入 5 帧高噪声，最后补齐最后一帧主采集。
        MainAudioObservation? pendingObs = null;
        for (int i = 1; i <= 85; i++)
        {
            long start = (long)i * hop;
            var duplex = CreateDuplexFrame(i + 1, 1, start, zeroRender, loudNoise, loudNoise);
            coordinator.ObserveDuplexAudio(
                in duplex,
                playbackStartupGuardActive: false,
                latestNearEndSpeech: false,
                acousticPathChangeGuardActive: false,
                out _,
                out _,
                playbackTransportActive: false);

            if (pendingObs is MainAudioObservation prev)
                coordinator.AdvanceFromRecognitionAudio(prev);

            var seg = new AudioSegment(1, start, start + hop);
            AudioWriteResult written = track.Write(loudNoise, in seg);
            pendingObs = coordinator.ObserveRecognitionAudio(in seg, written.TimelineGeneration, hasDiscontinuity: false);
        }

        if (pendingObs is MainAudioObservation last)
            coordinator.AdvanceFromRecognitionAudio(last);

        // Assert: 无 VAD 兜底排水绝不被后续高噪声自取消活锁，主采集追齐后立即结单。
        Assert.False(coordinator.HasActiveCapture);
        Assert.Single(observer.EndedTurns);
    }

    // =========================================================================
    // B-05: 低延迟空重放唤醒后 60ms 尾音保护对后续实时帧生效且零断层
    // =========================================================================

    [Fact]
    public void SerializedVadExecutor_LowLatencyZeroReplayWithPostWakeGuard_SkipsGuardSamplesWithoutDiscontinuity()
    {
        // Arrange
        var buffer = new AudioBuffer(32_000);
        var vad = new RecordingVadService();
        var observer = new RecordingVadExecutionObserver();
        using var stopSignal = new AssistantStopSignal();
        var context = TestContextFactory.CreateAssistantContext(format: Format16kMono, stopSignal: stopSignal);
        var executor = new SerializedVadExecutor(buffer, vad, context, observer);

        // Act 1: 提交空重放 + WakeAnchor=[0..1600) + PostWakeGuardEndSample=2560（超出 captureEnd 960 样本 = 60ms）。
        var req = new VadReplayRequest(
            AudioSegment.Empty,
            WakeAnchor: new AudioSegment(1, 0, 1600),
            ReplayToken: 0,
            WakeupUserId: null,
            FollowUp: default,
            PostWakeGuardEndSample: 2560);
        executor.SubmitReplay(in req, runInlineIfIdle: true);

        // Act 2: 紧随 3 个连续实时帧：[1600..2240) 全跳过、[2240..2880) 裁剪为 [2560..2880)、[2880..3200) 全送入。
        float[] f1 = CreateConstant(640, 0.11f);
        var s1 = new AudioSegment(1, 1600, 2240);
        AudioWriteResult w1 = buffer.Processed.Write(f1, in s1);
        executor.SubmitLiveSegment(new VadLiveSegment(s1, w1.TimelineGeneration, HasDiscontinuity: false), f1);

        float[] f2 = new float[640];
        Array.Fill(f2, 0.22f, 0, 320); // [2240..2560) 唤醒尾音
        Array.Fill(f2, 0.77f, 320, 320); // [2560..2880) 有效后续语段
        var s2 = new AudioSegment(1, 2240, 2880);
        AudioWriteResult w2 = buffer.Processed.Write(f2, in s2);
        executor.SubmitLiveSegment(new VadLiveSegment(s2, w2.TimelineGeneration, HasDiscontinuity: false), f2);

        float[] f3 = CreateConstant(320, 0.88f);
        var s3 = new AudioSegment(1, 2880, 3200);
        AudioWriteResult w3 = buffer.Processed.Write(f3, in s3);
        executor.SubmitLiveSegment(new VadLiveSegment(s3, w3.TimelineGeneration, HasDiscontinuity: false), f3);

        // Assert
        Assert.Equal(0, observer.DiscontinuityResetCount);
        Assert.Equal(3, observer.BeforeLiveCount);
        Assert.Equal(3, observer.AfterLiveCount);
        (AudioSegment Segment, float FirstSample)[] fed = vad.FedChunks.ToArray();
        Assert.Equal(2, fed.Length);
        Assert.Equal((new AudioSegment(1, 2560, 2880), 0.77f), fed[0]);
        Assert.Equal((new AudioSegment(1, 2880, 3200), 0.88f), fed[1]);
    }

    [Fact]
    public async Task SerializedVadExecutor_LowLatencyZeroReplayQueuedTrailingSegments_ClipsGuardViaReaderWithoutDiscontinuity()
    {
        // Arrange: 通过 EnqueueReplayDeferred 走非直传（directAudio=Empty）读环裁剪路径。
        var buffer = new AudioBuffer(32_000);
        var vad = new RecordingVadService();
        var observer = new RecordingVadExecutionObserver();
        var tasks = new TrackingRuntimeTaskTracker();
        using var stopSignal = new AssistantStopSignal();
        var context = TestContextFactory.CreateAssistantContext(format: Format16kMono, tasks: tasks, stopSignal: stopSignal);
        var executor = new SerializedVadExecutor(buffer, vad, context, observer);

        float[] f1 = CreateConstant(640, 0.11f);
        var s1 = new AudioSegment(1, 1600, 2240);
        AudioWriteResult w1 = buffer.Processed.Write(f1, in s1);

        float[] f2 = new float[640];
        Array.Fill(f2, 0.22f, 0, 320);
        Array.Fill(f2, 0.77f, 320, 320);
        var s2 = new AudioSegment(1, 2240, 2880);
        AudioWriteResult w2 = buffer.Processed.Write(f2, in s2);

        // Act
        var req = new VadReplayRequest(AudioSegment.Empty, WakeAnchor: new AudioSegment(1, 0, 1600), PostWakeGuardEndSample: 2560);
        VadLiveSegment[] trailing =
        [
            new VadLiveSegment(s1, w1.TimelineGeneration, HasDiscontinuity: false),
            new VadLiveSegment(s2, w2.TimelineGeneration, HasDiscontinuity: false),
        ];
        executor.EnqueueReplayDeferred(in req, trailing, dropStaleQueuedWork: false, out bool scheduleDrain, out List<long>? dropped);
        executor.CompleteDeferredSubmission(scheduleDrain, dropped);
        await tasks.DrainAllAsync(TimeSpan.FromSeconds(5));

        // Assert
        Assert.Equal(0, observer.DiscontinuityResetCount);
        (AudioSegment Segment, float FirstSample)[] fed = vad.FedChunks.ToArray();
        Assert.Single(fed);
        Assert.Equal((new AudioSegment(1, 2560, 2880), 0.77f), fed[0]);
    }

    // =========================================================================
    // B-06: ReturnToWakeWord 重启完成前不锚定时间轴也不喂旧 KWS，消除永久坐标漂移
    // =========================================================================

    [Fact]
    public async Task WakeupSessionGate_ReturnToWakeWordBeforeRestartCompletes_DoesNotAnchorTimelineOrFeedStaleKws()
    {
        // Arrange
        using var startEntered = new ManualResetEventSlim(false);
        using var allowStart = new ManualResetEventSlim(false);
        using var wakeup = new BlockingRestartWakeupService(blockOnStartCallNumber: 3, startEntered, allowStart);
        using var gate = new WakeupSessionGate(
            TestContextFactory.CreateAssistantContext(format: Format16kMono),
            wakeup,
            preRollSamples: 4000,
            idleTimeout: TimeSpan.FromSeconds(30),
            speakerLeadInMs: 50,
            logger: NullLogger.Instance);
        gate.Start(); // Start #1

        float[] chunk = CreateConstant(1600, 0.1f);
        _ = gate.OnAudio(MakeHeader(1, 0, 1600), chunk);
        wakeup.RaiseWakeup(new WakeupEventArgs("你好小智", 90, 50, 80, 0));
        WakeupAudioDecision firstWake = gate.OnAudio(MakeHeader(2, 1600, 1600), chunk); // Start #2 (continuous KWS)
        Assert.NotNull(firstWake.Wakeup);
        Assert.Equal(AssistantWakeMode.ContinuousConversation, gate.Mode);

        // Act 1: 后台调用 ReturnToWakeWord()，在 _detector.RestartIfCurrent 进入 Start #3 时暂停。
        int feedsBeforeReturn = wakeup.FeedCount;
        Task returnTask = Task.Run(() => gate.ReturnToWakeWord());
        try
        {
            Assert.True(startEntered.Wait(TimeSpan.FromSeconds(5)));

            // 重启尚未完成期间到达的 2 帧 [3200..6400) 既不可提前锚定 _timeline，也不可喂进旧 KWS。
            WakeupAudioDecision duringRestart1 = gate.OnAudio(MakeHeader(3, 3200, 1600), chunk);
            WakeupAudioDecision duringRestart2 = gate.OnAudio(MakeHeader(4, 4800, 1600), chunk);
            Assert.Equal(WakeupAudioRoute.WakeDetectorOnly, duringRestart1.Route);
            Assert.Equal(WakeupAudioRoute.WakeDetectorOnly, duringRestart2.Route);
            Assert.Equal(feedsBeforeReturn, wakeup.FeedCount);
        }
        finally
        {
            allowStart.Set();
        }

        // Act 2: 放行 Start #3 完成后送入 [6400..8000)，并触发位于新 KWS 起点 0..80ms 的唤醒。
        await returnTask.WaitAsync(TimeSpan.FromSeconds(5));

        _ = gate.OnAudio(MakeHeader(5, 6400, 1600), chunk);
        Assert.Equal(feedsBeforeReturn + 1, wakeup.FeedCount);
        wakeup.RaiseWakeup(new WakeupEventArgs("你好小智", 90, 50, 80, 0));
        WakeupAudioDecision secondWake = gate.OnAudio(MakeHeader(6, 8000, 1600), chunk);

        // Assert: 新时间轴准确锚定在 6400（而非 3200），WakeEndSample = 6400 + 1280 = 7680，零漂移。
        Assert.NotNull(secondWake.Wakeup);
        Assert.Equal(6400L + 1280L, secondWake.WakeEndSample);
        Assert.Equal(6400L + 1280L + 960L, secondWake.PostWakeGuardEndSample);
    }

    // =========================================================================
    // B-09: 声纹模式下 PlaybackRecognitionAudioLimitMs 随候选窗 + 前滚同步放大
    // =========================================================================

    [Theory]
    [InlineData(true, 1500, 1000, 1800)]
    [InlineData(false, 1500, 1000, 1000)]
    [InlineData(true, 1500, 0, 0)]
    public void BargeInRuntimeOptions_IdentityRequiredWithLongMinSpeech_ScalesRecognitionAudioLimitOnlyWhenIdentityEnabled(
        bool identityRequired,
        int minIdentityCandidateMs,
        int configuredLimitMs,
        int expectedLimitMs)
    {
        // Arrange
        var options = new VoiceAssistantBargeInOptions();
        var tuning = new BargeInTuning
        {
            PlaybackMaxCandidateMs = 1200,
            PlaybackRecognitionAudioLimitMs = configuredLimitMs,
            ActiveNearEndPreRollMs = 300,
        };

        // Act
        BargeInRuntimeOptions resolved = BargeInRuntimeOptions.From(options, Format16kMono, identityRequired, minIdentityCandidateMs, tuning);

        // Assert
        Assert.Equal(expectedLimitMs, resolved.PlaybackRecognitionAudioLimitMs);
        Assert.Equal(expectedLimitMs > 0 ? Format16kMono.SamplesFromMilliseconds(expectedLimitMs) : 0L, resolved.RecognitionAudioLimitSamples);
    }

    // =========================================================================
    // B-10: Playback BargeIn 提交窗口内 VadIngressBridge 与 CaptureTurnFlow 双重防护
    // =========================================================================

    [Fact]
    public void VadIngressBridge_DuringPlaybackBargeInCommitWindow_ForwardsEndpointToNearEndAndSkipsSingleTalkBuffer()
    {
        // Arrange: 精确复现 HandleNearEndConfirmation Step 5 与 Step 7 之间的无锁空窗：
        // StateStore 已切至 Listening + IsPlaybackBargeIn=true，而 _nearEnd.HasActiveCapture 仍为 false。
        var clock = new ManualTimeProvider();
        using var stopSignal = new AssistantStopSignal();
        using var control = new ControlChannel();
        var state = new StateStore();
        Assert.True(state.TryAdvancePhase(LifecyclePhase.Starting, out _, out _));
        Assert.True(state.TryAdvancePhase(LifecyclePhase.Running, out _, out AssistantSnapshot running));
        Assert.True(state.TryCommitTurnState(running.TurnVersion, TurnState.Initial with
        {
            ConversationState = AssistantState.Listening,
            TurnId = 2,
            IsPlaybackBargeIn = true,
        }, out _, out _));

        var assistant = TestContextFactory.CreateAssistantContext(time: clock, format: Format16kMono, stopSignal: stopSignal);
        var runtime = TestContextFactory.CreateRuntimeContext(assistant: assistant, state: state, control: control, stopSignal: stopSignal);
        var track = runtime.AudioBuffer.Processed;
        var conversation = new MutableNearEndConversationState { CurrentTurnId = 1, IsSpeakingWithoutPendingCandidate = true };
        var observer = new RecordingBargeInSessionObserver();
        using var detector = new StubPlaybackBargeInDetector();
        var nearEnd = BargeInSessionCoordinator.Create(
            new VoiceAssistantBargeInOptions { StartupGuard = TimeSpan.Zero },
            runtime.Assistant,
            track,
            conversation,
            detector,
            observer,
            new NoopNearEndFeed(),
            new FakePlaybackDucker(),
            logger: NullLogger.Instance);

        var seg = new AudioSegment(1, 0, 320);
        AudioWriteResult written = track.Write(CreateConstant(320, 0.2f), in seg);
        _ = nearEnd.ObserveRecognitionAudio(in seg, written.TimelineGeneration, hasDiscontinuity: false);
        Assert.False(nearEnd.HasActiveCapture);

        var speakerGate = new VadSpeakerGate(runtime, session: null, singleTalkEffective: false, NullLogger.Instance);
        var ingress = new VadIngressBridge(control, state, nearEnd, speakerGate);

        // Act
        ingress.OnSpeechStarted(null, new VadSpeechEventArgs(VadSpeechEventKind.SpeechStarted, seg, seg, TimeSpan.Zero));
        ingress.OnSpeaking(null, new VadSpeechEventArgs(VadSpeechEventKind.Speaking, seg, seg, TimeSpan.FromMilliseconds(20)));

        // Assert: 端点观测已转发给 _nearEnd，且未向单讲 UtteranceSegmentBuffer 写入任何段，控制消息标记已由 playback barge-in 接管。
        Assert.True(nearEnd.GetProcessingState().HasPendingCandidate);
        Assert.False(ingress.HasDeferredSpeakingAudioFor(1));
        Assert.True(control.TryReadCriticalForTest(out ControlMessage startedMsg));
        Assert.Equal(ControlMessageKind.SpeechStarted, startedMsg.Kind);
        Assert.True(startedMsg.Flag);
    }

    [Fact]
    public void CaptureTurnFlow_PlaybackBargeInActiveTurn_IgnoresResidualDeferredSingleTalkSegments()
    {
        // Arrange: 单讲 UtteranceSegmentBuffer 残留一段后，控制面处于 Listening + IsPlaybackBargeIn=true（且 NearEnd 尚未激活）。
        var clock = new ManualTimeProvider();
        using var stopSignal = new AssistantStopSignal();
        using var control = new ControlChannel();
        var state = new StateStore();
        Assert.True(state.TryAdvancePhase(LifecyclePhase.Starting, out _, out _));
        Assert.True(state.TryAdvancePhase(LifecyclePhase.Running, out _, out AssistantSnapshot running));
        var assistant = TestContextFactory.CreateAssistantContext(time: clock, format: Format16kMono, stopSignal: stopSignal);
        var runtime = TestContextFactory.CreateRuntimeContext(assistant: assistant, state: state, control: control, stopSignal: stopSignal);

        var vad = new RecordingVadService();
        var asr = new ControlledAsrService();
        var speakerGate = new VadSpeakerGate(runtime, session: null, singleTalkEffective: false, NullLogger.Instance);
        var ingress = new VadIngressBridge(control, state, nearEnd: null, speakerGate);
        var candidateGate = new SpeechCandidateGate(
            new SpeechCandidateAccumulator(runtime.AudioBuffer.Processed, 180, 0.01f, SampleRate, 1),
            new BargeInConfirmationSettings(180, 0.01f),
            listeningGate: null);
        var conversation = new ActiveNearEndConversationView(state, candidateGate);
        var startupGuard = new PlaybackStartupGuard(clock);
        var captureRouter = new CaptureConversationRouter(runtime, vad, wakeup: null, conversation, startupGuard, ingress, nearEnd: null, NullLogger.Instance);

        var activeTurn = new ActiveTurnHolder();
        var options = new VoiceAssistantOptions { ListeningMinDuration = TimeSpan.Zero, ListeningMinRms = 0f };
        using var userSlots = new UserSlotRegistry(
            runtime,
            options,
            voiceprintMode: false,
            [new AssistantUserProfile("default", "Default")],
            borrowedDefaultSession: new FakeConversationSession(),
            sessionFactory: null,
            NullLogger.Instance);
        var events = new AssistantEventDispatcher(
            new object(),
            state,
            NullLogger.Instance,
            controlFaults: control,
            faultSignal: runtime.Faults,
            identityLookup: userSlots,
            startWorker: false);
        var output = new ControllableAudioOutput();
        using var playback = new PlaybackCoordinator(
            runtime.Assistant,
            PlaybackConfig.Create(Format16kMono, minSentenceChars: 1),
            new FakeTtsService(),
            output,
            startupGuard,
            new RecordingPlaybackObserver(),
            logger: NullLogger.Instance);
        var recognition = new RecognitionPipeline(
            runtime.Assistant,
            asr,
            new RecordingRecognitionObserver(),
            runtime.AudioBuffer.Processed,
            logger: NullLogger.Instance);
        var responses = new ResponseCoordinator(runtime.Assistant, userSlots, playback, new RecordingResponseSessionHost(), NullLogger.Instance);
        using var backgroundDelivery = new BackgroundDeliveryController(
            runtime,
            userSlots,
            responses,
            options,
            voiceprintMode: false,
            logger: NullLogger.Instance);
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
            new PlaybackTextEchoGuard(),
            candidateGate,
            ingress,
            captureRouter,
            speakerGate,
            new BargeInDecisionJournal(100, 0.01f, Format16kMono, NullLogger.Instance),
            options,
            identityRequired: false,
            nearEnd: null,
            wakeup: null);

        // 先在 Idle 下写入一段单讲延迟音频，随后切到 Listening + IsPlaybackBargeIn=true。
        var seg = new AudioSegment(1, 0, 320);
        _ = runtime.AudioBuffer.Processed.Write(CreateConstant(320, 0.25f), in seg);
        ingress.OnSpeechStarted(null, new VadSpeechEventArgs(VadSpeechEventKind.SpeechStarted, seg, seg, TimeSpan.Zero));
        ingress.OnSpeaking(null, new VadSpeechEventArgs(VadSpeechEventKind.Speaking, seg, seg, TimeSpan.FromMilliseconds(20)));
        Assert.True(ingress.HasDeferredSpeakingAudioFor(1));

        Assert.True(state.TryCommitTurnState(running.TurnVersion, TurnState.Initial with
        {
            ConversationState = AssistantState.Listening,
            TurnId = 5,
            IsPlaybackBargeIn = true,
        }, out _, out _));

        // Act: 派发残留的 SpeechStarted 与 SpeechAudioAvailable。
        _ = coordinator.HandleMessage(ControlMessage.SpeechStarted(false, ingress.AdmissionEpoch, false, 1));
        _ = coordinator.HandleMessage(ControlMessage.SpeechAudioAvailable());

        // Assert: 不得启动竞争的单讲 ASR 会话，也不得破坏 playback barge-in 回合。
        Assert.Equal(0, asr.StartCount);
        Assert.Equal(5L, state.Current.ActiveTurn.TurnId);
        Assert.True(state.Current.ActiveTurn.IsPlaybackBargeIn);
    }

    // =========================================================================
    // B-11(a): 声纹 Pending 期间冻结 PreRollFloor 与参考点，小 PreRoll 不裁切连说开头
    // =========================================================================

    [Fact]
    public void WakeupSessionGate_PendingSpeakerVerificationWithSmallPreRoll_PreservesPostWakeReplayStart()
    {
        // Arrange: 小 PreRoll (200ms = 3200 样本)，声纹前 3 帧 Pending、第 4 帧 Match。
        using var wakeup = new ControllableWakeupService();
        int evalCount = 0;
        var speakerSession = new ScriptedSpeakerCandidateSession(q =>
        {
            evalCount++;
            return evalCount >= 4
                ? new SpeakerVerificationResult(
                    SpeakerVerificationStatus.Match,
                    0.92f,
                    0.65f,
                    q.StreamEpoch,
                    q.CandidateStartSample,
                    q.CandidateEndSampleExclusive,
                    SpeakerVerificationReason.HighConfidenceMatch,
                    1,
                    1,
                    1,
                    HighConfidenceMatch: true,
                    CandidateId: q.CandidateId,
                    MatchedUserId: "alice")
                : SpeakerVerificationResult.Pending(0.65f, in q, SpeakerVerificationReason.WaitingForEvidence);
        });
        using var gate = new WakeupSessionGate(
            TestContextFactory.CreateAssistantContext(format: Format16kMono),
            wakeup,
            preRollSamples: 3200,
            idleTimeout: TimeSpan.FromSeconds(30),
            speakerLeadInMs: 50,
            speakerSession: speakerSession,
            logger: NullLogger.Instance);
        gate.Start();

        float[] chunk = CreateConstant(1600, 0.1f);
        // Frame 1 [0..1600) 含唤醒词 [0..640) -> postWakeStart = 640 + 960 = 1600。
        _ = gate.OnAudio(MakeHeader(1, 0, 1600), chunk);
        wakeup.RaiseWakeup(new WakeupEventArgs("你好小智", 90, 50, 40, 0));

        // Act: 连续 4 帧 [1600..8000) 期间前 3 帧声纹 Pending（若未冻结 PreRollFloor 会推至 6400-3200=3200 裁掉 100ms 连说开头）。
        Assert.Null(gate.OnAudio(MakeHeader(2, 1600, 1600), chunk).Wakeup);
        Assert.Null(gate.OnAudio(MakeHeader(3, 3200, 1600), chunk).Wakeup);
        Assert.Null(gate.OnAudio(MakeHeader(4, 4800, 1600), chunk).Wakeup);
        WakeupAudioDecision accepted = gate.OnAudio(MakeHeader(5, 6400, 1600), chunk);

        // Assert: 完整保留 [1600..8000) 连说音频，未向前裁切。
        Assert.NotNull(accepted.Wakeup);
        Assert.Equal("alice", accepted.MatchedUserId);
        Assert.Equal(new AudioSegment(1, 1600, 8000), accepted.ReplaySegment);
    }

    // =========================================================================
    // B-12: WaitingForWakeWord 漏帧防线 + PublicWakeMode 滞后竞态无孤立 WakeupObserved
    // =========================================================================

    [Fact]
    public void CaptureConversationRouter_WaitingForWakeWordWhenStartupGuardExpires_NeverFeedsVad()
    {
        // Arrange
        var clock = new ManualTimeProvider();
        using var stopSignal = new AssistantStopSignal();
        using var control = new ControlChannel();
        var state = new StateStore();
        Assert.True(state.TryAdvancePhase(LifecyclePhase.Starting, out _, out _));
        Assert.True(state.TryAdvancePhase(LifecyclePhase.Running, out _, out _));
        var assistant = TestContextFactory.CreateAssistantContext(time: clock, format: Format16kMono, stopSignal: stopSignal);
        var runtime = TestContextFactory.CreateRuntimeContext(assistant: assistant, state: state, control: control, stopSignal: stopSignal);
        runtime.InputGate.Open();

        using var wakeupService = new ControllableWakeupService();
        using var wakeupGate = new WakeupSessionGate(
            runtime.Assistant,
            wakeupService,
            preRollSamples: 4000,
            idleTimeout: TimeSpan.FromSeconds(30),
            speakerLeadInMs: 50,
            logger: NullLogger.Instance);
        wakeupGate.Start();
        Assert.Equal(AssistantWakeMode.WaitingForWakeWord, wakeupGate.Mode);

        var vad = new RecordingVadService();
        var speakerGate = new VadSpeakerGate(runtime, session: null, singleTalkEffective: false, NullLogger.Instance);
        var ingress = new VadIngressBridge(control, state, nearEnd: null, speakerGate);
        var conversation = CreateConversationView(state, runtime.AudioBuffer.Processed);
        var startupGuard = new PlaybackStartupGuard(clock);
        startupGuard.Start(200);
        var router = new CaptureConversationRouter(runtime, vad, wakeupGate, conversation, startupGuard, ingress, nearEnd: null, NullLogger.Instance);

        // Act 1: 保护窗激活期间在 WaitingForWakeWord 推帧，绝不可落入 VAD 队列。
        PushProcessed(router, runtime.AudioBuffer, seq: 1, epoch: 1, start: 0, CreateConstant(320, 0.2f));

        // Act 2: 保护窗到期后直接检验 EvaluateLiveFeed 兜底拦截。
        clock.Advance(TimeSpan.FromMilliseconds(250));
        Assert.False(startupGuard.IsActive);
        IVadExecutionObserver observer = router;
        VadLiveFeedDirective normalDirective = observer.EvaluateLiveFeed(new VadLiveSegment(new AudioSegment(1, 320, 640), 1, HasDiscontinuity: false));
        VadLiveFeedDirective discDirective = observer.EvaluateLiveFeed(new VadLiveSegment(new AudioSegment(1, 640, 960), 1, HasDiscontinuity: true));

        // Assert
        Assert.Equal(0, vad.FeedCount);
        Assert.Equal(VadLiveFeedDirective.SkipAndResetVad, normalDirective);
        Assert.Equal(VadLiveFeedDirective.SkipAndDiscontinuityReset, discDirective);
    }

    [Fact]
    public void CaptureConversationRouter_InitialWakeupWhenPublicWakeModeLagsBehindGate_IsSuppressedWithoutOrphanedWakeup()
    {
        // Arrange: StateStore 仍显示 ContinuousConversation（滞后），但 _wakeup.Mode 已切回 WaitingForWakeWord 且 InputGate 已关闭。
        var clock = new ManualTimeProvider();
        using var stopSignal = new AssistantStopSignal();
        using var control = new ControlChannel();
        var state = new StateStore();
        Assert.True(state.TryAdvancePhase(LifecyclePhase.Starting, out _, out _));
        Assert.True(state.TryAdvancePhase(LifecyclePhase.Running, out _, out AssistantSnapshot running));
        Assert.True(state.TryCommitTurnState(running.TurnVersion, TurnState.Initial with
        {
            WakeMode = AssistantWakeMode.ContinuousConversation,
        }, out _, out _));
        var assistant = TestContextFactory.CreateAssistantContext(time: clock, format: Format16kMono, stopSignal: stopSignal);
        var runtime = TestContextFactory.CreateRuntimeContext(assistant: assistant, state: state, control: control, stopSignal: stopSignal);
        runtime.InputGate.Close();

        using var wakeupService = new ControllableWakeupService();
        using var wakeupGate = new WakeupSessionGate(
            runtime.Assistant,
            wakeupService,
            preRollSamples: 4000,
            idleTimeout: TimeSpan.FromSeconds(30),
            speakerLeadInMs: 50,
            logger: NullLogger.Instance);
        wakeupGate.Start();
        Assert.Equal(AssistantWakeMode.WaitingForWakeWord, wakeupGate.Mode);

        var vad = new RecordingVadService();
        var speakerGate = new VadSpeakerGate(runtime, session: null, singleTalkEffective: false, NullLogger.Instance);
        var ingress = new VadIngressBridge(control, state, nearEnd: null, speakerGate);
        var conversation = CreateConversationView(state, runtime.AudioBuffer.Processed);
        var startupGuard = new PlaybackStartupGuard(clock);
        var router = new CaptureConversationRouter(runtime, vad, wakeupGate, conversation, startupGuard, ingress, nearEnd: null, NullLogger.Instance);

        // Act: 预埋唤醒事件并推帧；应一致抑制，不产生孤立 WakeupObserved 也不切模式。
        wakeupService.ArmWakeupOnNextFeed("你好小智", startTimeMs: 0, durationMs: 80);
        PushProcessed(router, runtime.AudioBuffer, seq: 1, epoch: 1, start: 0, CreateConstant(1600, 0.2f));

        // Assert
        Assert.False(control.TryReadCriticalForTest(out _));
        Assert.Equal(0, vad.FeedCount);
        Assert.Equal(AssistantWakeMode.WaitingForWakeWord, wakeupGate.Mode);
    }

    // =========================================================================
    // B-15(a) & B-15(b): 4096 槽段容量 + 线性 AEC 非 16k 屏蔽与窄/非整数跨度连续映射
    // =========================================================================

    [Fact]
    public void UtteranceSegmentBuffer_AndRecognitionSession_AcceptOver3SecondsOf10msFramesWithoutOverflow()
    {
        // Arrange
        Assert.Equal(4096, UtteranceSegmentBuffer.DefaultCapacity);
        Assert.Equal(4096, RecognitionSession.ChannelCapacity);

        var buffer = new UtteranceSegmentBuffer();
        var track = new AudioTrack(SampleRate * 10);
        var session = new RecognitionSession(turnId: 1, operationId: 1, track, new ManualTimeProvider());

        // Act & Assert: 连续写入 500 帧 10ms 语段（5 秒，远超旧版 256 槽上限），均零溢出。
        for (int i = 0; i < 500; i++)
        {
            var seg = new AudioSegment(1, i * 160L, (i + 1) * 160L);
            bool buffered = buffer.TryWriteOrBuffer(admissionEpoch: 1, utteranceId: 1, inSpeech: true, in seg, out _, out _, out bool deferredOverflow, out _);
            Assert.True(buffered);
            Assert.False(deferredOverflow);
            Assert.True(session.TryWriteSegment(in seg));
        }

        Assert.Equal(500, buffer.Count);
    }

    [Fact]
    public async Task StreamingSpeakerLane_RecordLinearAecAudio_NarrowSpanAndNonIntegerRatePreserveContiguousStream()
    {
        // Arrange
        using var encoder = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
        SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(
            encoder,
            new VoiceAssistantSpeakerOptions(),
            SampleRate,
            1,
            new SpeakerPurposeSet(false, true, false));
        using var lane = new StreamingSpeakerLane(
            encoder,
            policy,
            new SpeakerCompetitorBank(maxPrototypes: 4),
            new SpeakerVerificationDiagnostics(NullLogger.Instance, new ManualTimeProvider()),
            new ManualTimeProvider(),
            NullLogger.Instance);
        lane.Start();
        lane.PlaybackActive = true;

        try
        {
            float[] linearHop = CreateSine(320, 440f, 0.2f);
            float[] primaryHop = CreateSine(320, 440f, 0.2f);

            // Act 1: 窄源跨度（sourceSpan=160 < audio.Length=320，模拟 8kHz 源配 16kHz 线性 AEC）连续 5 帧。
            int narrowStartGen = 0;
            for (int i = 0; i < 5; i++)
            {
                var pf = new IdentityCaptureFrame(
                    new CaptureRange(1, i + 1, i + 1, i * 320L, (i + 1) * 320L, i + 1),
                    SampleRate,
                    1,
                    primaryHop,
                    false,
                    "fp",
                    default,
                    0.1f);
                lane.AppendPrimaryFrame(in pf, out _, out _, out _);
                lane.RecordLinearAecAudio(streamEpoch: 1, startSample: i * 160L, endSampleExclusive: (i + 1) * 160L, linearHop, isConverged: true);
                if (i == 0)
                    narrowStartGen = lane.GetBounds().LinearGen;
            }

            StreamingSpeakerLane.Bounds narrowBounds = lane.GetBounds();

            // Assert 1: 未截断至 160，也未因跨度变化反复清空线性环。
            Assert.True(narrowBounds.HasLinearStream);
            Assert.Equal(narrowStartGen, narrowBounds.LinearGen);

            // 空音频失配降级标记按原样坐标失效，不按 StepSamples 误缩放。
            lane.RecordLinearAecAudio(streamEpoch: 1, startSample: 1600, endSampleExclusive: 1760, ReadOnlySpan<float>.Empty, isConverged: false);
            Assert.False(lane.GetBounds().HasLinearStream);

            // Act 2: 非整数倍交替跨度（11025Hz -> 220/221 样本）连续 6 帧。
            long srcCursor = 0;
            int[] spans = [220, 221, 220, 221, 220, 221];
            int nonIntStartGen = 0;
            for (int i = 0; i < spans.Length; i++)
            {
                var pf = new IdentityCaptureFrame(
                    new CaptureRange(2, i + 1, i + 1, i * 320L, (i + 1) * 320L, i + 1),
                    SampleRate,
                    1,
                    primaryHop,
                    false,
                    "fp",
                    default,
                    0.1f);
                lane.AppendPrimaryFrame(in pf, out _, out _, out _);
                long nextSrc = srcCursor + spans[i];
                lane.RecordLinearAecAudio(streamEpoch: 2, startSample: srcCursor, endSampleExclusive: nextSrc, linearHop, isConverged: true);
                srcCursor = nextSrc;
                if (i == 0)
                    nonIntStartGen = lane.GetBounds().LinearGen;
            }

            StreamingSpeakerLane.Bounds nonIntBounds = lane.GetBounds();

            // Assert 2: 交替 220/221 跨度全程保持连续，LinearGen 不发生抖动复位。
            Assert.True(nonIntBounds.HasLinearStream);
            Assert.Equal(2L, nonIntBounds.StreamEpoch);
            Assert.Equal(nonIntStartGen, nonIntBounds.LinearGen);
        }
        finally
        {
            await lane.StopAsync();
        }
    }

    [Fact]
    public void RenderReferenceRouter_LinearAecForwarding_SkipsNon16kSpeakerAndMaps44100HzContiguously()
    {
        // Arrange 1: 8kHz 声纹编码器不应接收 16kHz 线性 AEC 音频，但应正常接收缩放后的近端质量观测。
        using var speaker8k = new RecordingSpeakerVerifier(sampleRate: 8000);
        using RenderRouterFixture fixture8k = CreateRenderRouterFixture(speaker8k, hopSourceSpan: 882);
        fixture8k.Output.AutoComplete = false;
        fixture8k.Output.TryEnqueue(CreateConstant(160, 0.1f), out _);

        float[] frame44k = CreateConstant(882, 0.2f);
        var duplex0 = new DuplexAudioFrame(1, 1000, 44100, 1, 882, true, frame44k, frame44k, frame44k, frame44k, StreamEpoch: 1, StartSample: 0);
        fixture8k.RenderRouter.OnRenderReference(in duplex0);

        Assert.Single(speaker8k.QualityCalls);
        Assert.Empty(speaker8k.LinearCalls);

        // Arrange 2: 16kHz 声纹编码器在 44.1kHz 采集下，连续 3 个 882-sample hop 应被显式换算为连续 [0..320), [320..640), [640..960)。
        using var speaker16k = new RecordingSpeakerVerifier(sampleRate: 16000);
        using RenderRouterFixture fixture16k = CreateRenderRouterFixture(speaker16k, hopSourceSpan: 882);
        fixture16k.Output.AutoComplete = false;
        fixture16k.Output.TryEnqueue(CreateConstant(160, 0.1f), out _);

        for (int i = 0; i < 3; i++)
        {
            var duplex = new DuplexAudioFrame(
                i + 1,
                (i + 1) * 200_000L,
                44100,
                1,
                882,
                true,
                frame44k,
                frame44k,
                frame44k,
                frame44k,
                StreamEpoch: 1,
                StartSample: i * 882L);
            fixture16k.RenderRouter.OnRenderReference(in duplex);
        }

        // Assert 2
        Assert.Equal(3, speaker16k.LinearCalls.Count);
        Assert.Equal((1L, 0L, 320L, 320, true), speaker16k.LinearCalls[0]);
        Assert.Equal((1L, 320L, 640L, 320, true), speaker16k.LinearCalls[1]);
        Assert.Equal((1L, 640L, 960L, 320, true), speaker16k.LinearCalls[2]);
    }

    // =========================================================================
    // Helpers
    // =========================================================================

    private static ActiveNearEndConversationView CreateConversationView(StateStore state, AudioTrack track)
        => new(
            state,
            new SpeechCandidateGate(
                new SpeechCandidateAccumulator(track, 180, 0.01f, SampleRate, 1),
                new BargeInConfirmationSettings(180, 0.01f),
                listeningGate: null));

    private static void PushProcessed(CaptureConversationRouter router, AudioBuffer buffer, long seq, long epoch, long start, float[] pcm)
    {
        var seg = new AudioSegment(epoch, start, start + pcm.Length);
        AudioWriteResult written = buffer.Processed.Write(pcm, in seg);
        var header = new ProcessedCaptureHeader(
            new CaptureRange(epoch, seq, seq, start, start + pcm.Length, seq * TimeSpan.TicksPerMillisecond * 20),
            SampleRate,
            1,
            DelaySamples: 0,
            HasDiscontinuity: false);
        router.OnProcessedCapture(in header, pcm, in written);
    }

    private static ProcessedCaptureHeader MakeHeader(long seq, long startSample, int sampleCount, long streamEpoch = 1)
        => new(
            new CaptureRange(streamEpoch, seq, seq, startSample, startSample + sampleCount, seq * TimeSpan.TicksPerMillisecond * 100),
            SampleRate,
            1,
            DelaySamples: 0,
            HasDiscontinuity: false);

    private static CaptureSignalTimeline CreateSignalTimeline(long epoch, int index, int hop)
        => CaptureSignalTimeline.FromWholeBuffer(new CaptureRange(epoch, index + 1, index + 1, (long)index * hop, (long)(index + 1) * hop, index + 1), hop);

    private static DuplexAudioFrame CreateTimelineFrame(
        int index,
        int hop,
        float[] render,
        float[] mic,
        float[] afterAec,
        CaptureSignalTimeline rawTimeline,
        CaptureSignalTimeline postTimeline)
        => new(
            index + 1,
            (index + 1) * TimeSpan.TicksPerMillisecond * 20,
            SampleRate,
            1,
            (uint)hop,
            true,
            render,
            mic,
            mic,
            postTimeline.IsValid ? afterAec : ReadOnlyMemory<float>.Empty,
            StreamEpoch: rawTimeline.SourceRange.StreamEpoch,
            StartSample: rawTimeline.SourceRange.StartSample,
            Timeline: new DuplexCaptureTimeline(rawTimeline, rawTimeline, postTimeline));

    private static DuplexAudioFrame CreateDuplexFrame(long seq, long streamEpoch, long startSample, float[] render, float[] mic, float[] afterAec)
        => new(seq, seq * TimeSpan.TicksPerMillisecond * 20, SampleRate, 1, (uint)mic.Length, true, render, mic, mic, afterAec, streamEpoch, startSample);

    private static void CommitActiveBargeInWithoutVad(
        BargeInSessionCoordinator coordinator,
        AudioTrack track,
        MutableNearEndConversationState conversation,
        int hop)
    {
        var seg0 = new AudioSegment(1, 0, hop);
        AudioWriteResult w0 = track.Write(CreateConstant(hop, 0.2f), in seg0);
        _ = coordinator.ObserveRecognitionAudio(in seg0, w0.TimelineGeneration, hasDiscontinuity: false);
        var confirmDecision = new BargeInDecision(
            BargeInAction.Interrupt,
            18,
            18,
            0,
            0,
            360,
            360,
            180,
            360,
            360,
            0.2,
            0.03,
            0.03,
            0.03,
            "confirmed",
            StreamEpoch: 1,
            StartSample: 0,
            EndSampleExclusive: hop,
            HasDiscontinuity: false,
            LatestFrameAccepted: true) with
        {
            FirstAcceptedStartSample = 0,
        };
        coordinator.QueueAcousticConfirmation(1, confirmDecision);
        Assert.True(coordinator.TryAcquire(1, out NearEndConfirmationLease lease));
        conversation.CurrentTurnId = 2;
        conversation.IsSpeakingWithoutPendingCandidate = false;
        Assert.True(coordinator.TryCommit(in lease, newTurnId: 2, expectedInterruptedTurnId: 1));
        Assert.True(coordinator.HasActiveCapture);
    }

    private static float[] CreateConstant(int length, float value)
    {
        float[] buffer = new float[length];
        Array.Fill(buffer, value);
        return buffer;
    }

    private static float[] CreateSine(int length, float freqHz, float amplitude)
    {
        float[] buffer = new float[length];
        for (int i = 0; i < length; i++)
            buffer[i] = amplitude * MathF.Sin(2f * MathF.PI * freqHz * i / SampleRate);
        return buffer;
    }

    private static float[] Mix(float[] a, float aGain, float[] b)
    {
        float[] result = new float[a.Length];
        for (int i = 0; i < a.Length; i++)
            result[i] = a[i] * aGain + b[i];
        return result;
    }

    private static RenderRouterFixture CreateRenderRouterFixture(ISpeakerVerifier speaker, long hopSourceSpan)
    {
        var clock = new ManualTimeProvider();
        var stopSignal = new AssistantStopSignal();
        var assistant = TestContextFactory.CreateAssistantContext(time: clock, format: Format16kMono, stopSignal: stopSignal);
        var runtime = TestContextFactory.CreateRuntimeContext(assistant: assistant, stopSignal: stopSignal);
        var output = new ControllableAudioOutput();
        var startupGuard = new PlaybackStartupGuard(clock);
        var playback = new PlaybackCoordinator(
            runtime.Assistant,
            PlaybackConfig.Create(Format16kMono, minSentenceChars: 1),
            new FakeTtsService(),
            output,
            startupGuard,
            new RecordingPlaybackObserver(),
            logger: NullLogger.Instance);
        var detector = new HopEmittingDetector(hopSourceSpan);
        var conversation = CreateConversationView(runtime.State, runtime.AudioBuffer.Processed);
        var nearEnd = BargeInSessionCoordinator.Create(
            new VoiceAssistantBargeInOptions { StartupGuard = TimeSpan.Zero },
            runtime.Assistant,
            runtime.AudioBuffer.Processed,
            conversation,
            detector,
            new RecordingBargeInSessionObserver(),
            new NoopNearEndFeed(),
            new FakePlaybackDucker(),
            logger: NullLogger.Instance);
        var renderRouter = new RenderReferenceRouter(
            runtime,
            detector,
            new AecMetricsSampler(source: null, NullLogger.Instance, clock),
            startupGuard,
            conversation,
            nearEnd,
            playback,
            speaker,
            logger: NullLogger.Instance);
        return new RenderRouterFixture(runtime, stopSignal, playback, output, renderRouter);
    }

    private sealed class RenderRouterFixture(
        RuntimeContext runtime,
        AssistantStopSignal stopSignal,
        PlaybackCoordinator playback,
        ControllableAudioOutput output,
        RenderReferenceRouter renderRouter) : IDisposable
    {
        public ControllableAudioOutput Output { get; } = output;
        public RenderReferenceRouter RenderRouter { get; } = renderRouter;

        public void Dispose()
        {
            playback.Dispose();
            runtime.Control.Dispose();
            stopSignal.Dispose();
        }
    }

    private sealed class NoopNearEndFeed : INearEndRecognitionFeed
    {
        public bool TryAdvanceAudio(long turnId, in AudioSegment segment, long expectedTrackGeneration) => true;
        public bool HasAttachedSession(long turnId) => false;
        public void ResetAudio(long turnId) { }
    }

    private sealed class BlockingRestartWakeupService(
        int blockOnStartCallNumber,
        ManualResetEventSlim startEntered,
        ManualResetEventSlim allowStart) : IWakeupService
    {
        private int _startCount;
        private int _feedCount;
        private int _listening;

        public bool IsListening => Volatile.Read(ref _listening) != 0;
        public int FeedCount => Volatile.Read(ref _feedCount);
        public event EventHandler<WakeupEventArgs>? WakeupDetected;

        public void Start()
        {
            int call = Interlocked.Increment(ref _startCount);
            if (call == blockOnStartCallNumber)
            {
                startEntered.Set();
                if (!allowStart.Wait(TimeSpan.FromSeconds(5)))
                    throw new TimeoutException("Timed out waiting for allowStart in BlockingRestartWakeupService.");
            }

            Volatile.Write(ref _listening, 1);
        }

        public void Stop() => Volatile.Write(ref _listening, 0);

        public void FeedAudio(ReadOnlySpan<float> audioData) => Interlocked.Increment(ref _feedCount);

        public void RaiseWakeup(WakeupEventArgs args) => WakeupDetected?.Invoke(this, args);

        public void Dispose() { }
    }

    private sealed class RecordingSpeakerVerifier : ISpeakerVerifier
    {
        private readonly ScriptedSpeakerVerifier _inner = new(TimeSpan.FromMilliseconds(200));

        public RecordingSpeakerVerifier(int sampleRate)
        {
            Descriptor = IdentityCaptureDescriptor.Create(sampleRate, 1, SampleFormat.Float32, false, false, null);
        }

        public List<ResolvedNearEndQuality> QualityCalls { get; } = [];
        public List<(long Epoch, long Start, long End, int Length, bool Converged)> LinearCalls { get; } = [];

        public IdentityCaptureDescriptor Descriptor { get; }
        public SpeakerDecisionPolicy Policy => _inner.Policy;
        public AudioRetentionRequirement RetentionRequirement => _inner.RetentionRequirement;
        public IReadOnlyList<AssistantUserProfile> EnrolledUsers => _inner.EnrolledUsers;
        public bool TryGetConditioningEmbedding(string userId, out ReadOnlyMemory<float> embedding)
            => _inner.TryGetConditioningEmbedding(userId, out embedding);
        public void Start() { }
        public Task StopAsync(CancellationToken cancellationToken = default) => Task.CompletedTask;
        public void SetPlaybackActive(bool active) { }
        public void OnIdentityCapture(in IdentityCaptureFrame frame) { }
        public void ObserveNearEndQuality(in ResolvedNearEndQuality quality) => QualityCalls.Add(quality);
        public void ObserveLinearAecAudio(long streamEpoch, long startSample, long endSampleExclusive, ReadOnlySpan<float> audio, bool isConverged)
            => LinearCalls.Add((streamEpoch, startSample, endSampleExclusive, audio.Length, isConverged));
        public SpeakerCandidateId NewCandidateId() => _inner.NewCandidateId();
        public SpeakerVerificationResult Evaluate(in SpeakerEvidenceQuery query) => _inner.Evaluate(in query);
        public Task<SpeakerVerificationResult> WaitForDecisionAsync(SpeakerEvidenceQuery query, TimeSpan timeout, CancellationToken cancellationToken = default)
            => _inner.WaitForDecisionAsync(query, timeout, cancellationToken);
        public void Cancel(SpeakerCandidateId candidateId) { }
        public TimeSpan GetInferenceTimeout(SpeakerVerificationPurpose purpose) => _inner.GetInferenceTimeout(purpose);
        public void Dispose() => _inner.Dispose();
    }

    private sealed class HopEmittingDetector(long hopSourceSpan) : IPlaybackBargeInDetector
    {
        public DtdFrameResult ProcessFrame(
            in DuplexAudioFrame frame,
            in DtdFrameRequest request,
            Span<ResolvedNearEndQuality> qualityDestination = default,
            Span<float> linearAecSamplesDestination = default,
            Span<LinearAecHopMetadata> linearAecMetadataDestination = default)
        {
            int qCount = 0;
            if (request.QualityObservationEnabled && !qualityDestination.IsEmpty)
            {
                qualityDestination[0] = new ResolvedNearEndQuality(frame.StreamEpoch, frame.StartSample, frame.StartSample + hopSourceSpan, 0.9f, true, false);
                qCount = 1;
            }

            int lCount = 0;
            if (request.QualityObservationEnabled && !linearAecMetadataDestination.IsEmpty && linearAecSamplesDestination.Length >= 320)
            {
                linearAecSamplesDestination[..320].Fill(0.15f);
                linearAecMetadataDestination[0] = new LinearAecHopMetadata(frame.StreamEpoch, frame.StartSample, frame.StartSample + hopSourceSpan, true);
                lCount = 1;
            }

            return new DtdFrameResult(new DtdProcessBatch(1, 1, true, false, false, RenderTimelineStatus.Valid), default, default, qCount, lCount);
        }

        public DtdProcessBatch Push(
            in DuplexAudioFrame frame,
            RenderDelayHint? primaryAecDelay,
            bool decisionEnabled,
            bool echoLearningEnabled = true,
            bool qualityObservationEnabled = false)
            => default;

        public int DrainResolvedQualities(Span<ResolvedNearEndQuality> destination) => 0;

        public bool TryDequeueLinearAecHop(
            Span<float> destination,
            out long streamEpoch,
            out long startSample,
            out long endSampleExclusive,
            out bool isConverged)
        {
            streamEpoch = 0;
            startSample = 0;
            endSampleExclusive = 0;
            isConverged = false;
            return false;
        }

        public BargeInDecision GetRecentDecision(TimeSpan window, int minDurationMs, float minRms) => default;
        public RenderAwareBargeInSnapshot GetSnapshot() => default;
        public void ResetDecisionState() { }
        public void ResetStream() { }
        public void Dispose() { }
    }
}
