using System.Collections.Concurrent;
using System.Runtime.CompilerServices;
using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.Kernel;
using VoiceBox.Assistant.Kernel.Models;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.Recognition.Formatting;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Profiles;
using VoiceBox.Assistant.Modules.TurnBoundary.Controllers;
using VoiceBox.Assistant.Modules.Wakeup.Controllers;
using VoiceBox.Assistant.Modules.Wakeup.Models;
using VoiceBox.Assistant.Modules.Wakeup.Policies;
using VoiceBox.Assistant.Runtime.Control;
using VoiceBox.Assistant.Runtime.Control.Models;
using VoiceBox.Assistant.Runtime.Control.State;
using VoiceBox.Assistant.Runtime.Lifecycle;
using VoiceBox.Assistant.Runtime.Lifecycle.Controllers;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.AudioService;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.SpeakerService;
using VoiceBox.Core.Services.VadService;
using VoiceBox.Core.Services.VadService.Models;
using VoiceBox.Core.Services.WakeupService;
using VoiceBox.Core.Services.WakeupService.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class WakeupFollowUpAndReplayTests
{
    private const int SampleRate = 16000;

    [Theory]
    [InlineData("", "小木小木", true)]
    [InlineData("   ", "小木小木", true)]
    [InlineData("。。。", "小木小木", true)]
    [InlineData("嗯", "小木小木", true)]
    [InlineData("啊", "小木小木", true)]
    [InlineData("uh", "小木小木", true)]
    [InlineData("木", "小木小木", true)]
    [InlineData("小木", "小木小木", true)]
    [InlineData("木小木", "小木小木", true)]
    [InlineData("小木，小木。", "小木小木", true)]
    [InlineData("小智", "你好小智", true)]
    [InlineData("你好", "你好小智", false)]
    [InlineData("停", "小木小木", false)]
    [InlineData("关灯", "小木小木", false)]
    [InlineData("再见", "小木小木", false)]
    [InlineData("今天天气怎么样", "小木小木", false)]
    [InlineData("嗯，今天天气怎么样", "小木小木", false)]
    [InlineData("今天天气怎么样", "", false)]
    [InlineData("木", null, false)]
    public void ShouldNormalizeWakeupFollowUpText_VariousInputs_MatchesExpected(string text, string? keyword, bool expected)
    {
        bool actual = AsrTextNormalizer.ShouldNormalizeWakeupFollowUpText(text, keyword);

        Assert.Equal(expected, actual);
    }

    [Fact]
    public void TurnStateMachine_TryStartWakeupKeywordTurn_EnforcesIdleAndContinuousWakeModeInvariants()
    {
        TurnState activeIdle = TurnState.Initial with
        {
            ConversationState = AssistantState.Idle,
            WakeMode = AssistantWakeMode.ContinuousConversation,
            NextTurnOrdinal = 3,
        };

        Assert.True(TurnStateMachine.TryStartWakeupKeywordTurn(
            activeIdle,
            turnId: 3,
            out TurnState thinking,
            activeUserId: "alice",
            authSource: TurnUserAuthSource.WakeupVoiceprint));
        Assert.Equal(AssistantState.Thinking, thinking.ConversationState);
        Assert.Equal(3, thinking.TurnId);
        Assert.Equal(4, thinking.NextTurnOrdinal);
        Assert.Equal("alice", thinking.ActiveUserId);
        Assert.Equal("alice", thinking.SessionFocusUserId);
        Assert.Equal(TurnUserAuthSource.WakeupVoiceprint, thinking.AuthSource);
        Assert.Equal(TurnOnceFlags.RecognitionCompleted, thinking.CompletedFlags);

        // WaitingForWakeWord, Disabled, non-Idle state, and stale turnId must all be rejected.
        Assert.False(TurnStateMachine.TryStartWakeupKeywordTurn(activeIdle with { WakeMode = AssistantWakeMode.WaitingForWakeWord }, 3, out _));
        Assert.False(TurnStateMachine.TryStartWakeupKeywordTurn(activeIdle with { WakeMode = AssistantWakeMode.Disabled }, 3, out _));
        Assert.False(TurnStateMachine.TryStartWakeupKeywordTurn(thinking, 4, out _));
        Assert.False(TurnStateMachine.TryStartWakeupKeywordTurn(activeIdle, 2, out _));
    }

    [Fact]
    public void WakeupPreRollTimeline_ComputeClampedWakeEndCaptureSample_ClampsCausalAndNegativeBounds()
    {
        var timeline = new WakeupPreRollTimeline(preRollSamples: 8000, sampleRate: SampleRate, channels: 1, speakerLeadInMs: 100, postWakeTailGuardMs: 100);
        Assert.Equal(1234L, timeline.ComputeClampedWakeEndCaptureSample(new WakeupEventArgs("小木小木", 90, 50, 400, 0), 1234L));

        var origin = new CaptureRange(1, 0, 0, 1000, 1000, 0);
        timeline.SetOrigin(in origin);

        // Normal FsmnKws case: wakeEnd (1000 + 500ms = 9000) < captureEnd (13000) -> exact 9000.
        var normalWake = new WakeupEventArgs("小木小木", 90, 50, durationMs: 300, startTimeMs: 200);
        Assert.Equal(9000L, timeline.ComputeClampedWakeEndCaptureSample(normalWake, captureEndSample: 13_000));

        // OpenWakeWord-style case: startTimeMs == captureEnd, durationMs == 80 -> clamped to captureEnd.
        var endTriggeredWake = new WakeupEventArgs("小木小木", 90, 50, durationMs: 80, startTimeMs: 750);
        Assert.Equal(13_000L, timeline.ComputeClampedWakeEndCaptureSample(endTriggeredWake, captureEndSample: 13_000));

        // Negative StartTimeMs clamps to detector origin; captureEnd <= origin never throws.
        var negativeStart = new WakeupEventArgs("小木小木", 90, 50, durationMs: 100, startTimeMs: -50);
        Assert.Equal(1000L, timeline.ComputeWakeStartCaptureSample(negativeStart));
        Assert.Equal(500L, timeline.ComputeClampedWakeEndCaptureSample(normalWake, captureEndSample: 500));
    }

    [Fact]
    public void WakeupSessionGate_AfterSkippedFramesFromPlaybackGuard_ReanchorsAndPreventsClockDrift()
    {
        // Regression for P0-1: PlaybackStartupGuard / unowned playback skips WakeupSessionGate.OnAudio.
        // Without ExpectedNextSample gap detection, KWS clock drifts permanently behind AudioBuffer.Processed.
        using var kws = new SampleCountingWakeupService(SampleRate);
        using var gate = new WakeupSessionGate(
            kws,
            preRollSamples: Ms(2500),
            idleTimeout: TimeSpan.FromSeconds(30),
            sampleRate: SampleRate,
            channels: 1,
            speakerLeadInMs: 400,
            speakerEvidence: null,
            logger: NullLogger.Instance);
        gate.Start();

        float[] chunk = new float[Ms(100)];
        // Feed 0..500ms continuously; first wakeup enters ContinuousConversation.
        long cursor = 0;
        for (int i = 0; i < 4; i++)
        {
            _ = gate.OnAudio(MakeFrame(cursor, chunk));
            cursor += chunk.Length;
        }
        kws.ArmOnNextFeed(keyword: "小木小木", startOffsetMs: 0, durationMs: 300);
        WakeupAudioDecision first = gate.OnAudio(MakeFrame(cursor, chunk));
        cursor += chunk.Length;
        Assert.NotNull(first.Wakeup);
        Assert.Equal(1, first.WakeupGeneration);
        Assert.Equal(AssistantWakeMode.ContinuousConversation, gate.Mode);

        // Simulate 500ms skipped during PlaybackStartupGuard (cursor jumps by 8000 samples without feeding gate).
        cursor += Ms(500);

        // Next contiguous stream after playback guard: 100ms silence + 400ms wake word + 120ms guard + 200ms command.
        long postGuardOrigin = cursor;
        int restartsBeforeGap = kws.StartCount;
        _ = gate.OnAudio(MakeFrame(cursor, new float[Ms(100)]));
        cursor += Ms(100);
        Assert.True(kws.StartCount > restartsBeforeGap, "Expected KWS restart after skipped capture gap.");

        // Feed 400ms wake word + post-wake (DefaultPostWakeTailGuardMs + 200ms command); KWS sees wake word at relative t=100ms, dur=400ms.
        int guardMs = WakeupSessionGate.DefaultPostWakeTailGuardMs;
        kws.ArmOnNextFeed(keyword: "小木小木", startOffsetMs: 100, durationMs: 400);
        WakeupAudioDecision second = gate.OnAudio(MakeFrame(cursor, new float[Ms(400 + guardMs + 200)]));
        cursor += Ms(400 + guardMs + 200);

        // Assert: Zero drift -> wakeEnd = postGuardOrigin + 500ms, replay = [postGuardOrigin + 500ms + guardMs, postGuardOrigin + 700ms + guardMs) (200ms).
        Assert.NotNull(second.Wakeup);
        Assert.Equal(2, second.WakeupGeneration);
        Assert.Equal(postGuardOrigin + Ms(500), second.WakeEndSample);
        Assert.Equal(new AudioSegment(1, postGuardOrigin + Ms(500 + guardMs), postGuardOrigin + Ms(700 + guardMs)), second.ReplaySegment);
    }

    [Theory]
    [InlineData(500, true, true)]
    [InlineData(501, true, false)]
    [InlineData(700, true, false)]
    [InlineData(701, false, false)]
    public void SpeechBoundaryIngress_FollowUpWindow_UsesEndSampleExclusiveEvenWhenStartPulledBackByPreSpeechPadding(
        int detectionAfterWakeEndMs,
        bool expectedHasFollowUp,
        bool expectedSeamlessAuth)
    {
        // Arrange: WakeEnd = 10000; SeamlessAuthEnd = +500ms (18000); Deadline = +700ms (21200).
        // Simulate FireRedVAD PreSpeechPaddingMs=300ms pulling StartSample well inside SeamlessAuth even when
        // EndSampleExclusive crosses SeamlessAuth or Deadline.
        using var mailbox = new ControlMailbox();
        var stateStore = new TurnStateStore();
        stateStore.Publish(TurnState.Initial with { WakeMode = AssistantWakeMode.ContinuousConversation });
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        using var lifecycle = new AssistantLifecycle(tasks, NullLogger.Instance);
        var speakerGate = new VadSpeakerGate(speaker: null, mailbox, tasks, lifecycle, NullLogger.Instance);
        var ingress = new SpeechBoundaryIngress(mailbox, stateStore, 200, 0.02f, nearEnd: null, speakerGate);

        const long wakeEnd = 10_000;
        var followUp = new WakeupFollowUp(
            Id: 1,
            WakeupGeneration: 1,
            AdmissionEpoch: 0,
            Keyword: "小木小木",
            Duration: TimeSpan.FromMilliseconds(400),
            UserId: "alice",
            StreamEpoch: 1,
            WakeEndSample: wakeEnd,
            DeadlineSample: wakeEnd + Ms(700),
            SeamlessAuthEndSample: wakeEnd + Ms(500));
        Assert.True(ingress.TryBeginWakeupReplay(0, authorizeReplay: false, "alice", followUp, out WakeupFollowUp bound));
        Assert.Equal(ingress.AdmissionEpoch, bound.AdmissionEpoch);

        long detectionSample = wakeEnd + Ms(detectionAfterWakeEndMs);
        long paddedStartSample = Math.Max(0, detectionSample - Ms(300));
        var seg = new AudioSegment(1, paddedStartSample, detectionSample);

        // Act
        ingress.OnSpeechStarted(this, new VadSpeechEventArgs(VadSpeechEventKind.SpeechStarted, seg, seg, TimeSpan.FromMilliseconds(300)));

        // Assert
        Assert.True(mailbox.TryReadCriticalForTest(out ControlMessage msg));
        Assert.Equal(ControlMessageKind.SpeechStarted, msg.Kind);
        Assert.Equal(expectedHasFollowUp, msg.Payload is WakeupFollowUp);
        Assert.Equal(expectedSeamlessAuth, msg.Flag2);
        Assert.Equal(expectedHasFollowUp, ingress.IsInSpeechAtOrBefore(followUp.DeadlineSample));
    }

    [Fact]
    public void SpeechBoundaryIngress_DiscardedBriefBreathInFollowUpWindow_PreservesFollowUpForNextSpeech()
    {
        // Regression for P1-1: first OnSpeechStarted must not strip _pendingWakeupFollowUp before confirmation.
        using var mailbox = new ControlMailbox();
        var stateStore = new TurnStateStore();
        stateStore.Publish(TurnState.Initial with { WakeMode = AssistantWakeMode.ContinuousConversation });
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        using var lifecycle = new AssistantLifecycle(tasks, NullLogger.Instance);
        var speakerGate = new VadSpeakerGate(speaker: null, mailbox, tasks, lifecycle, NullLogger.Instance);
        var ingress = new SpeechBoundaryIngress(mailbox, stateStore, 200, 0.02f, nearEnd: null, speakerGate);

        const long wakeEnd = 10_000;
        var followUp = new WakeupFollowUp(
            Id: 1,
            WakeupGeneration: 1,
            AdmissionEpoch: 0,
            Keyword: "小木小木",
            Duration: TimeSpan.FromMilliseconds(400),
            UserId: "alice",
            StreamEpoch: 1,
            WakeEndSample: wakeEnd,
            DeadlineSample: wakeEnd + Ms(700),
            SeamlessAuthEndSample: wakeEnd + Ms(500));
        Assert.True(ingress.TryBeginWakeupReplay(0, authorizeReplay: false, "alice", followUp, out _));

        // 1. Brief breath at +150ms -> SpeechStarted + SpeechEnded (discarded by candidate gate, ClearWakeupFollowUp NOT called).
        var breath = new AudioSegment(1, wakeEnd + Ms(120), wakeEnd + Ms(180));
        ingress.OnSpeechStarted(this, new VadSpeechEventArgs(VadSpeechEventKind.SpeechStarted, breath, breath, TimeSpan.FromMilliseconds(60)));
        ingress.OnSpeechEnded(this, new VadSpeechEventArgs(VadSpeechEventKind.SpeechEnded, breath, AudioSegment.Empty, TimeSpan.FromMilliseconds(60)));

        // 2. Real command starts at +320ms inside the same follow-up & seamless window.
        var command = new AudioSegment(1, wakeEnd + Ms(240), wakeEnd + Ms(320));
        ingress.OnSpeechStarted(this, new VadSpeechEventArgs(VadSpeechEventKind.SpeechStarted, command, command, TimeSpan.FromMilliseconds(80)));

        Assert.True(mailbox.TryReadCriticalForTest(out ControlMessage breathStart));
        Assert.True(mailbox.TryReadCriticalForTest(out ControlMessage breathEnd));
        Assert.True(mailbox.TryReadCriticalForTest(out ControlMessage commandStart));
        Assert.Equal(ControlMessageKind.SpeechStarted, breathStart.Kind);
        Assert.Equal(ControlMessageKind.SpeechEnded, breathEnd.Kind);
        Assert.Equal(ControlMessageKind.SpeechStarted, commandStart.Kind);
        Assert.IsType<WakeupFollowUp>(commandStart.Payload);
        Assert.True(commandStart.Flag2);
        Assert.Equal("alice", commandStart.Text);
    }

    [Fact]
    public async Task PureWakeup_NoFollowUpSpeech_NormalizesToKeywordWithExactEo06OrderWithoutInvokingAsr()
    {
        // Arrange
        var duplex = new FakeAudioDuplexService();
        var vad = new EnergyThresholdVadService();
        var wakeup = new FakeWakeupService { Keyword = "小木小木", StartTimeMs = 0, DurationMs = 400 };
        var asr = new FakeAsrService { ResultText = "想摸想摸" };
        var conversation = new RecordingConversationSession(["在呢，", "怎么了？"]);
        using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
            .UseAudio(duplex)
            .UseVad(vad)
            .UseAsr(asr)
            .UseConversation(conversation)
            .UseTts(new FakeTtsService())
            .AddWakeup(wakeup)
            .Build();

        var orderedEvents = new ConcurrentQueue<string>();
        var spokeEvents = new ConcurrentQueue<UserSpokeEventArgs>();
        var replied = new TaskCompletionSource<ResponsePlayedEventArgs>(TaskCreationOptions.RunContinuationsAsynchronously);
        var returnedIdle = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        assistant.WakeupDetected += (_, e) => orderedEvents.Enqueue($"Wakeup:{e.Wakeup.Keyword}");
        assistant.UserSpoke += (_, e) =>
        {
            spokeEvents.Enqueue(e);
            orderedEvents.Enqueue($"UserSpoke:{e.Text}");
        };
        assistant.StateChanged += (_, e) =>
        {
            orderedEvents.Enqueue($"State:{e.From}->{e.To}");
            if (replied.Task.IsCompleted && e.To == AssistantState.Idle)
                returnedIdle.TrySetResult();
        };
        assistant.ResponsePlayed += (_, e) =>
        {
            orderedEvents.Enqueue($"Replied:{e.Text}");
            replied.TrySetResult(e);
        };

        await assistant.StartAsync();

        // Act: 400ms wake word + 250ms post-wake silence, then 550ms silence past 700ms follow-up window.
        wakeup.EmitOnNextFeed = true;
        _ = duplex.EmitProcessedCapture(ConcatRuns((0.15f, Ms(400)), (0f, Ms(250))));
        _ = duplex.EmitProcessedCapture(new float[Ms(550)]);

        ResponsePlayedEventArgs reply = await replied.Task.WaitAsync(TimeSpan.FromSeconds(5));
        if (assistant.State != AssistantState.Idle)
            await returnedIdle.Task.WaitAsync(TimeSpan.FromSeconds(5));

        // Assert: Normalized directly to exact wake word, zero ASR calls, EO-06 UserSpoke < Idle->Thinking.
        UserSpokeEventArgs spoke = Assert.Single(spokeEvents);
        Assert.Equal("小木小木", spoke.Text);
        Assert.Equal(TimeSpan.FromMilliseconds(400), spoke.SpeechDuration);
        Assert.Equal("在呢，怎么了？", reply.Text);
        Assert.Equal(0, asr.StartCount);
        ConversationRequest request = Assert.Single(conversation.Requests);
        Assert.Equal("小木小木", request.Text);
        Assert.Equal(ConversationTurnTriggerKind.Wakeup, request.Metadata?.TriggerKind);
        Assert.Equal(AssistantWakeMode.ContinuousConversation, assistant.WakeMode);

        string[] trace = orderedEvents.ToArray();
        int idxWakeup = Array.IndexOf(trace, "Wakeup:小木小木");
        int idxSpoke = Array.IndexOf(trace, "UserSpoke:小木小木");
        int idxThinking = Array.IndexOf(trace, "State:Idle->Thinking");
        Assert.True(idxWakeup >= 0 && idxSpoke > idxWakeup && idxThinking > idxSpoke, $"Unexpected event order: {string.Join(", ", trace)}");
        await assistant.StopAsync();
    }

    [Fact]
    public async Task PureWakeup_AfterVadResetMidSpeech_ClearsInSpeechAndNormalizesToKeyword()
    {
        // Regression for dsh P1-1: if VAD resets while mid-speech (no OnSpeechEnded raised),
        // SpeechBoundaryIngress._inSpeech must be cleared so subsequent pure wakeup is never stuck.
        var duplex = new FakeAudioDuplexService();
        var vad = new EnergyThresholdVadService();
        var wakeup = new FakeWakeupService { Keyword = "小木小木", StartTimeMs = 0, DurationMs = 400 };
        var asr = new FakeAsrService { ResultText = "不应调用ASR" };
        var conversation = new RecordingConversationSession(["在呢。"]);
        using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
            .UseAudio(duplex)
            .UseVad(vad)
            .UseAsr(asr)
            .UseConversation(conversation)
            .UseTts(new FakeTtsService())
            .AddWakeup(wakeup)
            .Build();

        var spoke = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
        assistant.UserSpoke += (_, e) => spoke.TrySetResult(e.Text);

        await assistant.StartAsync();

        // 1. Trigger initial wakeup and leave VAD mid-speech (100ms speech, no silence to end it -> _inSpeech == true).
        wakeup.EmitOnNextFeed = true;
        _ = duplex.EmitProcessedCapture(ConcatRuns((0.15f, Ms(400)), (0.08f, Ms(120)), (0.15f, Ms(100))));

        // 2. Immediately trigger a second in-session pure wakeup while VAD was mid-speech (VAD Reset() fires without OnSpeechEnded).
        wakeup.StartTimeMs = 0;
        wakeup.EmitOnNextFeed = true;
        _ = duplex.EmitProcessedCapture(ConcatRuns((0.15f, Ms(400)), (0f, Ms(250))));
        _ = duplex.EmitProcessedCapture(new float[Ms(550)]);

        string userText = await spoke.Task.WaitAsync(TimeSpan.FromSeconds(5));

        // Assert: Pure wakeup must expire and commit "小木小木" rather than staying hung on stale _inSpeech.
        Assert.Equal("小木小木", userText);
        Assert.Equal(0, asr.StartCount);
        await assistant.StopAsync();
    }

    [Fact]
    public async Task PureWakeup_ShortIdleTimeoutShorterThanFollowUpWindow_DoesNotDropWakeupTurn()
    {
        // Regression for dsh P2-1: idle timeout shorter than follow-up window must not kick back to WaitingForWakeWord mid-follow-up.
        var duplex = new FakeAudioDuplexService();
        var vad = new EnergyThresholdVadService();
        var wakeup = new FakeWakeupService { Keyword = "小木小木", StartTimeMs = 0, DurationMs = 400 };
        var asr = new FakeAsrService();
        var conversation = new RecordingConversationSession(["在呢。"]);
        using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
            .UseAudio(duplex)
            .UseVad(vad)
            .UseAsr(asr)
            .UseConversation(conversation)
            .UseTts(new FakeTtsService())
            .AddWakeup(wakeup)
            .UseOptions(o => o.Wakeup.IdleTimeout = TimeSpan.FromMilliseconds(50))
            .Build();

        var spoke = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
        assistant.UserSpoke += (_, e) => spoke.TrySetResult(e.Text);

        await assistant.StartAsync();

        // Emit wakeup, wait 100ms (> 50ms idle timeout!) during active follow-up window, then finish silence past 700ms deadline.
        wakeup.EmitOnNextFeed = true;
        _ = duplex.EmitProcessedCapture(ConcatRuns((0.15f, Ms(400)), (0f, Ms(250))));
        await Task.Delay(100);
        _ = duplex.EmitProcessedCapture(new float[Ms(550)]);

        string userText = await spoke.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.Equal("小木小木", userText);
        Assert.Equal(0, asr.StartCount);
        await assistant.StopAsync();
    }

    [Fact]
    public async Task PureWakeup_NonContinuousMode_NormalizesToKeywordAndReturnsToWakeWord()
    {
        // Arrange
        var duplex = new FakeAudioDuplexService();
        var vad = new EnergyThresholdVadService();
        var wakeup = new FakeWakeupService { Keyword = "小木小木", StartTimeMs = 0, DurationMs = 400 };
        var asr = new FakeAsrService { ResultText = "想不" };
        var conversation = new RecordingConversationSession(["我在。"]);
        using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
            .UseAudio(duplex)
            .UseVad(vad)
            .UseAsr(asr)
            .UseConversation(conversation)
            .UseTts(new FakeTtsService())
            .AddWakeup(wakeup)
            .UseOptions(o => o.Wakeup.EnableContinuousConversation = false)
            .Build();

        var spoke = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
        var returnedToWakeWord = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        assistant.UserSpoke += (_, e) => spoke.TrySetResult(e.Text);
        assistant.WakeModeChanged += (_, e) =>
        {
            if (e.From == AssistantWakeMode.ContinuousConversation && e.To == AssistantWakeMode.WaitingForWakeWord)
                returnedToWakeWord.TrySetResult();
        };

        await assistant.StartAsync();

        // Act
        wakeup.EmitOnNextFeed = true;
        _ = duplex.EmitProcessedCapture(ConcatRuns((0.15f, Ms(400)), (0f, Ms(250))));
        _ = duplex.EmitProcessedCapture(new float[Ms(550)]);

        string userText = await spoke.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await returnedToWakeWord.Task.WaitAsync(TimeSpan.FromSeconds(5));

        // Assert
        Assert.Equal("小木小木", userText);
        Assert.Equal(0, asr.StartCount);
        Assert.Equal(AssistantWakeMode.WaitingForWakeWord, assistant.WakeMode);
        await assistant.StopAsync();
    }

    [Fact]
    public async Task PureWakeup_BriefDiscardedTailDuringFollowUp_StillNormalizesToKeyword()
    {
        // Arrange: ListeningMinRms=0.02 discards a 100ms soft breath (0.022f diluted by trailing silence to RMS < 0.02).
        var duplex = new FakeAudioDuplexService();
        var vad = new EnergyThresholdVadService();
        var wakeup = new FakeWakeupService { Keyword = "小木小木", StartTimeMs = 0, DurationMs = 400 };
        var asr = new FakeAsrService { ResultText = "想不" };
        var conversation = new RecordingConversationSession(["在呢。"]);
        using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
            .UseAudio(duplex)
            .UseVad(vad)
            .UseAsr(asr)
            .UseConversation(conversation)
            .UseTts(new FakeTtsService())
            .AddWakeup(wakeup)
            .Build();

        var spoke = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
        assistant.UserSpoke += (_, e) => spoke.TrySetResult(e.Text);

        await assistant.StartAsync();

        // Act: 400ms wake + guard + 100ms soft breath (0.022f), then 750ms silence to discard candidate & expire follow-up.
        wakeup.EmitOnNextFeed = true;
        _ = duplex.EmitProcessedCapture(ConcatRuns((0.15f, Ms(400)), (0.08f, Ms(WakeupSessionGate.DefaultPostWakeTailGuardMs)), (0.022f, Ms(100))));
        _ = duplex.EmitProcessedCapture(new float[Ms(750)]);

        string userText = await spoke.Task.WaitAsync(TimeSpan.FromSeconds(5));

        // Assert
        Assert.Equal("小木小木", userText);
        Assert.Equal(0, asr.StartCount);
        await assistant.StopAsync();
    }

    [Fact]
    public async Task OneShotWakeup_ZeroPauseCommand_ReplaysOnlyPostWakeAudioAndSkipsPureWakeupFallback()
    {
        // Arrange
        var duplex = new FakeAudioDuplexService();
        var vad = new EnergyThresholdVadService();
        var wakeup = new FakeWakeupService { Keyword = "小木小木", StartTimeMs = 0, DurationMs = 400 };
        var asr = new FakeAsrService { ResultText = "今天天气怎么样" };
        var conversation = new RecordingConversationSession(["今天晴天。"]);
        using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
            .UseAudio(duplex)
            .UseVad(vad)
            .UseAsr(asr)
            .UseConversation(conversation)
            .UseTts(new FakeTtsService())
            .AddWakeup(wakeup)
            .Build();

        var spokeTexts = new ConcurrentQueue<string>();
        var firstSpoke = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
        var replied = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var returnedIdle = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        assistant.UserSpoke += (_, e) =>
        {
            spokeTexts.Enqueue(e.Text);
            firstSpoke.TrySetResult(e.Text);
        };
        assistant.ResponsePlayed += (_, _) => replied.TrySetResult();
        assistant.StateChanged += (_, e) =>
        {
            if (replied.Task.IsCompleted && e.To == AssistantState.Idle)
                returnedIdle.TrySetResult();
        };

        await assistant.StartAsync();

        // Act: 400ms wake word (0.1f) + decaying wake tail (40ms 0.05f + 20ms 0.002f closure) + 250ms command (0.5f),
        // followed by 300ms live command (0.5f) and trailing silence past the follow-up window.
        wakeup.EmitOnNextFeed = true;
        _ = duplex.EmitProcessedCapture(ConcatRuns((0.1f, Ms(400)), (0.05f, Ms(40)), (0.002f, Ms(20)), (0.5f, Ms(250))));
        _ = duplex.EmitProcessedCapture(ConcatRuns((0.5f, Ms(300))));
        _ = duplex.EmitProcessedCapture(new float[Ms(700)]);

        string userText = await firstSpoke.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await replied.Task.WaitAsync(TimeSpan.FromSeconds(5));
        if (assistant.State != AssistantState.Idle)
            await returnedIdle.Task.WaitAsync(TimeSpan.FromSeconds(5));

        // Emit extra silence after turn completes to prove no stale pure-wakeup turn fires.
        _ = duplex.EmitProcessedCapture(new float[Ms(500)]);
        await assistant.StopAsync();

        // Assert: ASR received post-wake 0.5f command audio (at most the 20ms 0.002f silence lead-in, zero 0.1f wake word or 0.05f tail).
        Assert.Equal("今天天气怎么样", userText);
        Assert.Single(spokeTexts);
        Assert.Equal(1, asr.StartCount);
        Assert.NotEmpty(asr.FedChunks);
        Assert.All(asr.FedChunks, static chunk => Assert.All(chunk, static s => Assert.True(s is 0.5f or 0.002f or 0f, $"Unexpected pre-wake sample {s}")));
        Assert.Contains(asr.FedChunks, static chunk => chunk.Any(static s => s == 0.5f));
        ConversationRequest request = Assert.Single(conversation.Requests);
        Assert.Equal("今天天气怎么样", request.Text);
        Assert.Equal(ConversationTurnTriggerKind.Wakeup, request.Metadata?.TriggerKind);
    }

    [Fact]
    public async Task OneShotWakeup_ZeroPauseCoarticulatedFirstSyllable_RecoversClippedOnsetIntoAsr()
    {
        // Regression for clipped first syllable ("小木小木帮我查一下..." -> "我查一下..."):
        // Wake word ends at 380ms, 10ms bilabial closure valley at [380,390)ms, first syllable "帮" (0.4f) starts at 390ms
        // while KWS reports wakeEnd=400ms (10ms lookahead smear) and replay starts at wakeEnd + 60ms = 460ms (mid-"帮").
        // WakeupOnsetRecovery must recover the full [380..460)ms onset so ASR receives every sample of "帮" without leaking 0.15f wake audio.
        var duplex = new FakeAudioDuplexService();
        var vad = new EnergyThresholdVadService();
        var wakeup = new FakeWakeupService { Keyword = "小木小木", StartTimeMs = 0, DurationMs = 400 };
        var asr = new FakeAsrService { ResultText = "帮我查一下今天天气怎么样" };
        var conversation = new RecordingConversationSession(["好的。"]);
        using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
            .UseAudio(duplex)
            .UseVad(vad)
            .UseAsr(asr)
            .UseConversation(conversation)
            .UseTts(new FakeTtsService())
            .AddWakeup(wakeup)
            .Build();

        var spoke = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
        var replied = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        assistant.UserSpoke += (_, e) => spoke.TrySetResult(e.Text);
        assistant.AssistantReplied += (_, _) => replied.TrySetResult();

        await assistant.StartAsync();

        // 380ms wake word (0.15f) + 10ms closure dip (0.004f) + 110ms first syllable "帮" (0.4f) + 250ms rest "我查一下..." (0.5f).
        wakeup.EmitOnNextFeed = true;
        _ = duplex.EmitProcessedCapture(ConcatRuns((0.15f, Ms(380)), (0.004f, Ms(10)), (0.4f, Ms(110)), (0.5f, Ms(250))));
        _ = duplex.EmitProcessedCapture(new float[Ms(700)]);

        string userText = await spoke.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await replied.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await assistant.StopAsync();

        Assert.Equal("帮我查一下今天天气怎么样", userText);
        Assert.Equal(1, asr.StartCount);
        float[] fed = asr.FedChunks.SelectMany(static chunk => chunk).ToArray();
        int firstSyllableSamples = fed.Count(static s => s == 0.4f);
        Assert.Equal(Ms(110), firstSyllableSamples);
        Assert.DoesNotContain(0.15f, fed);
    }

    [Fact]
    public void WakeupOnsetRecovery_StopClosureBeforeWakeEnd_BacktracksToClosureValley()
    {
        // Wake word (0.08f) ends at 370ms, 10ms closure dip (0.010f) at [370,380)ms, command (0.09f) from 380ms..540ms.
        // KWS reports wakeEnd=400ms (30ms late), replayStart=460ms, VAD confirms at 540ms (detectDelta=80ms).
        var track = new AudioTrack(Ms(2000));
        float[] pcm = ConcatRuns((0.08f, Ms(370)), (0.010f, Ms(10)), (0.09f, Ms(160)));
        _ = track.Write(pcm, new AudioSegment(1, 0, pcm.Length));
        WakeupFollowUp followUp = MakeFollowUp(wakeEndMs: 400, durationMs: 400, replayStartMs: 460);
        var speechSeg = new AudioSegment(1, Ms(460), Ms(540));

        long recovered = WakeupOnsetRecovery.RecoverStartSample(track, in followUp, in speechSeg, SampleRate, channels: 1);

        Assert.Equal(Ms(370), recovered);
    }

    [Fact]
    public void WakeupOnsetRecovery_ShortSilencePauseBeforeReplayStart_StopsInSilenceLeadWithoutReenteringWakeWord()
    {
        // Wake word (0.08f) ends at 400ms, 50ms silence [400,450)ms, command (0.09f) starts at 450ms; replayStart=460ms.
        // Recovery should step back at most 2 quiet lead frames (20ms) before the command onset -> 430ms, never crossing back into <=400ms wake word.
        var track = new AudioTrack(Ms(2000));
        float[] pcm = ConcatRuns((0.08f, Ms(400)), (0f, Ms(50)), (0.09f, Ms(100)));
        _ = track.Write(pcm, new AudioSegment(1, 0, pcm.Length));
        WakeupFollowUp followUp = MakeFollowUp(wakeEndMs: 400, durationMs: 400, replayStartMs: 460);
        var speechSeg = new AudioSegment(1, Ms(460), Ms(540));

        long recovered = WakeupOnsetRecovery.RecoverStartSample(track, in followUp, in speechSeg, SampleRate, channels: 1);

        Assert.Equal(Ms(420), recovered);
        Assert.True(recovered > Ms(400));
    }

    [Fact]
    public void WakeupOnsetRecovery_SofterWakeWordBeforeLouderCommand_StartsAtStepOnset()
    {
        // Flat softer wake word (0.02f) up to 380ms, louder command (0.10f) from 380ms..540ms (no local dip, no silence).
        var track = new AudioTrack(Ms(2000));
        float[] pcm = ConcatRuns((0.02f, Ms(380)), (0.10f, Ms(160)));
        _ = track.Write(pcm, new AudioSegment(1, 0, pcm.Length));
        WakeupFollowUp followUp = MakeFollowUp(wakeEndMs: 400, durationMs: 400, replayStartMs: 460);
        var speechSeg = new AudioSegment(1, Ms(460), Ms(540));

        long recovered = WakeupOnsetRecovery.RecoverStartSample(track, in followUp, in speechSeg, SampleRate, channels: 1);

        Assert.Equal(Ms(380), recovered);
    }

    [Fact]
    public void WakeupOnsetRecovery_ContinuousVowelWithoutValley_FallsBackToWakeEnd()
    {
        // Continuous flat energy (0.08f) across wake word and command (vowel-to-vowel coarticulation):
        // must preserve from wakeEnd (400ms) without pulling back before wakeEnd into wake-word vowel.
        var track = new AudioTrack(Ms(2000));
        float[] pcm = ConcatRuns((0.08f, Ms(540)));
        _ = track.Write(pcm, new AudioSegment(1, 0, pcm.Length));
        WakeupFollowUp followUp = MakeFollowUp(wakeEndMs: 400, durationMs: 400, replayStartMs: 460);
        var speechSeg = new AudioSegment(1, Ms(460), Ms(540));

        long recovered = WakeupOnsetRecovery.RecoverStartSample(track, in followUp, in speechSeg, SampleRate, channels: 1);

        Assert.Equal(Ms(400), recovered);
    }

    [Fact]
    public void WakeupOnsetRecovery_DecayingWakeTailIntoSoftBreath_DoesNotPullBackTailEnergy()
    {
        // Regression: louder wake tail (0.08f) fading into weak breath (0.022f) must NOT pull tail energy
        // back into the candidate (which would otherwise inflate RMS past ListeningMinRms and trigger ASR).
        var track = new AudioTrack(Ms(2000));
        float[] pcm = ConcatRuns((0.15f, Ms(400)), (0.08f, Ms(60)), (0.022f, Ms(100)));
        _ = track.Write(pcm, new AudioSegment(1, 0, pcm.Length));
        WakeupFollowUp followUp = MakeFollowUp(wakeEndMs: 400, durationMs: 400, replayStartMs: 460);
        var speechSeg = new AudioSegment(1, Ms(460), Ms(540));

        long recovered = WakeupOnsetRecovery.RecoverStartSample(track, in followUp, in speechSeg, SampleRate, channels: 1);

        Assert.Equal(Ms(460), recovered);
    }

    [Fact]
    public void WakeupOnsetRecovery_GentleDipAfterWakeEnd_SnapsToPostWakeDip()
    {
        // No deep valley (above 0.28 * 0.08 = 0.0224), but gentle dip (0.04f < 0.65 * 0.08 = 0.052) at [430,440)ms after wakeEnd=400ms.
        var track = new AudioTrack(Ms(2000));
        float[] pcm = ConcatRuns((0.08f, Ms(430)), (0.04f, Ms(10)), (0.08f, Ms(100)));
        _ = track.Write(pcm, new AudioSegment(1, 0, pcm.Length));
        WakeupFollowUp followUp = MakeFollowUp(wakeEndMs: 400, durationMs: 400, replayStartMs: 460);
        var speechSeg = new AudioSegment(1, Ms(460), Ms(540));

        long recovered = WakeupOnsetRecovery.RecoverStartSample(track, in followUp, in speechSeg, SampleRate, channels: 1);

        Assert.Equal(Ms(430), recovered);
    }

    [Theory]
    [InlineData(130, true)]
    [InlineData(131, false)]
    [InlineData(200, false)]
    public void WakeupOnsetRecovery_ImmediateOnsetWindowBoundary_MatchesExpected(int detectDeltaMs, bool shouldRecover)
    {
        var track = new AudioTrack(Ms(2000));
        float[] pcm = ConcatRuns((0.08f, Ms(380)), (0.005f, Ms(10)), (0.09f, Ms(300)));
        _ = track.Write(pcm, new AudioSegment(1, 0, pcm.Length));
        WakeupFollowUp followUp = MakeFollowUp(wakeEndMs: 400, durationMs: 400, replayStartMs: 460);
        var speechSeg = new AudioSegment(1, Ms(460), Ms(460 + detectDeltaMs));

        long recovered = WakeupOnsetRecovery.RecoverStartSample(track, in followUp, in speechSeg, SampleRate, channels: 1);

        Assert.Equal(shouldRecover ? Ms(380) : Ms(460), recovered);
    }

    [Fact]
    public void WakeupOnsetRecovery_BoundaryGuards_ReturnsOriginalStartWithoutThrowing()
    {
        var track = new AudioTrack(Ms(1000));
        float[] pcm = ConcatRuns((0.08f, Ms(380)), (0.004f, Ms(10)), (0.09f, Ms(200)));
        _ = track.Write(pcm, new AudioSegment(1, 0, pcm.Length));
        WakeupFollowUp followUp = MakeFollowUp(wakeEndMs: 400, durationMs: 400, replayStartMs: 460);
        var speechSeg = new AudioSegment(1, Ms(460), Ms(540));

        // Null track, invalid format, mismatched start, mismatched epoch, silent ref, and zero duration clamping.
        Assert.Equal(Ms(460), WakeupOnsetRecovery.RecoverStartSample(null, in followUp, in speechSeg, SampleRate, 1));
        Assert.Equal(Ms(460), WakeupOnsetRecovery.RecoverStartSample(track, in followUp, in speechSeg, 0, 1));
        Assert.Equal(Ms(480), WakeupOnsetRecovery.RecoverStartSample(track, in followUp, new AudioSegment(1, Ms(480), Ms(560)), SampleRate, 1));
        Assert.Equal(Ms(460), WakeupOnsetRecovery.RecoverStartSample(track, in followUp, new AudioSegment(2, Ms(460), Ms(540)), SampleRate, 1));

        var silentTrack = new AudioTrack(Ms(1000));
        _ = silentTrack.Write(new float[Ms(600)], new AudioSegment(1, 0, Ms(600)));
        Assert.Equal(Ms(460), WakeupOnsetRecovery.RecoverStartSample(silentTrack, in followUp, in speechSeg, SampleRate, 1));

        // Zero wake duration caps pre-wake backtrack to 0 (cannot backtrack earlier than wakeEnd).
        WakeupFollowUp zeroDuration = followUp with { Duration = TimeSpan.Zero };
        Assert.Equal(Ms(400), WakeupOnsetRecovery.RecoverStartSample(track, in zeroDuration, in speechSeg, SampleRate, 1));

        // Ring buffer overrun: retainedStart=420ms clamps search so recovered start never drops below retainedStart.
        var smallTrack = new AudioTrack(Ms(150));
        _ = smallTrack.Write(pcm[..Ms(570)], new AudioSegment(1, 0, Ms(570)));
        Assert.Equal(Ms(420), smallTrack.GetBounds().RetainedStartSample);
        long clamped = WakeupOnsetRecovery.RecoverStartSample(smallTrack, in followUp, in speechSeg, SampleRate, 1);
        Assert.True(clamped >= Ms(420) && clamped <= Ms(460), $"Expected clamped start in [420ms, 460ms], got {clamped}");
    }

    [Fact]
    public void WakeupOnsetRecovery_Non16kHzStereoFormat_ScalesSampleOffsetsCorrectly()
    {
        const int sr = 48000;
        const int ch = 2;
        static int StereoMs(int ms) => sr * ch * ms / 1000;

        var track = new AudioTrack(StereoMs(1000));
        float[] pcm = ConcatRuns((0.08f, StereoMs(370)), (0.004f, StereoMs(10)), (0.09f, StereoMs(160)));
        _ = track.Write(pcm, new AudioSegment(1, 0, pcm.Length));
        var followUp = new WakeupFollowUp(
            Id: 1,
            WakeupGeneration: 1,
            AdmissionEpoch: 0,
            Keyword: "小木小木",
            Duration: TimeSpan.FromMilliseconds(400),
            UserId: null,
            StreamEpoch: 1,
            WakeEndSample: StereoMs(400),
            DeadlineSample: StereoMs(1100),
            SeamlessAuthEndSample: StereoMs(900),
            ReplayStartSample: StereoMs(460));
        var speechSeg = new AudioSegment(1, StereoMs(460), StereoMs(540));

        long recovered = WakeupOnsetRecovery.RecoverStartSample(track, in followUp, in speechSeg, sr, ch);

        Assert.Equal(StereoMs(370), recovered);
    }

    [Fact]
    public async Task OneShotWakeup_ShortPauseWithinFollowUpWindow_ReplaysCommandWithoutPreempting()
    {
        // Arrange: 200ms natural pause after wakeEnd + 120ms guard (within 700ms follow-up window).
        var duplex = new FakeAudioDuplexService();
        var vad = new EnergyThresholdVadService();
        var wakeup = new FakeWakeupService { Keyword = "小木小木", StartTimeMs = 0, DurationMs = 400 };
        var asr = new FakeAsrService { ResultText = "帮我设个闹钟" };
        var conversation = new RecordingConversationSession(["好的。"]);
        using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
            .UseAudio(duplex)
            .UseVad(vad)
            .UseAsr(asr)
            .UseConversation(conversation)
            .UseTts(new FakeTtsService())
            .AddWakeup(wakeup)
            .Build();

        var spokeTexts = new ConcurrentQueue<string>();
        var firstSpoke = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
        var replied = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var returnedIdle = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        assistant.UserSpoke += (_, e) =>
        {
            spokeTexts.Enqueue(e.Text);
            firstSpoke.TrySetResult(e.Text);
        };
        assistant.ResponsePlayed += (_, _) => replied.TrySetResult();
        assistant.StateChanged += (_, e) =>
        {
            if (replied.Task.IsCompleted && e.To == AssistantState.Idle)
                returnedIdle.TrySetResult();
        };

        await assistant.StartAsync();

        // Act: wake word (400ms) + 250ms silence, then 70ms silence + 400ms command (0.6f) + trailing silence.
        wakeup.EmitOnNextFeed = true;
        _ = duplex.EmitProcessedCapture(ConcatRuns((0.1f, Ms(400)), (0f, Ms(250))));
        _ = duplex.EmitProcessedCapture(ConcatRuns((0f, Ms(70)), (0.6f, Ms(400))));
        _ = duplex.EmitProcessedCapture(new float[Ms(700)]);

        string userText = await firstSpoke.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await replied.Task.WaitAsync(TimeSpan.FromSeconds(5));
        if (assistant.State != AssistantState.Idle)
            await returnedIdle.Task.WaitAsync(TimeSpan.FromSeconds(5));
        _ = duplex.EmitProcessedCapture(new float[Ms(400)]);
        await assistant.StopAsync();

        // Assert
        Assert.Equal("帮我设个闹钟", userText);
        Assert.Single(spokeTexts);
        Assert.Equal(1, asr.StartCount);
        Assert.All(asr.FedChunks, static chunk => Assert.All(chunk, static s => Assert.True(s is 0.6f or 0f, $"Unexpected wake sample {s}")));
    }

    [Theory]
    [InlineData("")]
    [InlineData("嗯")]
    [InlineData("木")]
    [InlineData("小木")]
    public async Task OneShotWakeup_StretchedTailReturnsEmptyOrWakeFragment_NormalizesToStandardWakeword(string rawAsrText)
    {
        // Arrange: Stretched tail exceeds 200ms gate and opens ASR, which returns empty/filler/wake-tail fragment.
        var duplex = new FakeAudioDuplexService();
        var vad = new EnergyThresholdVadService();
        var wakeup = new FakeWakeupService { Keyword = "小木小木", StartTimeMs = 0, DurationMs = 400 };
        var asr = new FakeAsrService { ResultText = rawAsrText };
        var conversation = new RecordingConversationSession(["在呢。"]);
        using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
            .UseAudio(duplex)
            .UseVad(vad)
            .UseAsr(asr)
            .UseConversation(conversation)
            .UseTts(new FakeTtsService())
            .AddWakeup(wakeup)
            .Build();

        var spoke = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
        var replied = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        assistant.UserSpoke += (_, e) => spoke.TrySetResult(e.Text);
        assistant.ResponsePlayed += (_, _) => replied.TrySetResult();

        await assistant.StartAsync();

        // Act: 400ms wake + guard + 260ms stretched tail (passes 200ms gate) + silence to end utterance.
        wakeup.EmitOnNextFeed = true;
        _ = duplex.EmitProcessedCapture(ConcatRuns((0.1f, Ms(400)), (0.2f, Ms(WakeupSessionGate.DefaultPostWakeTailGuardMs)), (0.08f, Ms(260))));
        _ = duplex.EmitProcessedCapture(new float[Ms(700)]);

        string userText = await spoke.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await replied.Task.WaitAsync(TimeSpan.FromSeconds(5));

        // Assert: Safety net normalizes ASR fragment back to canonical wake word.
        Assert.Equal("小木小木", userText);
        Assert.Equal(1, asr.StartCount);
        ConversationRequest request = Assert.Single(conversation.Requests);
        Assert.Equal("小木小木", request.Text);
        Assert.Equal(ConversationTurnTriggerKind.Wakeup, request.Metadata?.TriggerKind);
        await assistant.StopAsync();
    }

    [Fact]
    public async Task InSessionWakeup_InterruptingSpeakingWithPureWakeup_StopsPlaybackAndNormalizesToKeyword()
    {
        // Arrange: Turn 1 is actively Speaking (held open by a controllable conversation stream);
        // in-session pure wakeup interrupts Speaking and normalizes directly to "小木小木" with no second ASR call.
        var duplex = new FakeAudioDuplexService();
        var vad = new EnergyThresholdVadService();
        var wakeup = new FakeWakeupService { Keyword = "小木小木", StartTimeMs = 0, DurationMs = 400 };
        var asr = new FakeAsrService { ResultText = "讲个长故事" };
        var speakingEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var turn1Cancelled = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var conversation = new BlockingFirstTurnConversationSession(turn1Cancelled);
        using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
            .UseAudio(duplex)
            .UseVad(vad)
            .UseAsr(asr)
            .UseConversation(conversation)
            .UseTts(new FakeTtsService())
            .AddWakeup(wakeup)
            .Build();

        var secondSpoke = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
        int spokeCount = 0;
        assistant.StateChanged += (_, e) =>
        {
            if (e.To == AssistantState.Speaking)
                speakingEntered.TrySetResult();
        };
        assistant.UserSpoke += (_, e) =>
        {
            if (Interlocked.Increment(ref spokeCount) == 2)
                secondSpoke.TrySetResult(e.Text);
        };

        await assistant.StartAsync();

        // Turn 1: initial one-shot enters Speaking and stays blocked mid-response.
        wakeup.EmitOnNextFeed = true;
        _ = duplex.EmitProcessedCapture(ConcatRuns((0.1f, Ms(400)), (0.2f, Ms(WakeupSessionGate.DefaultPostWakeTailGuardMs)), (0.5f, Ms(300))));
        _ = duplex.EmitProcessedCapture(new float[Ms(700)]);
        await speakingEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));

        // Turn 2: in-session pure wakeup interrupts Speaking (KWS saw 700ms silence since Turn 1 wake).
        wakeup.StartTimeMs = 700;
        wakeup.EmitOnNextFeed = true;
        _ = duplex.EmitProcessedCapture(ConcatRuns((0.15f, Ms(400)), (0f, Ms(250))));
        await turn1Cancelled.Task.WaitAsync(TimeSpan.FromSeconds(5));
        _ = duplex.EmitProcessedCapture(new float[Ms(550)]);

        string secondText = await secondSpoke.Task.WaitAsync(TimeSpan.FromSeconds(5));

        // Assert
        Assert.Equal("小木小木", secondText);
        Assert.Equal(1, asr.StartCount);
        await assistant.StopAsync();
    }

    [Fact]
    public async Task PureWakeup_DiscontinuityDuringFollowUpWindow_CancelsStaleWakeupTurn()
    {
        // Arrange
        var duplex = new FakeAudioDuplexService();
        var vad = new EnergyThresholdVadService();
        var wakeup = new FakeWakeupService { Keyword = "小木小木", StartTimeMs = 0, DurationMs = 400 };
        var asr = new FakeAsrService();
        var conversation = new RecordingConversationSession(["在呢。"]);
        using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
            .UseAudio(duplex)
            .UseVad(vad)
            .UseAsr(asr)
            .UseConversation(conversation)
            .UseTts(new FakeTtsService())
            .AddWakeup(wakeup)
            .Build();

        int spokeCount = 0;
        assistant.UserSpoke += (_, _) => Interlocked.Increment(ref spokeCount);

        await assistant.StartAsync();

        // Act: Wakeup triggers, then capture discontinuity occurs before follow-up window expires.
        wakeup.EmitOnNextFeed = true;
        _ = duplex.EmitProcessedCapture(ConcatRuns((0.15f, Ms(400)), (0f, Ms(200))));
        _ = duplex.EmitProcessedCapture(new float[Ms(100)], hasDiscontinuity: true);
        _ = duplex.EmitProcessedCapture(new float[Ms(800)]);
        await assistant.StopAsync();

        // Assert
        Assert.Equal(0, Volatile.Read(ref spokeCount));
        Assert.Empty(conversation.Requests);
    }

    [Fact]
    public async Task MultiUserWakeup_CrossUserTakeoverAfterSeamlessWindow_DoesNotInheritOriginalWakeword()
    {
        // Regression for P1-2: Alice wakes up, pauses past SeamlessAuthWindow (500ms) while still inside FollowUpWindow (700ms);
        // Bob takes over via SingleTalk and ASR returns "嗯" -> must NOT normalize Bob's utterance to Alice's wake word.
        string registryDir = Path.Combine(AppContext.BaseDirectory, "tmp-tests", $"vbx-wakeup-crossuser-{Guid.NewGuid():N}");
        Directory.CreateDirectory(registryDir);
        try
        {
            float[] aliceEmb = [1f, 0f, 0f, 0f];
            float[] bobEmb = [0f, 1f, 0f, 0f];
            using var speaker = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
            var duplex = new FakeAudioDuplexService();
            var vad = new EnergyThresholdVadService();
            var wakeup = new FakeWakeupService { Keyword = "小木小木", StartTimeMs = 0, DurationMs = 400 };
            var asr = new FakeAsrService { ResultText = "嗯" };
            var sessions = new ConcurrentDictionary<string, RecordingConversationSession>(StringComparer.Ordinal);
            var factory = new FakeConversationSessionFactory(user =>
            {
                var s = new RecordingConversationSession(["好的。"]);
                sessions[user.UserId] = s;
                return s;
            });

            await SeedMultiUserRegistryAsync(
                registryDir,
                speaker,
                duplex,
                [
                    (new AssistantUserProfile("alice", "Alice"), aliceEmb),
                    (new AssistantUserProfile("bob", "Bob"), bobEmb),
                ]);

            using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
                .UseAudio(duplex)
                .UseVad(vad)
                .UseAsr(asr)
                .UseConversation(factory)
                .UseTts(new FakeTtsService())
                .AddWakeup(wakeup)
                .AddSpeakerVerification(speaker, s =>
                {
                    s.RegistryDirectory = registryDir;
                    s.Thresholds = new(1.60f);
                    s.MinSpeechDuration = TimeSpan.FromMilliseconds(400);
                })
                .UseOptions(o =>
                {
                    o.Wakeup.EnableContinuousConversation = true;
                    o.Users.AllowContinuousConversationSwitch = true;
                })
                .Build();

            var aliceWakeup = new TaskCompletionSource<AssistantWakeupDetectedEventArgs>(TaskCreationOptions.RunContinuationsAsynchronously);
            var bobSpoke = new TaskCompletionSource<UserSpokeEventArgs>(TaskCreationOptions.RunContinuationsAsynchronously);
            var bobReplied = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            assistant.WakeupDetected += (_, e) => aliceWakeup.TrySetResult(e);
            assistant.UserSpoke += (_, e) => bobSpoke.TrySetResult(e);
            assistant.ResponsePlayed += (_, _) => bobReplied.TrySetResult();

            await assistant.StartAsync();

            // 1. Alice wakes up (400ms wake speech + 300ms post-trigger silence = 700ms -> WakeEnd = 400ms, captureEnd = 700ms).
            speaker.SetCaptureEmbedding(aliceEmb);
            wakeup.EmitOnNextFeed = true;
            _ = duplex.EmitIdentityAndProcessed(ConcatRuns((0.15f, Ms(400)), (0f, Ms(300))));
            for (int i = 0; i < 4 && !aliceWakeup.Task.IsCompleted; i++)
            {
                _ = duplex.EmitIdentityAndProcessed(new float[Ms(50)]);
                await Task.WhenAny(aliceWakeup.Task, Task.Delay(30));
            }
            AssistantWakeupDetectedEventArgs wakeEvent = await aliceWakeup.Task.WaitAsync(TimeSpan.FromSeconds(5));
            Assert.Equal("alice", wakeEvent.User.UserId);

            // 2. Advance past 500ms seamless auth window (still inside 700ms follow-up window), then Bob speaks 500ms for SingleTalk.
            speaker.SetCaptureEmbedding(bobEmb);
            _ = duplex.EmitIdentityAndProcessed(new float[Ms(220)]);
            _ = duplex.EmitIdentityAndProcessed(ConcatRuns((0.25f, Ms(500))));
            _ = duplex.EmitIdentityAndProcessed(new float[Ms(700)]);

            UserSpokeEventArgs spoke = await bobSpoke.Task.WaitAsync(TimeSpan.FromSeconds(5));
            await bobReplied.Task.WaitAsync(TimeSpan.FromSeconds(5));

            // Assert: Bob keeps raw "嗯" with TriggerKind.Normal (never rewritten to Alice's "小木小木").
            Assert.Equal("bob", spoke.User.UserId);
            Assert.Equal("嗯", spoke.Text);
            Assert.True(sessions.TryGetValue("bob", out RecordingConversationSession? bobSession));
            ConversationRequest bobRequest = Assert.Single(bobSession!.Requests);
            Assert.Equal("嗯", bobRequest.Text);
            Assert.Equal(ConversationTurnTriggerKind.Normal, bobRequest.Metadata?.TriggerKind);
            Assert.False(sessions.ContainsKey("alice"));
            await assistant.StopAsync();
        }
        finally
        {
            if (Directory.Exists(registryDir))
                Directory.Delete(registryDir, recursive: true);
        }
    }

    private static int Ms(int milliseconds) => SampleRate * milliseconds / 1000;

    private static WakeupFollowUp MakeFollowUp(int wakeEndMs, int durationMs, int replayStartMs)
        => new(
            Id: 1,
            WakeupGeneration: 1,
            AdmissionEpoch: 0,
            Keyword: "小木小木",
            Duration: TimeSpan.FromMilliseconds(durationMs),
            UserId: null,
            StreamEpoch: 1,
            WakeEndSample: Ms(wakeEndMs),
            DeadlineSample: Ms(wakeEndMs + 700),
            SeamlessAuthEndSample: Ms(wakeEndMs + 500),
            ReplayStartSample: Ms(replayStartMs));

    private static ProcessedCaptureFrame MakeFrame(long startSample, float[] samples)
    {
        var range = new CaptureRange(1, startSample + 1, startSample + 1, startSample, startSample + samples.Length, startSample + 1);
        return new ProcessedCaptureFrame(range, SampleRate, 1, samples, DelaySamples: 0, HasDiscontinuity: false);
    }

    private static float[] ConcatRuns(params (float Value, int Count)[] segments)
    {
        int total = 0;
        for (int i = 0; i < segments.Length; i++)
            total += segments[i].Count;

        var result = new float[total];
        int offset = 0;
        for (int i = 0; i < segments.Length; i++)
        {
            result.AsSpan(offset, segments[i].Count).Fill(segments[i].Value);
            offset += segments[i].Count;
        }
        return result;
    }

    private static async Task SeedMultiUserRegistryAsync(
        string registryDir,
        ISpeakerService speaker,
        IAudioDuplexService duplex,
        IReadOnlyList<(AssistantUserProfile Profile, float[] Embedding)> users)
    {
        SpeakerCaptureDescriptor descriptor = SpeakerCaptureDescriptor.FromDuplexService(duplex, acousticDiagnostics: null);
        foreach ((AssistantUserProfile user, float[] embedding) in users)
        {
            float[] p1 = FakeSpeakerService.Normalize([embedding[0] + 0.04f, embedding[1] + 0.02f, embedding[2], embedding[3]]);
            float[] p2 = FakeSpeakerService.Normalize([embedding[0] + 0.04f, embedding[1] - 0.02f, embedding[2], embedding[3]]);
            var bank = new SpeakerPrototypeBank(embedding, [new SpeakerPrototype("p1", p1, 0.98f), new SpeakerPrototype("p2", p2, 0.98f)]);
            var banks = new Dictionary<SpeakerPurposeBank, SpeakerPrototypeBank>
            {
                [SpeakerPurposeBank.CleanNearEnd] = bank,
                [SpeakerPurposeBank.DoubleTalkNearEnd] = bank,
                [SpeakerPurposeBank.WakeupPhrase] = bank,
            };
            var variant = new SpeakerProfileVariant(
                $"v-{user.UserId}",
                descriptor.FrontendFingerprint,
                descriptor.TapId,
                DateTimeOffset.UtcNow,
                banks,
                SpeakerProfileQuality.Empty,
                ConditioningEmbedding: embedding);
            var profile = new SpeakerProfile(
                user.UserId,
                DateTimeOffset.UtcNow,
                SpeakerProfileStore.DescribeProvider(speaker),
                [variant]);
            await SpeakerRegistryStore.UpsertUserAsync(registryDir, speaker, user, profile);
        }
    }

    private sealed class SampleCountingWakeupService(int sampleRate) : IWakeupService
    {
        private long _fedSamples;
        private bool _armed;
        private string _keyword = string.Empty;
        private long _startOffsetMs;
        private long _durationMs;

        public bool IsListening { get; private set; }
        public int StartCount { get; private set; }
        public event EventHandler<WakeupEventArgs>? WakeupDetected;

        public void ArmOnNextFeed(string keyword, long startOffsetMs, long durationMs)
        {
            _armed = true;
            _keyword = keyword;
            _startOffsetMs = startOffsetMs;
            _durationMs = durationMs;
        }

        public void Start()
        {
            IsListening = true;
            _fedSamples = 0;
            StartCount++;
        }

        public void Stop() => IsListening = false;

        public void FeedAudio(ReadOnlySpan<float> audioData)
        {
            if (!IsListening)
                return;

            _fedSamples += audioData.Length;
            if (_armed)
            {
                _armed = false;
                long fedMs = _fedSamples * 1000L / sampleRate;
                long startMs = Math.Min(_startOffsetMs, Math.Max(0, fedMs - _durationMs));
                WakeupDetected?.Invoke(this, new WakeupEventArgs(_keyword, 95, 50, _durationMs, startMs));
            }
        }

        public void Dispose() { }
    }

    private sealed class RecordingConversationSession(IReadOnlyList<string> replyChunks) : IConversationSession
    {
        public string ConversationId { get; } = "recording-conv";
        public ConcurrentQueue<ConversationRequest> Requests { get; } = new();

        public async IAsyncEnumerable<ConversationEvent> StreamAsync(
            ConversationRequest request,
            [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            Requests.Enqueue(request);
            foreach (string chunk in replyChunks)
            {
                cancellationToken.ThrowIfCancellationRequested();
                await Task.Yield();
                yield return new ConversationTextDelta(chunk);
            }

            yield return new ConversationCompleted(string.Concat(replyChunks));
        }

        public ValueTask DisposeAsync() => ValueTask.CompletedTask;
    }

    private sealed class BlockingFirstTurnConversationSession(TaskCompletionSource firstTurnCancelled) : IConversationSession
    {
        private int _turnCount;

        public string ConversationId { get; } = "blocking-conv";

        public async IAsyncEnumerable<ConversationEvent> StreamAsync(
            ConversationRequest request,
            [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            int turn = Interlocked.Increment(ref _turnCount);
            if (turn == 1)
            {
                yield return new ConversationTextDelta("从前有座山，山里有座庙，");
                try
                {
                    await Task.Delay(Timeout.InfiniteTimeSpan, cancellationToken);
                }
                catch (OperationCanceledException)
                {
                    firstTurnCancelled.TrySetResult();
                    throw;
                }
            }

            yield return new ConversationTextDelta("我在。");
            yield return new ConversationCompleted("我在。");
        }

        public ValueTask DisposeAsync() => ValueTask.CompletedTask;
    }

    /// <summary>
    /// Deterministic energy-based VAD that processes audio in 20ms sub-frames (320 samples),
    /// triggers SpeechStarted on active energy (>= 0.02), and triggers SpeechEnded after 500ms trailing silence.
    /// </summary>
    private sealed class EnergyThresholdVadService : IVoiceActivityDetectionService
    {
        private const int FrameSamples = 320; // 20ms @ 16kHz
        private const int SilenceFramesToEnd = 25; // 500ms
        private readonly object _lock = new();
        private bool _inSpeech;
        private long _streamEpoch;
        private long _speechStart;
        private int _silenceFrames;

        public event EventHandler<VadSpeechEventArgs>? SpeechStarted;
        public event EventHandler<VadSpeechEventArgs>? Speaking;
        public event EventHandler<VadSpeechEventArgs>? SpeechEnded;
        public event EventHandler<VadProbabilityEventArgs>? ProbabilityUpdated { add { } remove { } }

        public void FeedAudio(ReadOnlySpan<float> samples, in AudioSegment segment)
        {
            if (samples.IsEmpty || !segment.IsNonEmpty)
                return;

            int offset = 0;
            while (offset < samples.Length)
            {
                int len = Math.Min(FrameSamples, samples.Length - offset);
                ReadOnlySpan<float> frame = samples.Slice(offset, len);
                var chunk = new AudioSegment(segment.StreamEpoch, segment.StartSample + offset, segment.StartSample + offset + len);
                offset += len;

                bool hasSpeech = ComputeMaxAbs(frame) >= 0.02f;
                bool emitStart = false;
                bool emitSpeaking = false;
                bool emitEnd = false;
                AudioSegment full = default;
                TimeSpan duration = TimeSpan.Zero;

                lock (_lock)
                {
                    if (!_inSpeech)
                    {
                        if (hasSpeech)
                        {
                            _inSpeech = true;
                            _streamEpoch = chunk.StreamEpoch;
                            _speechStart = chunk.StartSample;
                            _silenceFrames = 0;
                            full = new AudioSegment(_streamEpoch, _speechStart, chunk.EndSampleExclusive);
                            duration = TimeSpan.FromSeconds(full.Length / (double)SampleRate);
                            emitStart = true;
                            emitSpeaking = true;
                        }
                    }
                    else
                    {
                        full = new AudioSegment(_streamEpoch, _speechStart, chunk.EndSampleExclusive);
                        duration = TimeSpan.FromSeconds(full.Length / (double)SampleRate);
                        emitSpeaking = true;
                        if (hasSpeech)
                        {
                            _silenceFrames = 0;
                        }
                        else if (++_silenceFrames >= SilenceFramesToEnd)
                        {
                            _inSpeech = false;
                            _silenceFrames = 0;
                            emitEnd = true;
                        }
                    }
                }

                if (emitStart)
                    SpeechStarted?.Invoke(this, new VadSpeechEventArgs(VadSpeechEventKind.SpeechStarted, full, chunk, duration));
                if (emitSpeaking)
                    Speaking?.Invoke(this, new VadSpeechEventArgs(VadSpeechEventKind.Speaking, full, chunk, duration));
                if (emitEnd)
                    SpeechEnded?.Invoke(this, new VadSpeechEventArgs(VadSpeechEventKind.SpeechEnded, full, AudioSegment.Empty, duration));
            }
        }

        public void Reset()
        {
            lock (_lock)
            {
                _inSpeech = false;
                _streamEpoch = 0;
                _speechStart = 0;
                _silenceFrames = 0;
            }
        }

        public void Dispose() { }

        private static float ComputeMaxAbs(ReadOnlySpan<float> samples)
        {
            float max = 0f;
            for (int i = 0; i < samples.Length; i++)
                max = Math.Max(max, MathF.Abs(samples[i]));
            return max;
        }
    }
}
