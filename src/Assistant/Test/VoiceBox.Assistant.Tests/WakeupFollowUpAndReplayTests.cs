using System.Collections.Concurrent;
using System.Runtime.CompilerServices;
using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Capabilities.Speaker.Models;
using VoiceBox.Assistant.Capabilities.Speaker.Profiles;
using VoiceBox.Assistant.Capabilities.Wakeup.Controllers;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.CoreDomain.Context;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Assistant.CoreDomain.State;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Assistant.Runtime.AudioPipeline;
using VoiceBox.Assistant.Runtime.Context;
using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.AudioService;
using VoiceBox.Core.Services.SpeakerService;
using VoiceBox.Core.Services.VadService;
using VoiceBox.Core.Services.VadService.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class WakeupFollowUpAndReplayTests
{
    private const int SampleRate = 16000;

    [Theory]
    [InlineData(500, true, true)]
    [InlineData(501, true, false)]
    [InlineData(700, true, false)]
    [InlineData(701, false, false)]
    public void VadIngressBridge_FollowUpWindow_UsesEndSampleExclusiveEvenWhenStartPulledBackByPreSpeechPadding(
        int detectionAfterWakeEndMs,
        bool expectedHasFollowUp,
        bool expectedSeamlessAuth)
    {
        using var control = new ControlChannel();
        var stateStore = new StateStore();
        Assert.True(stateStore.TryAdvancePhase(LifecyclePhase.Starting, out _, out _));
        Assert.True(stateStore.TryAdvancePhase(LifecyclePhase.Running, out _, out AssistantSnapshot running));
        TurnState continuous = TurnState.Initial with { WakeMode = AssistantWakeMode.ContinuousConversation };
        Assert.True(stateStore.TryCommitTurnState(running.TurnVersion, continuous, out _, out _));
        using var stopSignal = new AssistantStopSignal();
        var runtime = TestContextFactory.CreateRuntimeContext(state: stateStore, control: control, stopSignal: stopSignal);
        var speakerGate = new VadSpeakerGate(runtime, session: null, singleTalkEffective: false, NullLogger.Instance);
        var ingress = new VadIngressBridge(control, stateStore, nearEnd: null, speakerGate);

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

        ingress.OnSpeechStarted(this, new VadSpeechEventArgs(VadSpeechEventKind.SpeechStarted, seg, seg, TimeSpan.FromMilliseconds(300)));

        Assert.True(control.TryReadCriticalForTest(out ControlMessage msg));
        Assert.Equal(ControlMessageKind.SpeechStarted, msg.Kind);
        Assert.Equal(expectedHasFollowUp, msg.Payload is WakeupFollowUp);
        Assert.Equal(expectedSeamlessAuth, msg.Flag2);
        Assert.Equal(expectedHasFollowUp, ingress.IsInSpeechAtOrBefore(followUp.DeadlineSample));
    }

    [Fact]
    public void VadIngressBridge_DiscardedBriefBreathInFollowUpWindow_PreservesFollowUpForNextSpeech()
    {
        using var control = new ControlChannel();
        var stateStore = new StateStore();
        Assert.True(stateStore.TryAdvancePhase(LifecyclePhase.Starting, out _, out _));
        Assert.True(stateStore.TryAdvancePhase(LifecyclePhase.Running, out _, out AssistantSnapshot running));
        TurnState continuous = TurnState.Initial with { WakeMode = AssistantWakeMode.ContinuousConversation };
        Assert.True(stateStore.TryCommitTurnState(running.TurnVersion, continuous, out _, out _));
        using var stopSignal = new AssistantStopSignal();
        var runtime = TestContextFactory.CreateRuntimeContext(state: stateStore, control: control, stopSignal: stopSignal);
        var speakerGate = new VadSpeakerGate(runtime, session: null, singleTalkEffective: false, NullLogger.Instance);
        var ingress = new VadIngressBridge(control, stateStore, nearEnd: null, speakerGate);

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

        var breath = new AudioSegment(1, wakeEnd + Ms(120), wakeEnd + Ms(180));
        ingress.OnSpeechStarted(this, new VadSpeechEventArgs(VadSpeechEventKind.SpeechStarted, breath, breath, TimeSpan.FromMilliseconds(60)));
        ingress.OnSpeechEnded(this, new VadSpeechEventArgs(VadSpeechEventKind.SpeechEnded, breath, AudioSegment.Empty, TimeSpan.FromMilliseconds(60)));

        var command = new AudioSegment(1, wakeEnd + Ms(240), wakeEnd + Ms(320));
        ingress.OnSpeechStarted(this, new VadSpeechEventArgs(VadSpeechEventKind.SpeechStarted, command, command, TimeSpan.FromMilliseconds(80)));

        Assert.True(control.TryReadCriticalForTest(out ControlMessage breathStart));
        Assert.True(control.TryReadCriticalForTest(out ControlMessage breathEnd));
        Assert.True(control.TryReadCriticalForTest(out ControlMessage commandStart));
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

        wakeup.EmitOnNextFeed = true;
        _ = duplex.EmitProcessedCapture(ConcatRuns((0.15f, Ms(400)), (0f, Ms(250))));
        _ = duplex.EmitProcessedCapture(new float[Ms(550)]);

        ResponsePlayedEventArgs reply = await replied.Task.WaitAsync(TimeSpan.FromSeconds(5));
        if (assistant.State != AssistantState.Idle)
            await returnedIdle.Task.WaitAsync(TimeSpan.FromSeconds(5));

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

        // 1. Initial wakeup + silence gap + 100ms speech (< 200ms ListeningMinDuration) leaves VAD mid-speech (_inSpeech == true) without starting ASR.
        wakeup.EmitOnNextFeed = true;
        _ = duplex.EmitProcessedCapture(ConcatRuns((0.15f, Ms(400)), (0f, Ms(120)), (0.15f, Ms(100))));

        wakeup.StartTimeMs = 0;
        wakeup.EmitOnNextFeed = true;
        _ = duplex.EmitProcessedCapture(ConcatRuns((0.15f, Ms(400)), (0f, Ms(250))));
        _ = duplex.EmitProcessedCapture(new float[Ms(550)]);

        string userText = await spoke.Task.WaitAsync(TimeSpan.FromSeconds(5));

        Assert.Equal("小木小木", userText);
        Assert.Equal(0, asr.StartCount);
        await assistant.StopAsync();
    }

    [Fact]
    public async Task PureWakeup_ShortIdleTimeoutShorterThanFollowUpWindow_DoesNotDropWakeupTurn()
    {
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

        wakeup.EmitOnNextFeed = true;
        _ = duplex.EmitProcessedCapture(ConcatRuns((0.15f, Ms(400)), (0f, Ms(250))));
        _ = duplex.EmitProcessedCapture(new float[Ms(550)]);

        string userText = await spoke.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await returnedToWakeWord.Task.WaitAsync(TimeSpan.FromSeconds(5));

        Assert.Equal("小木小木", userText);
        Assert.Equal(0, asr.StartCount);
        Assert.Equal(AssistantWakeMode.WaitingForWakeWord, assistant.WakeMode);
        await assistant.StopAsync();
    }

    [Fact]
    public async Task PureWakeup_BriefDiscardedTailDuringFollowUp_StillNormalizesToKeyword()
    {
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

        wakeup.EmitOnNextFeed = true;
        _ = duplex.EmitProcessedCapture(ConcatRuns((0.15f, Ms(400)), (0.08f, Ms(WakeupSessionGate.DefaultPostWakeTailGuardMs)), (0.022f, Ms(100))));
        _ = duplex.EmitProcessedCapture(new float[Ms(750)]);

        string userText = await spoke.Task.WaitAsync(TimeSpan.FromSeconds(5));

        Assert.Equal("小木小木", userText);
        Assert.Equal(0, asr.StartCount);
        await assistant.StopAsync();
    }

    [Fact]
    public async Task OneShotWakeup_ZeroPauseCommand_ReplaysOnlyPostWakeAudioAndSkipsPureWakeupFallback()
    {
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

        wakeup.EmitOnNextFeed = true;
        _ = duplex.EmitProcessedCapture(ConcatRuns((0.1f, Ms(400)), (0.05f, Ms(40)), (0.002f, Ms(20)), (0.5f, Ms(250))));
        _ = duplex.EmitProcessedCapture(ConcatRuns((0.5f, Ms(300))));
        _ = duplex.EmitProcessedCapture(new float[Ms(700)]);

        string userText = await firstSpoke.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await replied.Task.WaitAsync(TimeSpan.FromSeconds(5));
        if (assistant.State != AssistantState.Idle)
            await returnedIdle.Task.WaitAsync(TimeSpan.FromSeconds(5));

        _ = duplex.EmitProcessedCapture(new float[Ms(500)]);
        await assistant.StopAsync();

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
        assistant.ResponsePlayed += (_, _) => replied.TrySetResult();

        await assistant.StartAsync();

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
    public async Task OneShotWakeup_ShortPauseWithinFollowUpWindow_ReplaysCommandWithoutPreempting()
    {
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

        wakeup.EmitOnNextFeed = true;
        _ = duplex.EmitProcessedCapture(ConcatRuns((0.1f, Ms(400)), (0.2f, Ms(WakeupSessionGate.DefaultPostWakeTailGuardMs)), (0.08f, Ms(260))));
        _ = duplex.EmitProcessedCapture(new float[Ms(700)]);

        string userText = await spoke.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await replied.Task.WaitAsync(TimeSpan.FromSeconds(5));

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
        var duplex = new FakeAudioDuplexService();
        var vad = new EnergyThresholdVadService();
        var wakeup = new FakeWakeupService { Keyword = "小木小木", StartTimeMs = 0, DurationMs = 400 };
        var asr = new FakeAsrService { ResultText = "讲个长故事" };
        var speakingEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var turn1BlockedInStream = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var turn1Cancelled = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var conversation = new BlockingFirstTurnConversationSession(turn1BlockedInStream, turn1Cancelled);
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

        wakeup.EmitOnNextFeed = true;
        _ = duplex.EmitProcessedCapture(ConcatRuns((0.1f, Ms(400)), (0.2f, Ms(WakeupSessionGate.DefaultPostWakeTailGuardMs)), (0.5f, Ms(300))));
        _ = duplex.EmitProcessedCapture(new float[Ms(700)]);
        await speakingEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await turn1BlockedInStream.Task.WaitAsync(TimeSpan.FromSeconds(5));

        wakeup.StartTimeMs = 700;
        wakeup.EmitOnNextFeed = true;
        _ = duplex.EmitProcessedCapture(ConcatRuns((0.15f, Ms(400)), (0f, Ms(250))));
        await turn1Cancelled.Task.WaitAsync(TimeSpan.FromSeconds(5));
        _ = duplex.EmitProcessedCapture(new float[Ms(550)]);

        string secondText = await secondSpoke.Task.WaitAsync(TimeSpan.FromSeconds(5));

        Assert.Equal("小木小木", secondText);
        Assert.Equal(1, asr.StartCount);
        await assistant.StopAsync();
    }

    [Fact]
    public async Task PureWakeup_DiscontinuityDuringFollowUpWindow_CancelsStaleWakeupTurn()
    {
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

        wakeup.EmitOnNextFeed = true;
        _ = duplex.EmitProcessedCapture(ConcatRuns((0.15f, Ms(400)), (0f, Ms(200))));
        _ = duplex.EmitProcessedCapture(new float[Ms(100)], hasDiscontinuity: true);
        _ = duplex.EmitProcessedCapture(new float[Ms(800)]);
        await assistant.StopAsync();

        Assert.Equal(0, Volatile.Read(ref spokeCount));
        Assert.Empty(conversation.Requests);
    }

    [Fact]
    public async Task MultiUserWakeup_CrossUserTakeoverAfterSeamlessWindow_DoesNotInheritOriginalWakeword()
    {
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

            await Wave0TestHelpers.SeedUsersAsync(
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

            speaker.SetCaptureEmbedding(bobEmb);
            _ = duplex.EmitIdentityAndProcessed(new float[Ms(220)]);
            _ = duplex.EmitIdentityAndProcessed(ConcatRuns((0.25f, Ms(500))));
            _ = duplex.EmitIdentityAndProcessed(new float[Ms(700)]);

            UserSpokeEventArgs spoke = await bobSpoke.Task.WaitAsync(TimeSpan.FromSeconds(5));
            await bobReplied.Task.WaitAsync(TimeSpan.FromSeconds(5));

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

    private sealed class BlockingFirstTurnConversationSession(
        TaskCompletionSource firstTurnBlockedInStream,
        TaskCompletionSource firstTurnCancelled) : IConversationSession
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
                firstTurnBlockedInStream.TrySetResult();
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

    private sealed class EnergyThresholdVadService : IVoiceActivityDetectionService
    {
        private const int FrameSamples = 320;
        private const int SilenceFramesToEnd = 25;
        private readonly Lock _lock = new();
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
