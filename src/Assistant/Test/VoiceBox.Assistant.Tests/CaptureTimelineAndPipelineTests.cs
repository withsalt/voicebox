using System.Collections.Concurrent;
using System.Diagnostics;
using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Capabilities.AudioFrontend.Adapters;
using VoiceBox.Assistant.Capabilities.Wakeup.Controllers;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.CoreDomain.Context;
using VoiceBox.Assistant.CoreDomain.State;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Assistant.Runtime.AudioPipeline;
using VoiceBox.Assistant.Runtime.Context;
using VoiceBox.Assistant.Runtime.Diagnostics;
using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.AsrService;
using VoiceBox.Core.Services.AsrService.Models;
using VoiceBox.Core.Services.AudioService;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.VadService;
using VoiceBox.Core.Services.VadService.Models;
using Xunit;
using Xunit.Abstractions;

namespace VoiceBox.Assistant.Tests;

public sealed class CaptureTimelineAndPipelineTests(ITestOutputHelper output)
{
    [Fact]
    public void IdentityCaptureFrameFactory_ComputeRms_MatchesScalarForFiniteAndNonFiniteInputs()
    {
        IdentityCaptureDescriptor descriptor = IdentityCaptureDescriptor.Create(16000, 1, SampleFormat.Float32, true, true, "test");
        var factory = new IdentityCaptureFrameFactory(descriptor);
        var rng = new Random(123);

        int[] lengths = [0, 1, 3, 7, 8, 15, 16, 17, 255, 256, 257, 1024];
        foreach (int len in lengths)
        {
            var render = new float[len];
            for (int i = 0; i < len; i++)
                render[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

            float expected = ReferenceRms(render);
            DuplexAudioFrame frame = BuildDuplexFrame(render);
            Assert.True(factory.TryCreate(in frame, out IdentityCaptureFrame identity));
            Assert.Equal(expected, identity.RenderRms, tolerance: 1e-6f);
        }

        float[][] edgeCases =
        [
            [0.5f, float.NaN, -0.5f, 0.25f, 0.1f, -0.1f, 0.2f, 0.3f, 0.4f],
            [0.5f, float.PositiveInfinity, -0.5f, 0.25f, 0.1f, -0.1f, 0.2f, 0.3f, 0.4f],
            [0.5f, float.NegativeInfinity, -0.5f, 0.25f, 0.1f, -0.1f, 0.2f, 0.3f, 0.4f],
            [float.NaN, float.PositiveInfinity, float.NegativeInfinity],
        ];
        foreach (float[] edge in edgeCases)
        {
            DuplexAudioFrame frame = BuildDuplexFrame(edge);
            Assert.True(factory.TryCreate(in frame, out IdentityCaptureFrame identity));
            Assert.Equal(ReferenceRms(edge), identity.RenderRms, tolerance: 1e-6f);
        }

        var benchRender = new float[256];
        for (int i = 0; i < benchRender.Length; i++)
            benchRender[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        DuplexAudioFrame benchFrame = BuildDuplexFrame(benchRender);
        Assert.True(factory.TryCreate(in benchFrame, out _));

        long startTs = Stopwatch.GetTimestamp();
        float sink = 0;
        for (int i = 0; i < 50_000; i++)
        {
            factory.TryCreate(in benchFrame, out IdentityCaptureFrame created);
            sink += created.RenderRms;
        }
        double elapsedMs = Stopwatch.GetElapsedTime(startTs).TotalMilliseconds;

        long allocBefore = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 1_000; i++)
            factory.TryCreate(in benchFrame, out _);
        long allocAfter = GC.GetAllocatedBytesForCurrentThread() - allocBefore;
        output.WriteLine($"IdentityCaptureFrameFactory.TryCreate (50k x 256 samples): {elapsedMs:F3} ms, steadyAlloc={allocAfter} B, sink={sink:F2}");
        Assert.Equal(0, allocAfter);
    }

    [Fact]
    public void AecMetricsSampler_NullSource_IsZeroAllocAndLockFreeFastPath()
    {
        var sampler = new AecMetricsSampler(source: null, NullLogger.Instance, TimeProvider.System);
        sampler.SampleIfDue(100);
        Assert.False(sampler.TryGetLatest(out _));

        long allocBefore = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 10_000; i++)
        {
            sampler.SampleIfDue(i + 1);
            Assert.False(sampler.TryGetLatest(out _));
        }
        long allocAfter = GC.GetAllocatedBytesForCurrentThread() - allocBefore;
        Assert.Equal(0, allocAfter);
    }

    [Fact]
    public async Task InSessionWakeup_LiveFrameDuringReset_PreservesExactOrderAndEachSampleOnce()
    {
        var vad = new PausingVadService();
        var duplex = new TimelineDuplexService();
        int wakeAndGuardSamples = 1600 + WakeupSessionGate.DefaultPostWakeTailGuardMs * 16;
        var wakeup = new FakeWakeupService { DurationMs = 100 };
        var asr = new FakeAsrService();
        using var assistant = VoiceAssistant.CreateBuilder()
            .UseAudio(duplex)
            .UseVad(vad)
            .UseAsr(asr)
            .UseConversation(new FakeConversationSession())
            .UseTts(new FakeTtsService())
            .AddWakeup(wakeup)
            .Build();

        await assistant.StartAsync();

        wakeup.EmitOnNextFeed = true;
        duplex.Emit(ConcatRuns((-0.1f, wakeAndGuardSamples), (0.1f, 6400)));

        vad.AllowSecondReset.Reset();
        wakeup.EmitOnNextFeed = true;
        duplex.Emit(ConcatRuns((-0.2f, wakeAndGuardSamples), (0.2f, 6400)));
        Assert.True(vad.InsideSecondReset.Wait(TimeSpan.FromSeconds(5)));

        duplex.Emit(Enumerable.Repeat(0.3f, 320).ToArray());
        vad.AllowSecondReset.Set();

        DateTime deadline = DateTime.UtcNow.AddSeconds(5);
        while (DateTime.UtcNow < deadline && vad.RecordedSamples < 6400 + 6400 + 320)
            await Task.Delay(10);

        (float Value, int Count)[] runs = CompressRuns(vad.RecordedChunks);
        Assert.Equal([(0.1f, 6400), (0.2f, 6400), (0.3f, 320)], runs);
        await assistant.StopAsync();
    }

    [Fact]
    public void VadIngressBridge_WakeupReplayAuthorization_ScopedToReplayThreadAndSingleSpeechStart()
    {
        using var control = new ControlChannel();
        var stateStore = new StateStore();
        using var stopSignal = new AssistantStopSignal();
        var runtime = TestContextFactory.CreateRuntimeContext(state: stateStore, control: control, stopSignal: stopSignal);
        var speakerGate = new VadSpeakerGate(runtime, session: null, singleTalkEffective: false, NullLogger.Instance);
        var ingress = new VadIngressBridge(control, stateStore, nearEnd: null, speakerGate);
        var startSeg = new AudioSegment(1, 0, 160);
        var startArgs = new VadSpeechEventArgs(VadSpeechEventKind.SpeechStarted, startSeg, startSeg, TimeSpan.Zero);

        ingress.BeginWakeupReplay();
        try
        {
            var otherThread = new Thread(() => ingress.OnSpeechStarted(this, startArgs));
            otherThread.Start();
            otherThread.Join();
            ingress.OnSpeechStarted(this, startArgs);
            ingress.OnSpeechStarted(this, startArgs);
        }
        finally
        {
            ingress.EndWakeupReplay();
        }

        Assert.True(control.TryReadCriticalForTest(out ControlMessage otherThreadMsg));
        Assert.False(otherThreadMsg.Flag2);

        Assert.True(control.TryReadCriticalForTest(out ControlMessage replayMsg));
        Assert.True(replayMsg.Flag2);

        Assert.True(control.TryReadCriticalForTest(out ControlMessage secondMsg));
        Assert.False(secondMsg.Flag2);
    }

    [Theory]
    [InlineData("explicit-flag")]
    [InlineData("epoch-change")]
    [InlineData("sample-gap")]
    public async Task CaptureDiscontinuity_CutsCandidateAndPreventsCrossGapSplicing(string mode)
    {
        var vad = new FramingSpeechVadService();
        var duplex = new TimelineDuplexService();
        var asr = new FakeAsrService();
        using var assistant = VoiceAssistant.CreateBuilder()
            .UseAudio(duplex)
            .UseVad(vad)
            .UseAsr(asr)
            .UseConversation(new FakeConversationSession())
            .UseTts(new FakeTtsService())
            .Build();

        await assistant.StartAsync();

        duplex.Emit(Enumerable.Repeat(0.2f, 1536).ToArray());
        await Task.Delay(50);

        float[] postGap = Enumerable.Repeat(0.3f, 2560).ToArray();
        switch (mode)
        {
            case "explicit-flag":
                duplex.Emit(postGap, hasDiscontinuity: true);
                break;
            case "epoch-change":
                duplex.Emit(postGap, streamEpochOverride: 2);
                break;
            case "sample-gap":
                duplex.AdvanceSampleOffset(3200);
                duplex.Emit(postGap);
                break;
        }
        await Task.Delay(150);

        Assert.Equal(1, vad.ResetCount);
        Assert.Equal(0, asr.StartCount);
        Assert.Equal(AssistantState.Idle, assistant.State);
        await assistant.StopAsync();
    }

    [Fact]
    public async Task CaptureDiscontinuity_DuringOpenListeningTurn_AbandonsStuckTurnAndAllowsNextUtterance()
    {
        var vad = new FramingSpeechVadService();
        var duplex = new TimelineDuplexService();
        var asr = new FakeAsrService { ResultText = "断点后正常识别" };
        using var assistant = VoiceAssistant.CreateBuilder()
            .UseAudio(duplex)
            .UseVad(vad)
            .UseAsr(asr)
            .UseConversation(new FakeConversationSession())
            .UseTts(new FakeTtsService())
            .Build();

        var replied = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
        assistant.UserSpoke += (_, e) => replied.TrySetResult(e.Text);
        await assistant.StartAsync();

        duplex.Emit(Enumerable.Repeat(0.25f, 4096).ToArray());
        DateTime openDeadline = DateTime.UtcNow.AddSeconds(5);
        while (DateTime.UtcNow < openDeadline && (asr.StartCount < 1 || assistant.State == AssistantState.Idle))
            await Task.Delay(10);
        Assert.Equal(1, asr.StartCount);
        Assert.NotEqual(AssistantState.Idle, assistant.State);

        duplex.Emit(Enumerable.Repeat(0.0f, 512).ToArray(), hasDiscontinuity: true);
        DateTime idleDeadline = DateTime.UtcNow.AddSeconds(5);
        while (DateTime.UtcNow < idleDeadline && assistant.State != AssistantState.Idle)
            await Task.Delay(10);
        Assert.Equal(AssistantState.Idle, assistant.State);
        Assert.Equal(1, vad.ResetCount);

        duplex.Emit(Enumerable.Repeat(0.3f, 4096).ToArray());
        DateTime secondAsrDeadline = DateTime.UtcNow.AddSeconds(5);
        while (DateTime.UtcNow < secondAsrDeadline && asr.StartCount < 2)
            await Task.Delay(10);
        vad.EmitEnd(TimeSpan.FromMilliseconds(256));

        string recognized = await replied.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.Equal("断点后正常识别", recognized);
        await assistant.StopAsync();
    }

    [Fact]
    public async Task CaptureDiscontinuity_NonContinuousWakeupModeWithImmediateSpeech_ReturnsToWakeWordWithoutSticking()
    {
        var vad = new FramingSpeechVadService();
        var duplex = new TimelineDuplexService();
        var wakeup = new FakeWakeupService { DurationMs = 100 };
        var asr = new FakeAsrService();
        using var assistant = VoiceAssistant.CreateBuilder()
            .UseAudio(duplex)
            .UseVad(vad)
            .UseAsr(asr)
            .UseConversation(new FakeConversationSession())
            .UseTts(new FakeTtsService())
            .AddWakeup(wakeup)
            .UseOptions(o =>
            {
                o.Wakeup.EnableContinuousConversation = false;
                o.ListeningMinDuration = TimeSpan.Zero;
                o.ListeningMinRms = 0;
            })
            .Build();

        await assistant.StartAsync();

        int wakeAndGuardSamples = 1600 + WakeupSessionGate.DefaultPostWakeTailGuardMs * 16;
        wakeup.EmitOnNextFeed = true;
        duplex.Emit(Enumerable.Repeat(0.25f, wakeAndGuardSamples + 4096).ToArray());
        DateTime openDeadline = DateTime.UtcNow.AddSeconds(5);
        while (DateTime.UtcNow < openDeadline && (asr.StartCount < 1 || assistant.State == AssistantState.Idle))
            await Task.Delay(10);
        Assert.Equal(1, asr.StartCount);

        duplex.Emit(Enumerable.Repeat(0.3f, 4096).ToArray(), hasDiscontinuity: true);
        DateTime settledDeadline = DateTime.UtcNow.AddSeconds(5);
        while (DateTime.UtcNow < settledDeadline && (assistant.State != AssistantState.Idle || assistant.WakeMode != AssistantWakeMode.WaitingForWakeWord))
            await Task.Delay(10);
        await Task.Delay(100);

        Assert.Equal(AssistantState.Idle, assistant.State);
        Assert.Equal(AssistantWakeMode.WaitingForWakeWord, assistant.WakeMode);
        Assert.Equal(1, asr.StartCount);
        await assistant.StopAsync();
    }

    [Fact]
    public async Task CaptureDiscontinuity_AfterSpeechEndedWhileAsrFinishing_PreservesCompletedUtterance()
    {
        var vad = new FramingSpeechVadService();
        var duplex = new TimelineDuplexService();
        var asr = new FakeAsrService { ResultText = "已说完不受中断影响" };
        var finishEntered = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        var finishGate = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        asr.FinishSessionEntered = finishEntered;
        asr.FinishSessionGate = finishGate;
        using var assistant = VoiceAssistant.CreateBuilder()
            .UseAudio(duplex)
            .UseVad(vad)
            .UseAsr(asr)
            .UseConversation(new FakeConversationSession())
            .UseTts(new FakeTtsService())
            .Build();

        var spoke = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
        assistant.UserSpoke += (_, e) => spoke.TrySetResult(e.Text);
        await assistant.StartAsync();

        duplex.Emit(Enumerable.Repeat(0.25f, 4096).ToArray());
        DateTime openDeadline = DateTime.UtcNow.AddSeconds(5);
        while (DateTime.UtcNow < openDeadline && asr.StartCount < 1)
            await Task.Delay(10);

        vad.EmitEnd(TimeSpan.FromMilliseconds(256));
        await finishEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));

        duplex.Emit(Enumerable.Repeat(0.1f, 512).ToArray(), hasDiscontinuity: true);
        finishGate.TrySetResult(true);

        string recognized = await spoke.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.Equal("已说完不受中断影响", recognized);
        await assistant.StopAsync();
    }

    [Fact]
    public async Task CaptureDiscontinuity_BurstOverCriticalLaneCapacity_CoalescesWithoutFaulting()
    {
        var vad = new FramingSpeechVadService();
        var duplex = new TimelineDuplexService();
        using var assistant = VoiceAssistant.CreateBuilder()
            .UseAudio(duplex)
            .UseVad(vad)
            .UseAsr(new FakeAsrService())
            .UseConversation(new FakeConversationSession())
            .UseTts(new FakeTtsService())
            .Build();

        Exception? fault = null;
        assistant.Faulted += (_, e) => Volatile.Write(ref fault, e.Exception);
        await assistant.StartAsync();

        duplex.Emit(Enumerable.Repeat(0.0f, 512).ToArray());
        for (int i = 0; i < 32; i++)
            duplex.Emit(Enumerable.Repeat(0.0f, 512).ToArray(), hasDiscontinuity: true);
        await Task.Delay(100);

        Assert.Null(Volatile.Read(ref fault));
        Assert.Equal(AssistantState.Idle, assistant.State);
        await assistant.StopAsync();
    }

    [Fact]
    public async Task InSessionWakeup_BackToBackAndDeferredLiveFrames_FeedExactOrderWithoutDuplication()
    {
        var vad = new PausingVadService();
        var duplex = new TimelineDuplexService();
        var wakeup = new FakeWakeupService { DurationMs = 100 };
        using var assistant = VoiceAssistant.CreateBuilder()
            .UseAudio(duplex)
            .UseVad(vad)
            .UseAsr(new FakeAsrService())
            .UseConversation(new FakeConversationSession())
            .UseTts(new FakeTtsService())
            .AddWakeup(wakeup)
            .Build();

        await assistant.StartAsync();

        int wakeAndGuardSamples = 1600 + WakeupSessionGate.DefaultPostWakeTailGuardMs * 16;
        wakeup.EmitOnNextFeed = true;
        duplex.Emit(ConcatRuns((-0.1f, wakeAndGuardSamples), (0.1f, 6400)));

        vad.AllowSecondReset.Reset();
        wakeup.EmitOnNextFeed = true;
        duplex.Emit(ConcatRuns((-0.2f, wakeAndGuardSamples), (0.2f, 6400)));
        duplex.Emit(Enumerable.Repeat(0.3f, 320).ToArray());
        vad.AllowSecondReset.Set();

        DateTime deadline = DateTime.UtcNow.AddSeconds(5);
        while (DateTime.UtcNow < deadline && vad.RecordedSamples < 6400 + 6400 + 320)
            await Task.Delay(10);

        (float Value, int Count)[] runs = CompressRuns(vad.RecordedChunks);
        Assert.Equal([(0.1f, 6400), (0.2f, 6400), (0.3f, 320)], runs);
        await assistant.StopAsync();
    }

    [Fact]
    public async Task InSessionWakeup_BackToBackWhileFirstReplayInFlight_MutesStaleReplayAndNeverSplicesIntoSecondTurn()
    {
        var vad = new PausingSpeechVadService();
        var duplex = new TimelineDuplexService();
        var wakeup = new FakeWakeupService { DurationMs = 100 };
        var asr = new FakeAsrService { ResultText = "第二次唤醒生效" };
        using var assistant = VoiceAssistant.CreateBuilder()
            .UseAudio(duplex)
            .UseVad(vad)
            .UseAsr(asr)
            .UseConversation(new FakeConversationSession())
            .UseTts(new FakeTtsService())
            .AddWakeup(wakeup)
            .UseOptions(o =>
            {
                o.ListeningMinDuration = TimeSpan.Zero;
                o.ListeningMinRms = 0;
            })
            .Build();

        var spoke = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
        var thirdWakeupObserved = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        int wakeupCount = 0;
        assistant.UserSpoke += (_, e) => spoke.TrySetResult(e.Text);
        assistant.WakeupDetected += (_, _) =>
        {
            if (Interlocked.Increment(ref wakeupCount) >= 3)
                thirdWakeupObserved.TrySetResult();
        };
        await assistant.StartAsync();

        wakeup.EmitOnNextFeed = true;
        duplex.Emit(new float[1600]);

        int wakeAndGuardSamples = 1600 + WakeupSessionGate.DefaultPostWakeTailGuardMs * 16;
        vad.PauseOnSample = 0.2f;
        vad.AllowPausedPredict.Reset();
        wakeup.EmitOnNextFeed = true;
        duplex.Emit(ConcatRuns((0.0f, wakeAndGuardSamples), (0.2f, 4096)));
        Assert.True(vad.PausedInPredict.Wait(TimeSpan.FromSeconds(5)));

        wakeup.EmitOnNextFeed = true;
        duplex.Emit(ConcatRuns((0.0f, wakeAndGuardSamples), (0.4f, 4096)));
        await thirdWakeupObserved.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await Task.Delay(50);

        vad.AllowPausedPredict.Set();
        DateTime asrDeadline = DateTime.UtcNow.AddSeconds(5);
        while (DateTime.UtcNow < asrDeadline && asr.FedChunks.Count == 0)
            await Task.Delay(10);
        vad.EmitEnd(TimeSpan.FromMilliseconds(256));

        string recognized = await spoke.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.Equal("第二次唤醒生效", recognized);
        Assert.Equal(1, asr.StartCount);
        Assert.NotEmpty(asr.FedChunks);
        Assert.All(asr.FedChunks, static chunk => Assert.All(chunk, static s => Assert.Equal(0.4f, s)));
        await assistant.StopAsync();
    }

    [Fact]
    public async Task AssistantLifecycle_StopWhileAsrFeedLoopActive_QuiescesBeforeAudioBufferResetWithoutFault()
    {
        var enteredFeed = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var cancelCalled = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        using var allowFeedReturn = new ManualResetEventSlim(false);
        var asr = new BlockingFeedAsrService(enteredFeed, cancelCalled, allowFeedReturn);
        var record = new FakeAudioRecordService();
        var play = new FakeAudioPlayService();
        var vad = new FakeVadService { WriteAudioToPipeline = samples => record.EmitData(samples) };
        var faults = new List<AssistantFaultedEventArgs>();

        using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
            .UseOptions(o =>
            {
                o.ListeningMinDuration = TimeSpan.Zero;
                o.ListeningMinRms = 0;
            })
            .UseAudio(record, play)
            .UseVad(vad)
            .UseAsr(asr)
            .UseConversation(new FakeConversationSession())
            .UseTts(new FakeTtsService())
            .Build();
        assistant.Faulted += (_, e) => faults.Add(e);

        await assistant.StartAsync();

        vad.EmitSpeechStarted();
        vad.EmitSpeaking(Enumerable.Repeat(0.2f, 4096).ToArray());
        vad.EmitSpeaking(Enumerable.Repeat(0.3f, 4096).ToArray());
        await enteredFeed.Task.WaitAsync(TimeSpan.FromSeconds(5));

        Task stopTask = assistant.StopAsync();
        await Wave0TestHelpers.WaitUntilAsync(() => record.StopCount >= 1, TimeSpan.FromSeconds(5));
        Assert.False(stopTask.IsCompleted);

        allowFeedReturn.Set();
        await stopTask.WaitAsync(TimeSpan.FromSeconds(5));
        await cancelCalled.Task.WaitAsync(TimeSpan.FromSeconds(5));

        Assert.Empty(faults);
        Assert.Equal(AssistantState.Stopped, assistant.State);
    }

    [Fact]
    public async Task FakeAudioRecordService_EmitBeforeStartAndAfterStop_KeepsTimelineAlignedWithFrontend()
    {
        using var harness = new TestAssistantHarness(configureOptions: o =>
        {
            o.ListeningMinDuration = TimeSpan.Zero;
            o.ListeningMinRms = 0;
        });
        harness.Asr.ResultText = "对齐成功";
        var spoke = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
        harness.Assistant.UserSpoke += (_, e) => spoke.TrySetResult(e.Text);

        Assert.Equal(AudioSegment.Empty, harness.Record.EmitData(Enumerable.Repeat(0.99f, 640).ToArray()));

        await harness.Assistant.StartAsync();

        float[] speech = Enumerable.Repeat(0.35f, 1600).ToArray();
        harness.Vad.EmitSpeechStarted();
        harness.Vad.EmitSpeaking(speech);
        harness.Vad.EmitSpeechEnded(TimeSpan.FromMilliseconds(100));

        string text = await spoke.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await harness.Assistant.StopAsync();

        Assert.Equal(AudioSegment.Empty, harness.Record.EmitData(Enumerable.Repeat(0.88f, 320).ToArray()));

        Assert.Equal("对齐成功", text);
        Assert.Empty(harness.Faults);
        float[] fed = harness.Asr.FedChunks.SelectMany(static c => c).ToArray();
        Assert.Equal(1600, fed.Length);
        Assert.All(fed, static s => Assert.Equal(0.35f, s));
    }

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

        startGate.TrySetResult(true);

        await harness.WaitForIdleAfterReplyAsync(TimeSpan.FromSeconds(5));
        await harness.Assistant.StopAsync();

        Assert.Contains("UserSpoke:早到句末不丢句", harness.Events);
        Assert.Contains("ResponsePlayed:你好，我在。", harness.Events);
        Assert.NotEmpty(harness.Asr.FedChunks);
        Assert.Contains(harness.Asr.FedChunks, static chunk => chunk.Length == 800 && Math.Abs(chunk[0] - 0.35f) < 1e-6f);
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
        Assert.Equal(257 * 512, harness.Asr.FedChunks.Sum(static c => c.Length));
        Assert.Equal(0.019f, harness.Asr.FedChunks[0][0]);
        Assert.Equal(0.2f, harness.Asr.FedChunks[^1][0]);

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

    private sealed class BlockingFeedAsrService(TaskCompletionSource enteredFeed, TaskCompletionSource cancelCalled, ManualResetEventSlim allowReturn)
        : IStreamingAsrService
    {
        private int _calls;

        public Task<SessionInfo> StartSessionAsync(CancellationToken ct = default) => Task.FromResult(new SessionInfo("block-1"));

        public void FeedAudio(ReadOnlySpan<float> samples, string sessionId)
        {
            if (Interlocked.Increment(ref _calls) == 1)
            {
                enteredFeed.TrySetResult();
                allowReturn.Wait(TimeSpan.FromSeconds(5));
            }
        }

        public IAsyncEnumerable<AsrResult> StreamResultsAsync(string sessionId, CancellationToken ct = default) => AsyncEnumerable.Empty<AsrResult>();

        public Task<AsrResult?> FinishSessionAsync(string sessionId, CancellationToken ct = default)
            => Task.FromResult<AsrResult?>(new AsrResult { Text = "ok" });

        public Task CancelSessionAsync(string sessionId, CancellationToken ct = default)
        {
            cancelCalled.TrySetResult();
            return Task.CompletedTask;
        }

        public void Dispose() { }
    }

    private sealed class PausingSpeechVadService : IVoiceActivityDetectionService
    {
        private readonly Lock _gate = new();
        private bool _speaking;
        private AudioSegment _speechSegment;

        public float PauseOnSample { get; set; } = -1f;
        public ManualResetEventSlim PausedInPredict { get; } = new(false);
        public ManualResetEventSlim AllowPausedPredict { get; } = new(true);

        public event EventHandler<VadSpeechEventArgs>? SpeechStarted;
        public event EventHandler<VadSpeechEventArgs>? Speaking;
        public event EventHandler<VadSpeechEventArgs>? SpeechEnded;
        public event EventHandler<VadProbabilityEventArgs>? ProbabilityUpdated { add { } remove { } }

        public void FeedAudio(ReadOnlySpan<float> samples, in AudioSegment segment)
        {
            if (samples.IsEmpty || MathF.Abs(samples[0]) < 0.01f)
                return;

            float marker = samples[0];
            if (MathF.Abs(marker - PauseOnSample) < 1e-4f)
            {
                PausedInPredict.Set();
                AllowPausedPredict.Wait(TimeSpan.FromSeconds(5));
            }

            lock (_gate)
            {
                if (!_speaking)
                {
                    _speaking = true;
                    _speechSegment = segment;
                    SpeechStarted?.Invoke(this, new VadSpeechEventArgs(VadSpeechEventKind.SpeechStarted, segment, segment, TimeSpan.Zero));
                }
                else
                {
                    _speechSegment = new AudioSegment(segment.StreamEpoch, _speechSegment.StartSample, segment.EndSampleExclusive);
                }

                Speaking?.Invoke(this, new VadSpeechEventArgs(VadSpeechEventKind.Speaking, _speechSegment, segment, TimeSpan.Zero));
            }
        }

        public void EmitEnd(TimeSpan duration)
        {
            lock (_gate)
            {
                if (!_speaking)
                    return;
                _speaking = false;
                AudioSegment full = _speechSegment.IsNonEmpty ? _speechSegment : new AudioSegment(1, 0, 1);
                _speechSegment = AudioSegment.Empty;
                SpeechEnded?.Invoke(this, new VadSpeechEventArgs(VadSpeechEventKind.SpeechEnded, full, AudioSegment.Empty, duration));
            }
        }

        public void Reset()
        {
            lock (_gate)
            {
                _speaking = false;
                _speechSegment = AudioSegment.Empty;
            }
        }

        public void Dispose() { }
    }

    private sealed class TimelineDuplexService : IAudioDuplexService
    {
        private long _nextSample;
        private long _streamEpoch = 1;
        private long _sequence;

        public AudioOptionsBase Options { get; } = new TestAudioOptions();
        public bool IsRecording { get; private set; }
        public bool IsPlaying => false;
        public int QueueSize => 0;
        public AudioServiceState State => IsRecording ? AudioServiceState.Active : AudioServiceState.Idle;
        public bool EnableAec { get; set; } = true;
        public bool EnableDnr { get; set; }
        public bool EnableHpf { get; set; }

        public event Action<ReadOnlySpan<float>>? AudioCaptured { add { } remove { } }
        public event EventHandler<AudioErrorEventArgs>? ErrorOccurred { add { } remove { } }
        public event EventHandler<AudioXrunEventArgs>? XrunOccurred { add { } remove { } }
        public event EventHandler? PlaybackCompleted { add { } remove { } }
        public event EventHandler<AudioQueueOverflowEventArgs>? QueueOverflowed { add { } remove { } }
        public event DuplexAudioFrameHandler? DuplexFrameCaptured { add { } remove { } }
        public event ProcessedCaptureFrameHandler? ProcessedCaptureFrameReady;

        public void AdvanceSampleOffset(long delta) => _nextSample += delta;

        public void Emit(float[] audio, bool hasDiscontinuity = false, long? streamEpochOverride = null)
        {
            if (streamEpochOverride is { } nextEpoch && nextEpoch != _streamEpoch)
            {
                _streamEpoch = nextEpoch;
                _nextSample = 0;
            }

            long seq = ++_sequence;
            var range = new CaptureRange(_streamEpoch, seq, seq, _nextSample, _nextSample + audio.Length, seq);
            _nextSample += audio.Length;
            var frame = new ProcessedCaptureFrame(range, 16000, 1, audio, DelaySamples: 0, HasDiscontinuity: hasDiscontinuity);
            ProcessedCaptureFrameReady?.Invoke(in frame);
        }

        public IReadOnlyList<AudioDevice> ListAudioDevices(AudioDeviceType? deviceType = null, bool includeAllBackends = false) => [];
        public int GetDefaultInputDevice() => 0;
        public int GetDefaultOutputDevice() => 0;
        public Task StartRecordingAsync(int deviceIndex = -1, CancellationToken cancellationToken = default) => Task.CompletedTask;
        public Task StopRecordingAsync(CancellationToken cancellationToken = default) => Task.CompletedTask;
        public Task StartPlayingAsync(int deviceIndex = -1, CancellationToken cancellationToken = default) => Task.CompletedTask;
        public Task StopPlayingAsync(CancellationToken cancellationToken = default) => Task.CompletedTask;
        public Task SwitchDeviceAsync(int deviceIndex, CancellationToken cancellationToken = default) => Task.CompletedTask;
        public void ClearQueue() { }
        public bool TryEnqueue(ReadOnlySpan<float> data, out int droppedSamples) { droppedSamples = 0; return true; }

        public Task StartAsync(int inputDeviceIndex = -1, int outputDeviceIndex = -1, CancellationToken cancellationToken = default)
        {
            IsRecording = true;
            return Task.CompletedTask;
        }

        public Task StopAsync(CancellationToken cancellationToken = default) { IsRecording = false; return Task.CompletedTask; }
        public void Dispose() { }
    }

    private sealed class PausingVadService : IVoiceActivityDetectionService
    {
        private readonly Lock _gate = new();
        private int _resetCount;
        private int _recordedSamples;

        public ManualResetEventSlim InsideSecondReset { get; } = new(false);
        public ManualResetEventSlim AllowSecondReset { get; } = new(true);
        public ConcurrentQueue<float[]> RecordedChunks { get; } = new();
        public int RecordedSamples => Volatile.Read(ref _recordedSamples);

        public event EventHandler<VadSpeechEventArgs>? SpeechStarted { add { } remove { } }
        public event EventHandler<VadSpeechEventArgs>? Speaking { add { } remove { } }
        public event EventHandler<VadSpeechEventArgs>? SpeechEnded { add { } remove { } }
        public event EventHandler<VadProbabilityEventArgs>? ProbabilityUpdated { add { } remove { } }

        public void FeedAudio(ReadOnlySpan<float> samples, in AudioSegment segment)
        {
            lock (_gate)
                RecordedChunks.Enqueue(samples.ToArray());
            Interlocked.Add(ref _recordedSamples, samples.Length);
        }

        public void Reset()
        {
            int count;
            lock (_gate)
                count = ++_resetCount;

            if (count == 2)
            {
                InsideSecondReset.Set();
                AllowSecondReset.Wait(TimeSpan.FromSeconds(5));
            }
        }

        public void Dispose() { }
    }

    private sealed class FramingSpeechVadService : IVoiceActivityDetectionService
    {
        private readonly Lock _gate = new();
        private bool _speaking;
        private AudioSegment _speechSegment;
        private int _resetCount;

        public int ResetCount => Volatile.Read(ref _resetCount);

        public event EventHandler<VadSpeechEventArgs>? SpeechStarted;
        public event EventHandler<VadSpeechEventArgs>? Speaking;
        public event EventHandler<VadSpeechEventArgs>? SpeechEnded;
        public event EventHandler<VadProbabilityEventArgs>? ProbabilityUpdated { add { } remove { } }

        public void FeedAudio(ReadOnlySpan<float> samples, in AudioSegment segment)
        {
            const int window = 512;
            lock (_gate)
            {
                for (int offset = 0; offset + window <= samples.Length; offset += window)
                {
                    ReadOnlySpan<float> slice = samples.Slice(offset, window);
                    bool voiced = MathF.Abs(slice[0]) > 0.01f;
                    if (!voiced)
                        continue;

                    var chunkSeg = new AudioSegment(segment.StreamEpoch, segment.StartSample + offset, segment.StartSample + offset + window);
                    if (!_speaking)
                    {
                        _speaking = true;
                        _speechSegment = chunkSeg;
                        SpeechStarted?.Invoke(this, new VadSpeechEventArgs(VadSpeechEventKind.SpeechStarted, chunkSeg, chunkSeg, TimeSpan.Zero));
                    }
                    else
                    {
                        _speechSegment = new AudioSegment(chunkSeg.StreamEpoch, _speechSegment.StartSample, chunkSeg.EndSampleExclusive);
                    }

                    Speaking?.Invoke(this, new VadSpeechEventArgs(VadSpeechEventKind.Speaking, _speechSegment, chunkSeg, TimeSpan.Zero));
                }
            }
        }

        public void EmitEnd(TimeSpan duration)
        {
            lock (_gate)
            {
                if (!_speaking)
                    return;
                _speaking = false;
                AudioSegment full = _speechSegment.IsNonEmpty ? _speechSegment : new AudioSegment(1, 0, 1);
                _speechSegment = AudioSegment.Empty;
                SpeechEnded?.Invoke(this, new VadSpeechEventArgs(VadSpeechEventKind.SpeechEnded, full, AudioSegment.Empty, duration));
            }
        }

        public void Reset()
        {
            lock (_gate)
            {
                _speaking = false;
                _speechSegment = AudioSegment.Empty;
                Interlocked.Increment(ref _resetCount);
            }
        }

        public void Dispose() { }
    }

    private static (float Value, int Count)[] CompressRuns(ConcurrentQueue<float[]> chunks)
    {
        var runs = new List<(float Value, int Count)>();
        foreach (float[] chunk in chunks)
        {
            for (int i = 0; i < chunk.Length; i++)
            {
                float val = chunk[i];
                if (runs.Count > 0 && MathF.Abs(runs[^1].Value - val) < 1e-6f)
                    runs[^1] = (runs[^1].Value, runs[^1].Count + 1);
                else
                    runs.Add((val, 1));
            }
        }
        return runs.ToArray();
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

    private static CaptureRange Range(long epoch, long start, long end) => new(epoch, start, end, start, end, end * 10);

    private static DuplexAudioFrame BuildDuplexFrame(float[] render)
    {
        float[] capture = [0.1f, 0.2f, 0.3f, 0.4f];
        CaptureRange range = Range(1, 0, capture.Length);
        CaptureSignalTimeline afterAecTimeline = CaptureSignalTimeline.FromWholeBuffer(in range, capture.Length);
        return new DuplexAudioFrame(
            SequenceNumber: 1,
            TimestampTicks: 100,
            SampleRate: 16000,
            Channels: 1,
            FrameCount: (uint)capture.Length,
            CaptureProcessed: true,
            RenderReference: render,
            CaptureRaw: capture,
            CaptureBeforeAec: capture,
            CaptureAfterAec: capture,
            StreamEpoch: 1,
            StartSample: 0,
            HasDiscontinuity: false,
            Timeline: new DuplexCaptureTimeline(afterAecTimeline, afterAecTimeline, afterAecTimeline));
    }

    private static float ReferenceRms(ReadOnlySpan<float> samples)
    {
        if (samples.IsEmpty)
            return 0f;
        double energy = 0;
        int count = 0;
        for (int i = 0; i < samples.Length; i++)
        {
            float value = samples[i];
            if (float.IsFinite(value))
            {
                energy += (double)value * value;
                count++;
            }
        }
        return count > 0 ? MathF.Sqrt((float)(energy / count)) : 0f;
    }
}
