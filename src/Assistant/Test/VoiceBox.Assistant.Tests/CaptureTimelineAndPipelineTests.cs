using System.Collections.Concurrent;
using System.Diagnostics;
using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Diagnostics.Metrics;
using VoiceBox.Assistant.Modules.AudioFrontend.Adapters;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.TurnBoundary.Controllers;
using VoiceBox.Assistant.Modules.Wakeup.Controllers;
using VoiceBox.Assistant.Runtime.Control;
using VoiceBox.Assistant.Runtime.Control.Models;
using VoiceBox.Assistant.Runtime.Control.State;
using VoiceBox.Assistant.Runtime.Lifecycle;
using VoiceBox.Assistant.Runtime.Lifecycle.Controllers;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Core.Services.AudioService;
using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.VadService;
using VoiceBox.Core.Services.VadService.Models;
using Xunit;
using Xunit.Abstractions;

namespace VoiceBox.Assistant.Tests;

public sealed class CaptureTimelineAndPipelineTests(ITestOutputHelper output)
{
    [Fact]
    public void SpeakerCaptureFrameFactory_ComputeRms_MatchesScalarForFiniteAndNonFiniteInputs()
    {
        SpeakerCaptureDescriptor descriptor = SpeakerCaptureDescriptor.Create(16000, 1, SampleFormat.Float32, true, true, "test");
        var factory = new SpeakerCaptureFrameFactory(descriptor);
        var rng = new Random(123);

        int[] lengths = [0, 1, 3, 7, 8, 15, 16, 17, 255, 256, 257, 1024];
        foreach (int len in lengths)
        {
            var render = new float[len];
            for (int i = 0; i < len; i++)
                render[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

            float expected = ReferenceRms(render);
            DuplexAudioFrame frame = BuildDuplexFrame(render);
            Assert.True(factory.TryCreate(in frame, out SpeakerCaptureFrame identity));
            Assert.Equal(expected, identity.RenderRms, tolerance: 1e-6f);
        }

        // Non-finite cases (NaN, +Inf, -Inf, all-NaN).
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
            Assert.True(factory.TryCreate(in frame, out SpeakerCaptureFrame identity));
            Assert.Equal(ReferenceRms(edge), identity.RenderRms, tolerance: 1e-6f);
        }

        // Benchmark & zero-alloc check.
        var benchRender = new float[256];
        for (int i = 0; i < benchRender.Length; i++)
            benchRender[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        DuplexAudioFrame benchFrame = BuildDuplexFrame(benchRender);
        Assert.True(factory.TryCreate(in benchFrame, out _));

        long startTs = Stopwatch.GetTimestamp();
        float sink = 0;
        for (int i = 0; i < 50_000; i++)
        {
            factory.TryCreate(in benchFrame, out SpeakerCaptureFrame created);
            sink += created.RenderRms;
        }
        double elapsedMs = Stopwatch.GetElapsedTime(startTs).TotalMilliseconds;

        long allocBefore = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 1_000; i++)
            factory.TryCreate(in benchFrame, out _);
        long allocAfter = GC.GetAllocatedBytesForCurrentThread() - allocBefore;
        output.WriteLine($"SpeakerCaptureFrameFactory.TryCreate (50k x 256 samples): {elapsedMs:F3} ms, steadyAlloc={allocAfter} B, sink={sink:F2}");
        Assert.Equal(0, allocAfter);
    }

    [Fact]
    public void AecMetricsSampler_NullSource_IsZeroAllocAndLockFreeFastPath()
    {
        var sampler = new AecMetricsSampler(source: null, NullLogger.Instance);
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
        // 100ms wake word (1600 samples) + default post-wake tail guard stripped before replay.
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

        // 1. Initial wakeup emits wake+guard samples (-0.1f) + 6400 post-wake command samples (0.1f) (Reset #1).
        wakeup.EmitOnNextFeed = true;
        duplex.Emit(ConcatRuns((-0.1f, wakeAndGuardSamples), (0.1f, 6400)));

        // 2. In-session wakeup triggers Reset #2 on control thread and pauses inside Reset().
        vad.AllowSecondReset.Reset();
        wakeup.EmitOnNextFeed = true;
        duplex.Emit(ConcatRuns((-0.2f, wakeAndGuardSamples), (0.2f, 6400)));
        Assert.True(vad.InsideSecondReset.Wait(TimeSpan.FromSeconds(5)));

        // 3. Live frame 0.3 arrives while Reset #2 is paused; must NOT overtake replay 0.2 and must NOT deadlock.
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
    public void SpeechBoundaryIngress_WakeupReplayAuthorization_ScopedToReplayThreadAndSingleSpeechStart()
    {
        using var mailbox = new ControlMailbox();
        var stateStore = new TurnStateStore();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        using var lifecycle = new AssistantLifecycle(tasks, NullLogger.Instance);
        var speakerGate = new VadSpeakerGate(speaker: null, mailbox, tasks, lifecycle, NullLogger.Instance);
        var ingress = new SpeechBoundaryIngress(mailbox, stateStore, listeningMinDurationMs: 200, listeningMinRms: 0.02f, nearEnd: null, speakerGate);
        var startSeg = new AudioSegment(1, 0, 160);
        var startArgs = new VadSpeechEventArgs(VadSpeechEventKind.SpeechStarted, startSeg, startSeg, TimeSpan.Zero);

        ingress.BeginWakeupReplay();
        try
        {
            // Another thread observing SpeechStarted while replay is active must NOT steal wakeup replay auth.
            var otherThread = new Thread(() => ingress.OnSpeechStarted(this, startArgs));
            otherThread.Start();
            otherThread.Join();
            // Replay thread itself DOES receive authorization once.
            ingress.OnSpeechStarted(this, startArgs);
            // Subsequent SpeechStarted on the same thread after consumption must NOT reuse auth.
            ingress.OnSpeechStarted(this, startArgs);
        }
        finally
        {
            ingress.EndWakeupReplay();
        }

        Assert.True(mailbox.TryReadCriticalForTest(out ControlMessage otherThreadMsg));
        Assert.False(otherThreadMsg.Flag2);

        Assert.True(mailbox.TryReadCriticalForTest(out ControlMessage replayMsg));
        Assert.True(replayMsg.Flag2);

        Assert.True(mailbox.TryReadCriticalForTest(out ControlMessage secondMsg));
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

        // 96 ms (1536 samples) < default 200 ms listening threshold.
        duplex.Emit(Enumerable.Repeat(0.2f, 1536).ToArray());
        await Task.Delay(50);

        // 160 ms (2560 samples) also < 200 ms, separated by discontinuity -> must NOT splice into a 256 ms turn!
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

        // Exceed 200 ms threshold (4096 samples = 256 ms) so turn opens ASR and enters Listening/Recognizing.
        duplex.Emit(Enumerable.Repeat(0.25f, 4096).ToArray());
        DateTime openDeadline = DateTime.UtcNow.AddSeconds(5);
        while (DateTime.UtcNow < openDeadline && (asr.StartCount < 1 || assistant.State == AssistantState.Idle))
            await Task.Delay(10);
        Assert.Equal(1, asr.StartCount);
        Assert.NotEqual(AssistantState.Idle, assistant.State);

        // Discontinuity mid-utterance (no OnSpeechEnded from VAD): must reset VAD, cancel old ASR, and return to Idle.
        duplex.Emit(Enumerable.Repeat(0.0f, 512).ToArray(), hasDiscontinuity: true);
        DateTime idleDeadline = DateTime.UtcNow.AddSeconds(5);
        while (DateTime.UtcNow < idleDeadline && assistant.State != AssistantState.Idle)
            await Task.Delay(10);
        Assert.Equal(AssistantState.Idle, assistant.State);
        Assert.Equal(1, vad.ResetCount);

        // New post-discontinuity utterance completes cleanly.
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

        // Initial wakeup enters active conversation and opens Turn 1 via post-wake one-shot replay (wake+guard + 4096 command).
        int wakeAndGuardSamples = 1600 + WakeupSessionGate.DefaultPostWakeTailGuardMs * 16;
        wakeup.EmitOnNextFeed = true;
        duplex.Emit(Enumerable.Repeat(0.25f, wakeAndGuardSamples + 4096).ToArray());
        DateTime openDeadline = DateTime.UtcNow.AddSeconds(5);
        while (DateTime.UtcNow < openDeadline && (asr.StartCount < 1 || assistant.State == AssistantState.Idle))
            await Task.Delay(10);
        Assert.Equal(1, asr.StartCount);

        // Discontinuous frame carries immediate speech -> must abandon Turn 1, return to WaitingForWakeWord, and NOT stick in Listening.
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

        // Discontinuity arrives while FinishSessionAsync is in flight (and right as it completes).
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

        // 1. Initial wakeup with wake+guard + 6400 post-wake command (Reset #1).
        int wakeAndGuardSamples = 1600 + WakeupSessionGate.DefaultPostWakeTailGuardMs * 16;
        wakeup.EmitOnNextFeed = true;
        duplex.Emit(ConcatRuns((-0.1f, wakeAndGuardSamples), (0.1f, 6400)));

        // 2. First in-session wakeup + live frame 0.3 immediately after (before control completes),
        // verifying live frame arriving before Reset() is deferred and replayed strictly after 0.2.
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

        // 1. Initial wakeup with silence enters conversation mode (Reset #1).
        wakeup.EmitOnNextFeed = true;
        duplex.Emit(new float[1600]);

        // 2. In-session wakeup #1 (0.2f post-wake): pauses inside Predict(0.2f) BEFORE emitting OnSpeechStarted/OnSpeaking.
        int wakeAndGuardSamples = 1600 + WakeupSessionGate.DefaultPostWakeTailGuardMs * 16;
        vad.PauseOnSample = 0.2f;
        vad.AllowPausedPredict.Reset();
        wakeup.EmitOnNextFeed = true;
        duplex.Emit(ConcatRuns((0.0f, wakeAndGuardSamples), (0.2f, 4096)));
        Assert.True(vad.PausedInPredict.Wait(TimeSpan.FromSeconds(5)));

        // 3. While wakeup #1 is still in-flight on background drain, in-session wakeup #2 (0.4f post-wake) fires on control thread!
        wakeup.EmitOnNextFeed = true;
        duplex.Emit(ConcatRuns((0.0f, wakeAndGuardSamples), (0.4f, 4096)));
        await thirdWakeupObserved.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await Task.Delay(50);

        // 4. Release stale wakeup #1's Predict(0.2f); its callbacks must be muted and NEVER reach ASR or splice with 0.4f.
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

    private sealed class PausingSpeechVadService : IVoiceActivityDetectionService
    {
        private readonly object _gate = new();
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
        private readonly object _gate = new();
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
        private readonly object _gate = new();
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

    private static CaptureRange Range(long epoch, long start, long end)
        => new(epoch, start, end, start, end, end * 10);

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
        return count > 0 ? (float)Math.Sqrt(energy / count) : 0f;
    }
}
