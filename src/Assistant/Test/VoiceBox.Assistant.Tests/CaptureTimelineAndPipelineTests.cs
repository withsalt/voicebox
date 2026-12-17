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
using VoiceBox.Assistant.Realtime.Timeline;
using VoiceBox.Assistant.Runtime.Control;
using VoiceBox.Assistant.Runtime.Control.Models;
using VoiceBox.Assistant.Runtime.Control.State;
using VoiceBox.Assistant.Runtime.Lifecycle;
using VoiceBox.Assistant.Runtime.Lifecycle.Controllers;
using VoiceBox.Assistant.Tests.Fakes;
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
    public void CaptureTimelineReservoir_TryLocate_CoversUnwrappedWrappedCrossBoundaryAndBitExactEdges()
    {
        var reservoir = new CaptureTimelineReservoir(capacitySamples: 16);

        // 1. Unwrapped: add [0..10), duplicate pattern [1, 2, 3] at offsets 1 and 6 -> newest (6) must win.
        float[] first = [0f, 1f, 2f, 3f, 4f, 5f, 1f, 2f, 3f, 9f];
        Assert.False(reservoir.Add(first, Range(1, 0, first.Length)));
        Assert.True(reservoir.TryLocate([1f, 2f, 3f], out long epoch, out long start, out long end));
        Assert.Equal(1, epoch);
        Assert.Equal(6, start);
        Assert.Equal(9, end);

        // Miss in unwrapped buffer.
        Assert.False(reservoir.TryLocate([1f, 2f, 4f], out _, out _, out _));

        // 2. Wrap around: add 10 more samples -> total 20, retained [4..20), oldestIndex = 4, writeIndex = 4.
        // Retained sequence: [4, 5, 1, 2, 3, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
        // Physical layout: indices [4..15] = [4, 5, 1, 2, 3, 9, 10, 11, 12, 13, 14, 15], indices [0..3] = [16, 17, 18, 19].
        float[] second = [10f, 11f, 12f, 13f, 14f, 15f, 16f, 17f, 18f, 19f];
        Assert.False(reservoir.Add(second, Range(1, 10, 20)));

        // Match strictly in tail segment [0..3].
        Assert.True(reservoir.TryLocate([17f, 18f, 19f], out _, out start, out end));
        Assert.Equal(17, start);
        Assert.Equal(20, end);

        // Match crossing physical wrap boundary (physical 14,15 -> 0,1 = logical 14,15,16,17).
        Assert.True(reservoir.TryLocate([14f, 15f, 16f, 17f], out _, out start, out end));
        Assert.Equal(14, start);
        Assert.Equal(18, end);

        // Match strictly in head segment [4..15].
        Assert.True(reservoir.TryLocate([1f, 2f, 3f], out _, out start, out end));
        Assert.Equal(6, start);
        Assert.Equal(9, end);

        // Single-sample match in tail, boundary, head.
        Assert.True(reservoir.TryLocate([19f], out _, out start, out end));
        Assert.Equal(19, start);
        Assert.Equal(20, end);
        Assert.True(reservoir.TryLocate([15f], out _, out start, out end));
        Assert.Equal(15, start);
        Assert.Equal(16, end);
        Assert.True(reservoir.TryLocate([4f], out _, out start, out end));
        Assert.Equal(4, start);
        Assert.Equal(5, end);

        // Exact full-capacity match across wrap boundary.
        float[] fullRetained = [4f, 5f, 1f, 2f, 3f, 9f, 10f, 11f, 12f, 13f, 14f, 15f, 16f, 17f, 18f, 19f];
        Assert.True(reservoir.TryLocate(fullRetained, out _, out start, out end));
        Assert.Equal(4, start);
        Assert.Equal(20, end);

        // Duplicate across head, cross-boundary, and tail -> newest wins.
        var dupReservoir = new CaptureTimelineReservoir(capacitySamples: 12);
        // Add 16 samples -> retained [4..16), oldestIndex = 4, physical [4..11] + [0..3].
        // Retained logical: [7, 8, 9, 0, 7, 8, 9, 7, 8, 9, 7, 8] -> [7,8] appears at logical 4, 8, 11(boundary), 14(tail).
        float[] dupData = [0f, 0f, 0f, 0f, 7f, 8f, 9f, 0f, 7f, 8f, 9f, 7f, 8f, 9f, 7f, 8f];
        dupReservoir.Add(dupData[..10], Range(1, 0, 10));
        dupReservoir.Add(dupData[10..], Range(1, 10, 16));
        Assert.True(dupReservoir.TryLocate([7f, 8f], out _, out start, out end));
        Assert.Equal(14, start);
        Assert.Equal(16, end);
        // [7, 8, 9] appears at logical 4 (head), 8 (head), and 11 (crosses physical boundary 11->0->1): newest is 11!
        Assert.True(dupReservoir.TryLocate([7f, 8f, 9f], out _, out start, out end));
        Assert.Equal(11, start);
        Assert.Equal(14, end);

        // Bit-exactness: -0.0f != +0.0f, and identical NaN bit pattern matches while distinct NaN payload does not.
        float negZero = -0.0f;
        float posZero = 0.0f;
        float nanA = BitConverter.Int32BitsToSingle(unchecked((int)0x7FC00001));
        float nanB = BitConverter.Int32BitsToSingle(unchecked((int)0x7FC00002));
        var bitReservoir = new CaptureTimelineReservoir(capacitySamples: 8);
        bitReservoir.Add([posZero, negZero, nanA, 1f], Range(1, 0, 4));
        Assert.True(bitReservoir.TryLocate([negZero], out _, out start, out end));
        Assert.Equal(1, start);
        Assert.True(bitReservoir.TryLocate([posZero], out _, out start, out end));
        Assert.Equal(0, start);
        Assert.True(bitReservoir.TryLocate([nanA], out _, out start, out end));
        Assert.Equal(2, start);
        Assert.False(bitReservoir.TryLocate([nanB], out _, out _, out _));
    }

    [Fact]
    public void CaptureTimelineReservoir_TryLocate_BenchmarkAndZeroAlloc()
    {
        // Realistic 5s @ 16kHz ring buffer wrapped around, locating a 512-sample VAD chunk 500ms behind tail and a miss.
        const int capacity = 80_000;
        const int chunkLen = 512;
        var reservoir = new CaptureTimelineReservoir(capacity);
        var rng = new Random(42);
        var stream = new float[capacity + 25_000];
        for (int i = 0; i < stream.Length; i++)
            stream[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        for (int pos = 0; pos < stream.Length; pos += 256)
        {
            int len = Math.Min(256, stream.Length - pos);
            reservoir.Add(stream.AsSpan(pos, len), Range(1, pos, pos + len));
        }

        // Chunk 8,000 samples (500ms) behind tail.
        int targetStart = stream.Length - 8_000 - chunkLen;
        float[] hitChunk = stream.AsSpan(targetStart, chunkLen).ToArray();
        // Miss chunk (triggers full scan across wrapped 80k buffer).
        float[] missChunk = new float[chunkLen];
        Array.Fill(missChunk, 99.0f);

        // Warmup.
        Assert.True(reservoir.TryLocate(hitChunk, out _, out long foundStart, out _));
        Assert.Equal(targetStart, foundStart);
        Assert.False(reservoir.TryLocate(missChunk, out _, out _, out _));

        long allocBefore = GC.GetAllocatedBytesForCurrentThread();
        long startTs = Stopwatch.GetTimestamp();
        for (int i = 0; i < 200; i++)
        {
            Assert.True(reservoir.TryLocate(hitChunk, out _, out _, out _));
            Assert.False(reservoir.TryLocate(missChunk, out _, out _, out _));
        }
        double elapsedMs = Stopwatch.GetElapsedTime(startTs).TotalMilliseconds;
        long allocAfter = GC.GetAllocatedBytesForCurrentThread() - allocBefore;

        output.WriteLine($"TryLocate (200 hit + 200 miss on 80k wrapped buffer): {elapsedMs:F3} ms, alloc={allocAfter} B");
        Assert.Equal(0, allocAfter);
    }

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
        var wakeup = new FakeWakeupService();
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

        // 1. Initial wakeup feeds 0.1 (Reset #1).
        wakeup.EmitOnNextFeed = true;
        duplex.Emit(Enumerable.Repeat(0.1f, 6400).ToArray());

        // 2. In-session wakeup triggers Reset #2 on control thread and pauses inside Reset().
        vad.AllowSecondReset.Reset();
        wakeup.EmitOnNextFeed = true;
        duplex.Emit(Enumerable.Repeat(0.2f, 6400).ToArray());
        Assert.True(vad.InsideSecondReset.Wait(TimeSpan.FromSeconds(5)));

        // 3. Live frame 0.3 arrives while Reset #2 is paused; must NOT overtake replay 0.2 and must NOT deadlock.
        duplex.Emit(Enumerable.Repeat(0.3f, 320).ToArray());
        vad.AllowSecondReset.Set();

        DateTime deadline = DateTime.UtcNow.AddSeconds(5);
        while (DateTime.UtcNow < deadline && vad.RecordedChunks.Count < 3)
            await Task.Delay(10);

        float[][] chunks = vad.RecordedChunks.ToArray();
        Assert.Equal(3, chunks.Length);
        Assert.Equal([0.1f, 0.2f, 0.3f], chunks.Select(static c => c[0]).ToArray());
        Assert.Equal([6400, 6400, 320], chunks.Select(static c => c.Length).ToArray());
        await assistant.StopAsync();
    }

    [Fact]
    public void SpeechBoundaryIngress_WakeupReplayAuthorization_ScopedToReplayThreadAndSingleSpeechStart()
    {
        using var mailbox = new ControlMailbox();
        var stateStore = new TurnStateStore();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        using var lifecycle = new AssistantLifecycle(tasks, NullLogger.Instance);
        var speakerGate = new VadSpeakerGate(speaker: null, mailbox, tasks, lifecycle, timeline: null, NullLogger.Instance);
        var ingress = new SpeechBoundaryIngress(mailbox, stateStore, new VoiceAssistantListeningOptions(), nearEnd: null, speakerGate);

        ingress.BeginWakeupReplay();
        try
        {
            // Another thread observing SpeechStarted while replay is active must NOT steal wakeup replay auth.
            var otherThread = new Thread(() => ingress.OnSpeechStarted(this, EventArgs.Empty));
            otherThread.Start();
            otherThread.Join();
            // Replay thread itself DOES receive authorization once.
            ingress.OnSpeechStarted(this, EventArgs.Empty);
            // Subsequent SpeechStarted on the same thread after consumption must NOT reuse auth.
            ingress.OnSpeechStarted(this, EventArgs.Empty);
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
        var wakeup = new FakeWakeupService();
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
                o.Conversation.ContinuousConversationEnabled = false;
                o.Listening.MinDurationMs = 0;
                o.Listening.MinRms = 0;
            })
            .Build();

        await assistant.StartAsync();

        // Initial wakeup enters active conversation and opens Turn 1 via replay speech.
        wakeup.EmitOnNextFeed = true;
        duplex.Emit(Enumerable.Repeat(0.25f, 4096).ToArray());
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
        var wakeup = new FakeWakeupService();
        using var assistant = VoiceAssistant.CreateBuilder()
            .UseAudio(duplex)
            .UseVad(vad)
            .UseAsr(new FakeAsrService())
            .UseConversation(new FakeConversationSession())
            .UseTts(new FakeTtsService())
            .AddWakeup(wakeup)
            .Build();

        await assistant.StartAsync();

        // 1. Initial wakeup (Reset #1).
        wakeup.EmitOnNextFeed = true;
        duplex.Emit(Enumerable.Repeat(0.1f, 6400).ToArray());

        // 2. First in-session wakeup + live frame 0.3 immediately after (before control completes),
        // verifying live frame arriving before Reset() is deferred and replayed strictly after 0.2.
        vad.AllowSecondReset.Reset();
        wakeup.EmitOnNextFeed = true;
        duplex.Emit(Enumerable.Repeat(0.2f, 6400).ToArray());
        duplex.Emit(Enumerable.Repeat(0.3f, 320).ToArray());
        vad.AllowSecondReset.Set();

        DateTime deadline = DateTime.UtcNow.AddSeconds(5);
        while (DateTime.UtcNow < deadline && vad.RecordedChunks.Count < 3)
            await Task.Delay(10);

        float[][] chunks = vad.RecordedChunks.ToArray();
        Assert.Equal([0.1f, 0.2f, 0.3f], chunks.Select(static c => c[0]).ToArray());
        Assert.Equal([6400, 6400, 320], chunks.Select(static c => c.Length).ToArray());
        await assistant.StopAsync();
    }

    [Fact]
    public async Task InSessionWakeup_BackToBackWhileFirstReplayInFlight_MutesStaleReplayAndNeverSplicesIntoSecondTurn()
    {
        var vad = new PausingSpeechVadService();
        var duplex = new TimelineDuplexService();
        var wakeup = new FakeWakeupService();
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
                o.Listening.MinDurationMs = 0;
                o.Listening.MinRms = 0;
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

        // 2. In-session wakeup #1 (0.2f): pauses inside Predict(0.2f) BEFORE emitting OnSpeechStarted/OnSpeaking.
        vad.PauseOnSample = 0.2f;
        vad.AllowPausedPredict.Reset();
        wakeup.EmitOnNextFeed = true;
        duplex.Emit(Enumerable.Repeat(0.2f, 4096).ToArray());
        Assert.True(vad.PausedInPredict.Wait(TimeSpan.FromSeconds(5)));

        // 3. While wakeup #1 is still in-flight on background drain, in-session wakeup #2 (0.4f) fires on control thread!
        wakeup.EmitOnNextFeed = true;
        duplex.Emit(Enumerable.Repeat(0.4f, 4096).ToArray());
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
        Assert.All(asr.FedChunks, static chunk => Assert.Equal(0.4f, chunk[0]));
        await assistant.StopAsync();
    }

    private sealed class PausingSpeechVadService : IVoiceActivityDetectService
    {
        private readonly object _gate = new();
        private bool _speaking;

        public float PauseOnSample { get; set; } = -1f;
        public ManualResetEventSlim PausedInPredict { get; } = new(false);
        public ManualResetEventSlim AllowPausedPredict { get; } = new(true);

        public event EventHandler<EventArgs>? OnSpeechStarted;
        public event EventHandler<VADEventArgs>? OnSpeaking;
        public event EventHandler<VADEventArgs>? OnSpeechEnded;
        public event EventHandler<VadProbabilityEventArgs>? OnProbability { add { } remove { } }

        public void Predict(ReadOnlySpan<float> audioData)
        {
            if (audioData.IsEmpty || MathF.Abs(audioData[0]) < 0.01f)
                return;

            float marker = audioData[0];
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
                    OnSpeechStarted?.Invoke(this, EventArgs.Empty);
                }

                OnSpeaking?.Invoke(this, new VADEventArgs(audioData.ToArray(), VADEventDataType.Chunk));
            }
        }

        public void EmitEnd(TimeSpan duration)
        {
            lock (_gate)
            {
                if (!_speaking)
                    return;
                _speaking = false;
                OnSpeechEnded?.Invoke(this, new VADEventArgs([], VADEventDataType.End, duration));
            }
        }

        public void Reset()
        {
            lock (_gate)
                _speaking = false;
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
        public int CurrentQueueSize => 0;
        public AudioServiceState State => IsRecording ? AudioServiceState.Active : AudioServiceState.Idle;
        public bool EnableAec { get; set; } = true;
        public bool EnableDnr { get; set; }
        public bool EnableHighPassFilter { get; set; }

        public event Action<ReadOnlySpan<float>>? OnDataAvailable { add { } remove { } }
        public event EventHandler<AudioErrorEventArgs>? OnError { add { } remove { } }
        public event EventHandler<AudioXrunEventArgs>? OnXrun { add { } remove { } }
        public event EventHandler? OnPlaybackCompleted { add { } remove { } }
        public event EventHandler<AudioQueueOverflowEventArgs>? OnQueueOverflow { add { } remove { } }
        public event DuplexAudioFrameHandler? OnDuplexAudioFrame { add { } remove { } }
        public event ProcessedCaptureFrameHandler? OnProcessedCaptureFrame;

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
            OnProcessedCaptureFrame?.Invoke(in frame);
        }

        public IReadOnlyList<AudioDevice> ListAudioDevices(AudioDeviceType? deviceType = null, bool enumAllDevices = false) => [];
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

    private sealed class PausingVadService : IVoiceActivityDetectService
    {
        private readonly object _gate = new();
        private int _resetCount;

        public ManualResetEventSlim InsideSecondReset { get; } = new(false);
        public ManualResetEventSlim AllowSecondReset { get; } = new(true);
        public ConcurrentQueue<float[]> RecordedChunks { get; } = new();

        public event EventHandler<EventArgs>? OnSpeechStarted { add { } remove { } }
        public event EventHandler<VADEventArgs>? OnSpeaking { add { } remove { } }
        public event EventHandler<VADEventArgs>? OnSpeechEnded { add { } remove { } }
        public event EventHandler<VadProbabilityEventArgs>? OnProbability { add { } remove { } }

        public void Predict(ReadOnlySpan<float> audioData)
        {
            lock (_gate)
                RecordedChunks.Enqueue(audioData.ToArray());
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

    private sealed class FramingSpeechVadService : IVoiceActivityDetectService
    {
        private readonly object _gate = new();
        private bool _speaking;
        private int _resetCount;

        public int ResetCount => Volatile.Read(ref _resetCount);

        public event EventHandler<EventArgs>? OnSpeechStarted;
        public event EventHandler<VADEventArgs>? OnSpeaking;
        public event EventHandler<VADEventArgs>? OnSpeechEnded;
        public event EventHandler<VadProbabilityEventArgs>? OnProbability { add { } remove { } }

        public void Predict(ReadOnlySpan<float> audioData)
        {
            const int window = 512;
            lock (_gate)
            {
                for (int offset = 0; offset + window <= audioData.Length; offset += window)
                {
                    ReadOnlySpan<float> slice = audioData.Slice(offset, window);
                    bool voiced = MathF.Abs(slice[0]) > 0.01f;
                    if (!voiced)
                        continue;

                    if (!_speaking)
                    {
                        _speaking = true;
                        OnSpeechStarted?.Invoke(this, EventArgs.Empty);
                    }

                    OnSpeaking?.Invoke(this, new VADEventArgs(slice.ToArray(), VADEventDataType.Chunk));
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
                OnSpeechEnded?.Invoke(this, new VADEventArgs([], VADEventDataType.End, duration));
            }
        }

        public void Reset()
        {
            lock (_gate)
            {
                _speaking = false;
                Interlocked.Increment(ref _resetCount);
            }
        }

        public void Dispose() { }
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
