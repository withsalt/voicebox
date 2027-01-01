using System.Runtime.CompilerServices;
using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.Playback;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Capabilities.AudioFrontend.Adapters;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Controllers;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Policies;
using VoiceBox.Assistant.Capabilities.BargeIn.Session.Controllers;
using VoiceBox.Assistant.Capabilities.Playback.Controllers;
using VoiceBox.Assistant.Capabilities.Playback.Models;
using VoiceBox.Assistant.Capabilities.Recognition.Controllers;
using VoiceBox.Assistant.Capabilities.Response.Adapters;
using VoiceBox.Assistant.Capabilities.Response.Controllers;
using VoiceBox.Assistant.Capabilities.Speaker.Contracts;
using VoiceBox.Assistant.Capabilities.Speaker.Models;
using VoiceBox.Assistant.Capabilities.Speaker.Policies;
using VoiceBox.Assistant.Capabilities.TurnBoundary.Controllers;
using VoiceBox.Assistant.Capabilities.TurnBoundary.Models;
using VoiceBox.Assistant.Capabilities.TurnBoundary.Policies;
using VoiceBox.Assistant.Capabilities.Wakeup.Models;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.CoreDomain.Context;
using VoiceBox.Assistant.CoreDomain.Contracts;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Assistant.CoreDomain.State;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Assistant.Runtime.AudioPipeline;
using VoiceBox.Assistant.Runtime.Context;
using VoiceBox.Assistant.Runtime.Control;
using VoiceBox.Assistant.Runtime.Diagnostics;
using VoiceBox.Assistant.Runtime.Events;
using VoiceBox.Assistant.Runtime.Lifecycle;
using VoiceBox.Assistant.Runtime.Users;
using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.WakeupService;
using VoiceBox.Core.Services.WakeupService.Models;
using VoiceBox.Dtd.RenderAware;
using VoiceBox.Dtd.RenderAware.Models;
using Xunit;
using static VoiceBox.Assistant.Tests.Fakes.Wave0TestHelpers;

namespace VoiceBox.Assistant.Tests;

/// <summary>
/// Full Wave 4 regression suite verifying ALL 20/20 legacy defects (BUG-01 through BUG-20) are resolved cleanly.
/// </summary>
public sealed class Wave4BugRegressionTests
{
    private static readonly float[] AliceEmbedding = FakeSpeakerService.Normalize([1f, 0f, 0f, 0f]);
    private static readonly float[] BobEmbedding = FakeSpeakerService.Normalize([0f, 1f, 0f, 0f]);

    [Fact]
    public async Task Bug01_InputGateStartsClosed_AndAudioBeforeRunningNeverReachesWakeup()
    {
        Assert.False(new InputGate().IsOpen);

        var duplex = new ControllableDuplexService();
        var wakeup = new CountingWakeupService();
        using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
            .UseAudio(duplex)
            .UseVad(new FakeVadService())
            .UseAsr(new FakeAsrService())
            .UseConversation(new FakeConversationSession())
            .UseTts(new FakeTtsService())
            .AddWakeup(wakeup)
            .Build();

        var wakeModeEntered = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        var releaseWakeMode = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        assistant.WakeModeChanged += (_, _) =>
        {
            wakeModeEntered.TrySetResult(true);
            releaseWakeMode.Task.GetAwaiter().GetResult();
        };

        try
        {
            Task startTask = assistant.StartAsync();
            await wakeModeEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));
            Assert.True(duplex.IsRecording);

            duplex.EmitIdentityAndProcessed(CreateSpeechWave(320));
            int feedCountBeforeRunning = wakeup.FeedCount;

            releaseWakeMode.TrySetResult(true);
            await startTask.WaitAsync(TimeSpan.FromSeconds(5));
            await assistant.StopAsync();

            Assert.Equal(0, feedCountBeforeRunning);
        }
        finally
        {
            releaseWakeMode.TrySetResult(true);
        }
    }

    [Fact]
    public async Task Bug02_FaultAfterStopAsync_PreservesMonotonicStoppedPhaseAndPublicState()
    {
        var stateStore = new StateStore();
        using var stopSignal = new AssistantStopSignal();
        var gate = new InputGate();
        var faultSignal = new RuntimeFaultSignal(stateStore, gate, stopSignal, NullLogger.Instance);

        Assert.True(stateStore.TryConvergeTerminal(LifecyclePhase.Stopped, out _, out _));
        Assert.Equal(AssistantState.Stopped, stateStore.Current.PublicState);

        var lateFault = new AssistantFailure("VBX-CTRL-006", "Test", "Test", "late-fault");
        Assert.True(faultSignal.TryRecord(lateFault));
        Assert.False(stateStore.TryConvergeTerminal(LifecyclePhase.Stopped, out _, out _));
        Assert.Equal(LifecyclePhase.Stopped, stateStore.Current.Phase);
        Assert.Equal(AssistantState.Stopped, stateStore.Current.PublicState);
        Assert.False(gate.IsOpen);
        Assert.Equal(lateFault, await faultSignal.FirstFaultTask.WaitAsync(TimeSpan.FromSeconds(2)));
    }

    [Fact]
    public async Task Bug03_AllowContinuousConversationSwitchFalse_InSessionWakeup_RejectsOtherUserAndKeepsFocus()
    {
        string registryDir = CreateTempDirectory("w4-bug03-wakeup");
        try
        {
            using var speaker = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
            var duplex = new ControllableDuplexService();
            await SeedUsersAsync(
                registryDir,
                speaker,
                duplex,
                [
                    (new AssistantUserProfile("alice", "Alice"), AliceEmbedding),
                    (new AssistantUserProfile("bob", "Bob"), BobEmbedding),
                ]);

            var vad = new FakeVadService();
            var wakeup = new RelativeSampleWakeupService { Keyword = "你好小智" };
            var factory = new FakeConversationSessionFactory(_ => new FakeConversationSession { ReplyChunks = ["好的。"] });

            using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
                .UseAudio(duplex)
                .UseVad(vad)
                .UseAsr(new FakeAsrService())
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
                    o.Wakeup.IdleTimeout = TimeSpan.FromMinutes(2);
                    o.Users.AllowContinuousConversationSwitch = false;
                })
                .Build();

            var aliceWakeup = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            var bobRejected = new TaskCompletionSource<SpeakerRejectedEventArgs>(TaskCreationOptions.RunContinuationsAsynchronously);
            var aliceReplied = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            int bobWakeupCount = 0;

            assistant.WakeupDetected += (_, e) =>
            {
                if (e.User.UserId == "alice")
                    aliceWakeup.TrySetResult(true);
                else if (e.User.UserId == "bob")
                    Interlocked.Increment(ref bobWakeupCount);
            };
            assistant.SpeakerRejected += (_, e) => bobRejected.TrySetResult(e);
            assistant.ResponsePlayed += (_, e) =>
            {
                if (e.User.UserId == "alice")
                    aliceReplied.TrySetResult(true);
            };

            await assistant.StartAsync();

            speaker.SetCaptureEmbedding(AliceEmbedding);
            wakeup.EmitOnNextFeed = true;
            duplex.EmitIdentityAndProcessed(CreateSpeechWave(14400));
            _ = await PumpUntilAsync(aliceWakeup.Task, () => duplex.EmitIdentityAndProcessed(CreateSpeechWave(3200)), TimeSpan.FromSeconds(5));
            duplex.EmitIdentityAndProcessed(new float[8000]);
            await aliceReplied.Task.WaitAsync(TimeSpan.FromSeconds(5));
            await WaitUntilAsync(() => assistant.State == AssistantState.Idle, TimeSpan.FromSeconds(5));

            speaker.SetCaptureEmbedding(BobEmbedding);
            wakeup.EmitOnNextFeed = true;
            duplex.EmitIdentityAndProcessed(CreateSpeechWave(14400));
            SpeakerRejectedEventArgs rejected = await PumpUntilAsync(
                bobRejected.Task,
                () => duplex.EmitIdentityAndProcessed(CreateSpeechWave(3200)),
                TimeSpan.FromSeconds(5));

            string? activeUserAfterBobWakeup = assistant.ActiveUser?.UserId;
            await assistant.StopAsync();

            Assert.Equal(SpeakerRejectionStage.Wakeup, rejected.Stage);
            Assert.Equal(0, Volatile.Read(ref bobWakeupCount));
            Assert.Equal("alice", activeUserAfterBobWakeup);
        }
        finally
        {
            DeleteDirectorySafe(registryDir);
        }
    }

    [Fact]
    public async Task Bug03_AllowContinuousConversationSwitchFalse_PlaybackBargeIn_RejectsOtherUserAndPreservesPlayback()
    {
        string registryDir = CreateTempDirectory("w4-bug03-bargein");
        try
        {
            using var speaker = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
            var duplex = new ControllableDuplexService();
            await SeedUsersAsync(
                registryDir,
                speaker,
                duplex,
                [
                    (new AssistantUserProfile("alice", "Alice"), AliceEmbedding),
                    (new AssistantUserProfile("bob", "Bob"), BobEmbedding),
                ]);

            var vad = new FakeVadService();
            var asr = new FakeAsrService { ResultText = "讲故事" };
            var wakeup = new FakeWakeupService { Keyword = "你好小智" };
            var tts = new ControllableTtsService { HoldPlayback = false };
            var detector = new ScriptedPlaybackBargeInDetector { EmitSpeakerQuality = true };
            var factory = new FakeConversationSessionFactory(_ => new FakeConversationSession { ReplyChunks = ["从前有座山很长的故事。"] });
            var probe = new VoiceAssistantBenchmarkProbe();

            using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
                .UseAudio(duplex)
                .UseVad(vad)
                .UseAsr(asr)
                .UseConversation(factory)
                .UseTts(tts)
                .AddWakeup(wakeup)
                .AddSpeakerVerification(speaker, s =>
                {
                    s.RegistryDirectory = registryDir;
                    s.Thresholds = new(1.60f);
                    s.MinSpeechDuration = TimeSpan.FromMilliseconds(400);
                })
                .AddBargeIn(new FakeDelayEstimatorFactory(), b =>
                {
                    b.StartupGuard = TimeSpan.Zero;
                    b.MinDuration = TimeSpan.FromMilliseconds(180);
                })
                .UseOptions(o =>
                {
                    o.PlaybackPreRoll = TimeSpan.Zero;
                    o.PlaybackTailBuffer = TimeSpan.Zero;
                    o.ListeningMinDuration = TimeSpan.Zero;
                    o.ListeningMinRms = 0f;
                    o.Wakeup.EnableContinuousConversation = true;
                    o.Wakeup.IdleTimeout = TimeSpan.FromMinutes(2);
                    o.Users.AllowContinuousConversationSwitch = false;
                })
                .BuildForBenchmark(TimeProvider.System, probe, playbackBargeInDetectorFactory: new FixedBargeInDetectorFactory(detector));

            var aliceWakeup = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            var aliceWakeupReply = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            var aliceStorySpeaking = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            var bobRejected = new TaskCompletionSource<SpeakerRejectedEventArgs>(TaskCreationOptions.RunContinuationsAsynchronously);
            int storyTurnStarted = 0;
            int acceptedCount = 0;

            assistant.WakeupDetected += (_, _) => aliceWakeup.TrySetResult(true);
            assistant.ResponsePlayed += (_, _) => aliceWakeupReply.TrySetResult(true);
            assistant.StateChanged += (_, e) =>
            {
                if (Volatile.Read(ref storyTurnStarted) == 1 && e.To == AssistantState.Speaking)
                    aliceStorySpeaking.TrySetResult(true);
            };
            assistant.SpeakerRejected += (_, e) => bobRejected.TrySetResult(e);
            assistant.BargeInStateChanged += (_, e) =>
            {
                if (e.Stage == BargeInStage.Accepted)
                    Interlocked.Increment(ref acceptedCount);
            };

            try
            {
                await assistant.StartAsync();

                speaker.SetCaptureEmbedding(AliceEmbedding);
                wakeup.EmitOnNextFeed = true;
                duplex.EmitIdentityAndProcessed(CreateSpeechWave(14400));
                _ = await PumpUntilAsync(aliceWakeup.Task, () => duplex.EmitIdentityAndProcessed(CreateSpeechWave(3200)), TimeSpan.FromSeconds(5));
                duplex.EmitIdentityAndProcessed(new float[8000]);
                await aliceWakeupReply.Task.WaitAsync(TimeSpan.FromSeconds(5));
                await WaitUntilAsync(() => assistant.State == AssistantState.Idle, TimeSpan.FromSeconds(5));

                Interlocked.Exchange(ref storyTurnStarted, 1);
                tts.HoldPlayback = true;
                duplex.HoldPlaying = true;
                EmitDuplexUtterance(duplex, vad, CreateSpeechWave(14400));
                await aliceStorySpeaking.Task.WaitAsync(TimeSpan.FromSeconds(5));
                await tts.PlaybackEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));

                speaker.SetCaptureEmbedding(BobEmbedding);
                detector.TriggerInterrupt = true;
                float[] render = CreateSpeechWave(3200, 0.1f);
                SpeakerRejectedEventArgs rejected = await PumpUntilAsync(
                    bobRejected.Task,
                    () => duplex.EmitDuplexAndProcessed(CreateSpeechWave(3200), render),
                    TimeSpan.FromSeconds(5));

                string? activeUserAfterBargeIn = assistant.ActiveUser?.UserId;
                AssistantState stateAfterReject = assistant.State;
                int clearCountAfterReject = duplex.ClearQueueCount;

                tts.HoldPlayback = false;
                duplex.HoldPlaying = false;
                await assistant.StopAsync();

                Assert.Equal(SpeakerRejectionStage.BargeIn, rejected.Stage);
                Assert.Equal(0, Volatile.Read(ref acceptedCount));
                Assert.Equal("alice", activeUserAfterBargeIn);
                Assert.Equal(AssistantState.Speaking, stateAfterReject);
                Assert.Equal(0, clearCountAfterReject);
            }
            finally
            {
                tts.HoldPlayback = false;
                duplex.HoldPlaying = false;
            }
        }
        finally
        {
            DeleteDirectorySafe(registryDir);
        }
    }

    [Fact]
    public async Task Bug04_StaleResponseTextDeltaAfterTurnPreemption_IsDroppedByTurnFenceAndOperationFence()
    {
        var duplex = new ControllableDuplexService();
        var vad = new FakeVadService();
        var asr = new FakeAsrService { ResultText = "问题一" };
        var tts = new ControllableTtsService { HoldPlayback = true };
        var detector = new ScriptedPlaybackBargeInDetector { EmitSpeakerQuality = false };
        var conversation = new StaleDeltaConversationSession();
        var probe = new VoiceAssistantBenchmarkProbe();

        using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
            .UseAudio(duplex)
            .UseVad(vad)
            .UseAsr(asr)
            .UseConversation(conversation)
            .UseTts(tts)
            .AddBargeIn(new FakeDelayEstimatorFactory(), b =>
            {
                b.StartupGuard = TimeSpan.Zero;
                b.MinDuration = TimeSpan.FromMilliseconds(180);
            })
            .UseOptions(o =>
            {
                o.MinSentenceChars = 1;
                o.PlaybackPreRoll = TimeSpan.Zero;
                o.PlaybackTailBuffer = TimeSpan.Zero;
                o.ListeningMinDuration = TimeSpan.Zero;
                o.ListeningMinRms = 0f;
            })
            .BuildForBenchmark(TimeProvider.System, probe, playbackBargeInDetectorFactory: new FixedBargeInDetectorFactory(detector));

        var speakingTcs = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        var bargeInAccepted = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        int bargeInDone = 0;
        int staleDeltaLeaked = 0;

        assistant.StateChanged += (_, e) =>
        {
            if (e.To == AssistantState.Speaking)
                speakingTcs.TrySetResult(true);
        };
        assistant.BargeInStateChanged += (_, e) =>
        {
            if (e.Stage == BargeInStage.Accepted)
            {
                Interlocked.Exchange(ref bargeInDone, 1);
                bargeInAccepted.TrySetResult(true);
            }
        };
        assistant.ResponseTextDelta += (_, e) =>
        {
            if (Volatile.Read(ref bargeInDone) == 1 && e.Text == "过期尾句。")
                Interlocked.Increment(ref staleDeltaLeaked);
        };

        try
        {
            await assistant.StartAsync();

            duplex.HoldPlaying = true;
            EmitDuplexUtterance(duplex, vad, CreateSpeechWave(3200));
            await speakingTcs.Task.WaitAsync(TimeSpan.FromSeconds(5));
            await tts.PlaybackEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));
            await conversation.PausedAtGate.Task.WaitAsync(TimeSpan.FromSeconds(5));

            detector.TriggerInterrupt = true;
            duplex.EmitDuplexAndProcessed(CreateSpeechWave(3200), CreateSpeechWave(3200, 0.1f));
            await bargeInAccepted.Task.WaitAsync(TimeSpan.FromSeconds(5));

            conversation.ReleaseStaleDelta();
            await conversation.StaleDeltaYielded.Task.WaitAsync(TimeSpan.FromSeconds(5));

            tts.HoldPlayback = false;
            duplex.HoldPlaying = false;
            await assistant.StopAsync();

            Assert.Equal(0, Volatile.Read(ref staleDeltaLeaked));
        }
        finally
        {
            conversation.ReleaseStaleDelta();
            tts.HoldPlayback = false;
            duplex.HoldPlaying = false;
        }
    }

    [Fact]
    public void Bug05_UserSlotLease_IdempotentClassDoubleDispose_InvokesReleaseExactlyOnce()
    {
        var owner = new CountingLeaseOwner();
        var adapter = new ConversationResponseAdapter(new FakeConversationSession(), SampleRate, 1);
        var identity = new AssistantUserIdentity("alice", "Alice", null, true);
        var lease = new UserSlotLease(owner, adapter, identity, new ConversationUser("alice", "Alice", null, true), ttsOptions: null);
        UserSlotLease sameRef = lease;

        lease.Dispose();
        sameRef.Dispose();

        Assert.Equal(1, owner.ReleaseCount);
        Assert.False(typeof(UserSlotLease).IsValueType);
    }

    [Fact]
    public async Task Bug06_HostEnqueueSpeechDuringRecognizing_EmitsCaptureInterruptedAndReturnsToIdle()
    {
        var record = new FakeAudioRecordService();
        var play = new FakeAudioPlayService { AutoCompletePlayback = false };
        var vad = new FakeVadService { WriteAudioToPipeline = samples => record.EmitData(samples) };
        var asr = new FakeAsrService();

        using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
            .UseAudio(record, play)
            .UseVad(vad)
            .UseAsr(asr)
            .UseConversation(new FakeConversationSession())
            .UseTts(new FakeTtsService())
            .UseOptions(o =>
            {
                o.ListeningMinDuration = TimeSpan.Zero;
                o.ListeningMinRms = 0f;
                o.PlaybackPreRoll = TimeSpan.Zero;
                o.PlaybackTailBuffer = TimeSpan.Zero;
                o.BargeIn.StartupGuard = TimeSpan.Zero;
            })
            .Build();

        var enteredRecognizing = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        var returnedIdle = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        assistant.StateChanged += (_, e) =>
        {
            if (e.To == AssistantState.Recognizing)
                enteredRecognizing.TrySetResult(true);
            if (enteredRecognizing.Task.IsCompleted && e.To == AssistantState.Idle)
                returnedIdle.TrySetResult(true);
        };

        await assistant.StartAsync();

        vad.EmitSpeechStarted();
        vad.EmitSpeaking(CreateSpeechWave(3200));
        await enteredRecognizing.Task.WaitAsync(TimeSpan.FromSeconds(5));

        SpeechPlaybackHandle handle = await assistant.EnqueueSpeechAsync("系统通知。");
        await WaitUntilAsync(() => play.EnqueuedSamples > 0, TimeSpan.FromSeconds(5));
        record.EmitData(CreateSpeechWave(320));
        await returnedIdle.Task.WaitAsync(TimeSpan.FromSeconds(5));
        play.CompletePlayback();
        await handle.Completion.WaitAsync(TimeSpan.FromSeconds(5));

        AssistantState stateAfterHostSpeech = assistant.State;
        await assistant.StopAsync();

        Assert.True(vad.ResetCount > 0);
        Assert.Equal(AssistantState.Idle, stateAfterHostSpeech);
    }

    [Fact]
    public async Task Bug06_HostEnqueueSpeechDuringClosingAsrRecognizing_AbortsTurnAndCancelsAsrFinishViaTurnContext()
    {
        var record = new FakeAudioRecordService();
        var play = new FakeAudioPlayService { AutoCompletePlayback = false };
        var vad = new FakeVadService { WriteAudioToPipeline = samples => record.EmitData(samples) };
        var finishEntered = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        var finishGate = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        var asr = new FakeAsrService { FinishSessionEntered = finishEntered, FinishSessionGate = finishGate };

        using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
            .UseAudio(record, play)
            .UseVad(vad)
            .UseAsr(asr)
            .UseConversation(new FakeConversationSession())
            .UseTts(new FakeTtsService())
            .UseOptions(o =>
            {
                o.ListeningMinDuration = TimeSpan.Zero;
                o.ListeningMinRms = 0f;
                o.PlaybackPreRoll = TimeSpan.Zero;
                o.PlaybackTailBuffer = TimeSpan.Zero;
                o.BargeIn.StartupGuard = TimeSpan.Zero;
            })
            .Build();

        var enteredRecognizing = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        var returnedIdle = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        assistant.StateChanged += (_, e) =>
        {
            if (e.To == AssistantState.Recognizing)
                enteredRecognizing.TrySetResult(true);
            if (enteredRecognizing.Task.IsCompleted && e.To == AssistantState.Idle)
                returnedIdle.TrySetResult(true);
        };

        await assistant.StartAsync();

        // Enter Recognizing, then emit SpeechEnded so InputGate closes and ASR enters FinishSessionAsync (closing session!).
        vad.EmitSpeechStarted();
        vad.EmitSpeaking(CreateSpeechWave(3200));
        await enteredRecognizing.Task.WaitAsync(TimeSpan.FromSeconds(5));
        vad.EmitSpeechEnded(TimeSpan.FromMilliseconds(200));
        await finishEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));

        // Unowned host playback while InputGate is closed & ASR session is closing MUST still interrupt capture and return to Idle!
        SpeechPlaybackHandle handle = await assistant.EnqueueSpeechAsync("收尾阶段播报。");
        await WaitUntilAsync(() => play.EnqueuedSamples > 0, TimeSpan.FromSeconds(5));
        record.EmitData(CreateSpeechWave(320));
        await returnedIdle.Task.WaitAsync(TimeSpan.FromSeconds(5));

        play.CompletePlayback();
        await handle.Completion.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.Equal(AssistantState.Idle, assistant.State);
        Assert.Equal(0, asr.FinishCount);
        await assistant.StopAsync();
    }

    [Fact]
    public async Task Bug04_AssistantEventDispatcher_NonPositiveTurnId_ThrowsArgumentOutOfRange()
    {
        var state = new StateStore();
        await using var dispatcher = new AssistantEventDispatcher(new object(), state, NullLogger.Instance, startWorker: false);
        var speaking = new UserSpeakingEventArgs { Text = "hi", User = AssistantUserIdentity.Default };
        var delta = new ResponseTextDeltaEventArgs { Text = "hello", IsThinking = false, User = AssistantUserIdentity.Default };

        Assert.Throws<ArgumentOutOfRangeException>(() => dispatcher.PublishUserSpeaking(speaking, turnId: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => dispatcher.PublishUserSpeaking(speaking, turnId: -1));
        Assert.Throws<ArgumentOutOfRangeException>(() => dispatcher.PublishResponseTextDelta(delta, turnId: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => dispatcher.PublishResponseTextDelta(delta, turnId: -5));
    }

    [Fact]
    public async Task Bug12_VoiceAssistantBuilder_FailedBuildAndConcurrentBuild_EnforceAtomicOneShotGuard()
    {
        // 1. Failed Build() still claims builder so subsequent Build() / mutation throws already-built AssistantException.
        VoiceAssistantBuilder incomplete = VoiceAssistant.CreateBuilder();
        Assert.Contains("AudioCapture and AudioPlayback", Assert.Throws<AssistantException>(() => incomplete.Build()).Message, StringComparison.Ordinal);
        Assert.Contains("already been built", Assert.Throws<AssistantException>(() => incomplete.Build()).Message, StringComparison.Ordinal);
        Assert.Contains(
            "already been built",
            Assert.Throws<AssistantException>(() => incomplete.AddWakeup(new FakeWakeupService())).Message,
            StringComparison.Ordinal);

        // 2. Concurrent Build() across 8 threads allows strictly 1 winner and rejects the other 7 with already-built AssistantException.
        VoiceAssistantBuilder racing = VoiceAssistant.CreateBuilder()
            .UseAudio(new FakeAudioRecordService(), new FakeAudioPlayService())
            .UseVad(new FakeVadService())
            .UseAsr(new FakeAsrService())
            .UseConversation(new FakeConversationSession())
            .UseTts(new FakeTtsService());

        using var barrier = new Barrier(8);
        int wins = 0;
        int rejected = 0;
        VoiceAssistant? built = null;
        Task[] tasks = Enumerable.Range(0, 8).Select(_ => Task.Run(() =>
        {
            barrier.SignalAndWait();
            try
            {
                VoiceAssistant a = racing.Build();
                Interlocked.Increment(ref wins);
                Volatile.Write(ref built, a);
            }
            catch (AssistantException ex) when (ex.Message.Contains("already been built", StringComparison.Ordinal))
            {
                Interlocked.Increment(ref rejected);
            }
        })).ToArray();

        await Task.WhenAll(tasks).WaitAsync(TimeSpan.FromSeconds(5));
        built?.Dispose();
        Assert.Equal(1, wins);
        Assert.Equal(7, rejected);
    }

    [Fact]
    public void Bug07_RenderAwareDetector_PostAecOnlyDiscontinuity_ResetsGracefullyWithoutThrowing()
    {
        using var detector = new RenderAwarePlaybackBargeInDetector(
            new VoiceAssistantBargeInOptions(),
            new FixedDtdService(),
            TimeProvider.System,
            delayEstimator: null);
        float[] frameAudio = CreateSpeechWave(320, 0.2f);
        float[] renderAudio = CreateSpeechWave(320, 0.1f);

        var range1 = new CaptureRange(1, 1, 1, 0, 320, 1000);
        var timeline1 = new DuplexCaptureTimeline(
            CaptureSignalTimeline.FromWholeBuffer(range1, 320),
            CaptureSignalTimeline.FromWholeBuffer(range1, 320),
            CaptureSignalTimeline.FromWholeBuffer(range1, 320));
        var frame1 = new DuplexAudioFrame(
            1,
            1000,
            SampleRate,
            1,
            320,
            true,
            renderAudio,
            frameAudio,
            frameAudio,
            frameAudio,
            StreamEpoch: 1,
            StartSample: 0,
            HasDiscontinuity: false,
            Timeline: timeline1);
        _ = detector.Push(in frame1, primaryAecDelay: null, decisionEnabled: true, echoLearningEnabled: true);

        var range2 = new CaptureRange(1, 2, 2, 320, 640, 2000);
        var jumpedAfterAec = new CaptureRange(1, 2, 2, 960, 1280, 2000);
        var timeline2 = new DuplexCaptureTimeline(
            CaptureSignalTimeline.FromWholeBuffer(range2, 320),
            CaptureSignalTimeline.FromWholeBuffer(range2, 320),
            CaptureSignalTimeline.FromWholeBuffer(jumpedAfterAec, 320));
        var frame2 = new DuplexAudioFrame(
            2,
            2000,
            SampleRate,
            1,
            320,
            true,
            renderAudio,
            frameAudio,
            frameAudio,
            frameAudio,
            StreamEpoch: 1,
            StartSample: 320,
            HasDiscontinuity: false,
            Timeline: timeline2);

        _ = detector.Push(in frame2, primaryAecDelay: null, decisionEnabled: true, echoLearningEnabled: true);
        _ = detector.Push(in frame2, primaryAecDelay: null, decisionEnabled: true, echoLearningEnabled: true);
    }

    [Fact]
    public async Task Bug08_ControlLoop_StopAsyncWithoutDispose_ExitsOsThreadCleanly()
    {
        using var channel = new ControlChannel();
        using var loop = new ControlLoop(channel, new NoOpControlMessageHandler());

        await loop.StartAsync(CancellationToken.None);
        Assert.True(loop.IsStarted);
        Assert.False(loop.LoopTask.IsCompleted);

        await loop.StopAsync();

        Assert.True(loop.LoopTask.IsCompleted);
    }

    [Fact]
    public async Task Bug10_SplitAudioFrontend_StopAndRestart_IgnoresStoppedFramesAndIncrementsEpoch()
    {
        var record = new FakeAudioRecordService();
        var play = new FakeAudioPlayService();
        using var frontend = new SplitAssistantAudioFrontend(record, play, TimeProvider.System);

        var observed = new List<(long Epoch, long StartSample)>();
        frontend.OnProcessedCaptureFrame += (in ProcessedCaptureHeader header, ReadOnlySpan<float> _) =>
            observed.Add((header.SourceRange.StreamEpoch, header.SourceRange.StartSample));

        await frontend.StartAsync();
        record.EmitData(CreateSpeechWave(320));
        await frontend.StopAsync();

        record.EmitData(CreateSpeechWave(320));

        await frontend.StartAsync();
        record.EmitData(CreateSpeechWave(320));
        await frontend.StopAsync();

        Assert.Equal(2, observed.Count);
        Assert.Equal((1L, 0L), observed[0]);
        Assert.Equal((2L, 0L), observed[1]);
    }

    [Fact]
    public async Task Bug11_EventDispatcher_FaultedWorker_StillDeliversTerminalStoppedStateChanged()
    {
        var stateStore = new StateStore();
        bool stoppedDelivered = false;
        await using var dispatcher = new AssistantEventDispatcher(new object(), stateStore, NullLogger.Instance, startWorker: true);
        dispatcher.StateChanged += (_, e) =>
        {
            if (e.To == AssistantState.Stopped)
                stoppedDelivered = true;
        };

        dispatcher.ReportFault(new InvalidOperationException("simulated-dispatcher-fault"));
        Assert.True(dispatcher.IsFaulted);

        dispatcher.PublishTerminalStopped(AssistantState.Idle);
        await dispatcher.DrainAsync();

        Assert.True(stoppedDelivered);
    }

    [Fact]
    public void Bug12_VoiceAssistantBuilder_AfterBuild_RejectsSecondBuildBenchmarkBuildAndMutations()
    {
        VoiceAssistantBuilder builder = VoiceAssistant.CreateBuilder()
            .UseAudio(new FakeAudioRecordService(), new FakeAudioPlayService())
            .UseVad(new FakeVadService())
            .UseAsr(new FakeAsrService())
            .UseConversation(new FakeConversationSession())
            .UseTts(new FakeTtsService());

        using VoiceAssistant first = builder.Build();
        Assert.NotNull(first);
        Assert.Contains("already been built", Assert.Throws<AssistantException>(() => builder.Build()).Message, StringComparison.Ordinal);
        var benchProbe = new VoiceAssistantBenchmarkProbe();
        Assert.Contains(
            "already been built",
            Assert.Throws<AssistantException>(() => builder.BuildForBenchmark(TimeProvider.System, benchProbe)).Message,
            StringComparison.Ordinal);
        AssistantException useOptsEx = Assert.Throws<AssistantException>(() => builder.UseOptions(o => o.ListeningMinDuration = TimeSpan.FromMilliseconds(50)));
        Assert.Contains("already been built", useOptsEx.Message, StringComparison.Ordinal);
        Assert.Contains(
            "already been built",
            Assert.Throws<AssistantException>(() => builder.AddWakeup(new FakeWakeupService())).Message,
            StringComparison.Ordinal);
    }

    [Fact]
    public async Task Bug13_WakeMode_BeforeStartAndAfterStop_IsDisabled()
    {
        var record = new FakeAudioRecordService();
        var play = new FakeAudioPlayService();
        var vad = new FakeVadService { WriteAudioToPipeline = samples => record.EmitData(samples) };
        var wakeup = new FakeWakeupService { Keyword = "你好小智" };

        using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
            .UseAudio(record, play)
            .UseVad(vad)
            .UseAsr(new FakeAsrService())
            .UseConversation(new FakeConversationSession { ReplyChunks = ["我在。"] })
            .UseTts(new FakeTtsService())
            .AddWakeup(wakeup)
            .UseOptions(o => o.Wakeup.EnableContinuousConversation = true)
            .Build();

        AssistantWakeMode beforeStart = assistant.WakeMode;
        var enteredContinuous = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        assistant.WakeModeChanged += (_, e) =>
        {
            if (e.To == AssistantWakeMode.ContinuousConversation)
                enteredContinuous.TrySetResult(true);
        };

        await assistant.StartAsync();
        wakeup.EmitOnNextFeed = true;
        record.EmitData(CreateSpeechWave(6400));
        await enteredContinuous.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await assistant.StopAsync();

        AssistantWakeMode afterStop = assistant.WakeMode;

        Assert.Equal(AssistantWakeMode.Disabled, beforeStart);
        Assert.Equal(AssistantWakeMode.Disabled, afterStop);
    }

    [Fact]
    public void Bug14_VadIngressBridge_ResetForVadReset_AdvancesAdmissionEpochAtomicallyAndHasNoPendingProjection()
    {
        using var control = new ControlChannel();
        var stateStore = new StateStore();
        using var stopSignal = new AssistantStopSignal();
        var runtime = TestContextFactory.CreateRuntimeContext(state: stateStore, control: control, stopSignal: stopSignal);
        var speakerGate = new VadSpeakerGate(runtime, session: null, singleTalkEffective: false, NullLogger.Instance);
        var bridge = new VadIngressBridge(control, stateStore, nearEnd: null, speakerGate);

        Assert.Null(typeof(VadIngressBridge).GetProperty("HasPendingListeningProjection"));
        long epochBefore = bridge.AdmissionEpoch;
        var seg = new AudioSegment(1, 0, 320);
        bridge.OnSpeechStarted(this, new Core.Services.VadService.Models.VadSpeechEventArgs(
            Core.Services.VadService.Models.VadSpeechEventKind.SpeechStarted,
            seg,
            seg,
            TimeSpan.Zero));
        Assert.True(bridge.IsInSpeech);

        bridge.ResetForVadReset();

        Assert.False(bridge.IsInSpeech);
        Assert.True(bridge.AdmissionEpoch > epochBefore);
    }

    [Fact]
    public async Task Bug16_StopAsync_MultiUserVoiceprintMode_ClearsActiveUserToNull()
    {
        string registryDir = CreateTempDirectory("w4-bug16-stop-activeuser");
        try
        {
            using var speaker = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
            var duplex = new ControllableDuplexService();
            await SeedUsersAsync(registryDir, speaker, duplex, [(new AssistantUserProfile("alice", "Alice"), AliceEmbedding)]);

            var vad = new FakeVadService();
            var wakeup = new FakeWakeupService { Keyword = "你好小智" };
            var factory = new FakeConversationSessionFactory(_ => new FakeConversationSession { ReplyChunks = ["我在。"] });

            using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
                .UseAudio(duplex)
                .UseVad(vad)
                .UseAsr(new FakeAsrService())
                .UseConversation(factory)
                .UseTts(new FakeTtsService())
                .AddWakeup(wakeup)
                .AddSpeakerVerification(speaker, s =>
                {
                    s.RegistryDirectory = registryDir;
                    s.Thresholds = new(1.60f);
                    s.MinSpeechDuration = TimeSpan.FromMilliseconds(400);
                })
                .UseOptions(o => o.Wakeup.EnableContinuousConversation = true)
                .Build();

            Assert.Null(assistant.ActiveUser);

            var aliceWakeup = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            assistant.WakeupDetected += (_, e) =>
            {
                if (e.User.UserId == "alice")
                    aliceWakeup.TrySetResult(true);
            };

            await assistant.StartAsync();
            speaker.SetCaptureEmbedding(AliceEmbedding);
            wakeup.EmitOnNextFeed = true;
            duplex.EmitIdentityAndProcessed(CreateSpeechWave(14400));
            _ = await PumpUntilAsync(aliceWakeup.Task, () => duplex.EmitIdentityAndProcessed(CreateSpeechWave(3200)), TimeSpan.FromSeconds(5));
            Assert.Equal("alice", assistant.ActiveUser?.UserId);

            await assistant.StopAsync();

            Assert.Null(assistant.ActiveUser);
        }
        finally
        {
            DeleteDirectorySafe(registryDir);
        }
    }

    [Fact]
    public async Task Bug17_StartAsyncWithCanceledToken_ConvergesStoppedAndDeliversStateChanged()
    {
        using var harness = new TestAssistantHarness();
        AssistantStateChangedEventArgs? stoppedArgs = null;
        harness.Assistant.StateChanged += (_, e) =>
        {
            if (e.To == AssistantState.Stopped)
                stoppedArgs = e;
        };

        using var cts = new CancellationTokenSource();
        cts.Cancel();

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => harness.Assistant.StartAsync(cts.Token));

        Assert.Equal(AssistantState.Stopped, harness.Assistant.State);
        Assert.NotNull(stoppedArgs);
        Assert.Equal(AssistantState.Idle, stoppedArgs!.From);
        Assert.Equal(AssistantState.Stopped, stoppedArgs.To);
    }

    [Fact]
    public async Task Bug18_AudioFrameRouter_AndRenderReferenceRouter_IsolateThrowingIdentityAndSpeakerQualitySinks()
    {
        // Part 1: Throwing IIdentityCaptureSink must NOT block RenderReferenceRouter on the same duplex frame.
        var audioBuffer = new AudioBuffer(16000);
        var stateStore = new StateStore();
        Assert.True(stateStore.TryAdvancePhase(LifecyclePhase.Starting, out _, out _));
        Assert.True(stateStore.TryAdvancePhase(LifecyclePhase.Running, out _, out AssistantSnapshot running));
        TurnState speaking = TurnState.Initial with { ConversationState = AssistantState.Speaking, TurnId = 1 };
        Assert.True(stateStore.TryCommitTurnState(running.TurnVersion, speaking, out _, out _));
        using var control = new ControlChannel();
        using var stopSignal = new AssistantStopSignal();
        var gate = new InputGate();
        gate.Open();
        var faultsSignal = new RuntimeFaultSignal(stateStore, gate, stopSignal, NullLogger.Instance);
        var assistantContext = new AssistantContext(
            new PcmFormat(16000, 1),
            TimeProvider.System,
            NullLoggerFactory.Instance,
            new NoOpRuntimeTaskTracker(),
            stopSignal);
        var runtimeContext = new RuntimeContext(assistantContext, stateStore, audioBuffer, gate, faultsSignal, control);
        var startupGuard = new PlaybackStartupGuard(TimeProvider.System);
        var vad = new FakeVadService();
        var speakerGate = new VadSpeakerGate(runtimeContext, session: null, singleTalkEffective: false, NullLogger.Instance);
        var ingress = new VadIngressBridge(control, stateStore, nearEnd: null, speakerGate);
        var candidates = new SpeechCandidateGate(
            new SpeechCandidateAccumulator(audioBuffer.Processed, 180, 0.03f, 16000, 1),
            new BargeInConfirmationSettings(180, 0.03f),
            listeningGate: null);
        var conversationView = new ActiveNearEndConversationView(stateStore, candidates);
        var captureRouter = new CaptureConversationRouter(
            runtimeContext,
            vad,
            wakeup: null,
            conversationView,
            startupGuard,
            ingress,
            nearEnd: null,
            NullLogger.Instance);

        var record = new FakeAudioRecordService();
        var play = new FakeAudioPlayService { AutoCompletePlayback = false };
        using var frontend = new SplitAssistantAudioFrontend(record, play, TimeProvider.System);
        var playbackConfig = PlaybackConfig.Create(new PcmFormat(16000, 1), minSentenceChars: 1);
        using var playback = new PlaybackCoordinator(
            assistantContext,
            playbackConfig,
            new FakeTtsService(),
            frontend.Output,
            startupGuard,
            new RecordingPlaybackObserver(),
            logger: NullLogger.Instance);
        await playback.StartAsync(CancellationToken.None);
        SpeechPlaybackHandle playHandle = await playback.EnqueueAsync(1, EmitHoldAsync(), CancellationToken.None);
        await WaitUntilAsync(() => playback.IsPlaybackActive, TimeSpan.FromSeconds(5));

        var detector = new ScriptedPlaybackBargeInDetector { EmitSpeakerQuality = true, TriggerInterrupt = true };
        var bargeInObserver = new RecordingBargeInSessionObserver();
        var nearEnd = BargeInSessionCoordinator.Create(
            new VoiceAssistantBargeInOptions { StartupGuard = TimeSpan.Zero, MinDuration = TimeSpan.FromMilliseconds(180) },
            assistantContext,
            audioBuffer.Processed,
            conversationView,
            detector,
            bargeInObserver,
            new NoOpNearEndRecognitionFeed(),
            playback,
            logger: NullLogger.Instance);
        var aecMetrics = new AecMetricsSampler(source: null, NullLogger.Instance, TimeProvider.System);
        var throwingQualitySpeaker = new ThrowingQualitySpeakerVerifier();
        var renderRouter = new RenderReferenceRouter(
            runtimeContext,
            detector,
            aecMetrics,
            startupGuard,
            conversationView,
            nearEnd,
            playback,
            throwingQualitySpeaker,
            benchmarkProbe: null,
            NullLogger.Instance);

        var descriptor = IdentityCaptureDescriptor.Create(SampleRate, 1, SampleFormat.Float32, false, false, null);
        var router = new AudioFrameRouter(
            audioBuffer,
            captureRouter,
            NullLogger.Instance,
            renderReference: [renderRouter],
            identitySinks: [new ThrowingIdentitySink()],
            identityFrames: new IdentityCaptureFrameFactory(descriptor));

        float[] audio = CreateSpeechWave(320, 0.2f);
        var frame = new DuplexAudioFrame(1, 1000, SampleRate, 1, 320, true, audio, audio, audio, audio, StreamEpoch: 1, StartSample: 0);

        router.RouteDuplexFrame(in frame);

        Assert.Equal(1, detector.PushCount);
        Assert.Equal(1, throwingQualitySpeaker.QualityCalls);
        Assert.Null(nearEnd.FatalDetectorFault);
        Assert.Empty(bargeInObserver.Faults);

        playback.StopOwnedPlayback(1);
        try { await playHandle.Completion; } catch (OperationCanceledException) { }
        await playback.StopAsync();
    }

    [Fact]
    public async Task Bug19_PlaybackStartupGuard_ControlLoopTransportStartedAfterExpiry_NeverReArmsGuard()
    {
        var clock = new ManualTimeProvider();
        var duplex = new ControllableDuplexService();
        var vad = new FakeVadService();
        var tts = new ControllableTtsService { HoldPlayback = true };
        var detector = new ScriptedPlaybackBargeInDetector { EmitSpeakerQuality = false, TriggerInterrupt = false };
        var probe = new VoiceAssistantBenchmarkProbe();

        int advancedOnce = 0;
        int resetsBeforeTransport = 0;
        var firstWriteAdvanced = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        duplex.OnTryEnqueue = () =>
        {
            if (Interlocked.Exchange(ref advancedOnce, 1) == 0)
            {
                Volatile.Write(ref resetsBeforeTransport, detector.ResetDecisionCount);
                clock.Advance(TimeSpan.FromMilliseconds(250));
                firstWriteAdvanced.TrySetResult(true);
            }
        };

        using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
            .UseAudio(duplex)
            .UseVad(vad)
            .UseAsr(new FakeAsrService { ResultText = "讲个故事" })
            .UseConversation(new FakeConversationSession { ReplyChunks = ["这是一句需要播放的回复内容。"] })
            .UseTts(tts)
            .AddBargeIn(new FakeDelayEstimatorFactory(), b =>
            {
                b.StartupGuard = TimeSpan.FromMilliseconds(200);
                b.MinDuration = TimeSpan.FromMilliseconds(180);
            })
            .UseOptions(o =>
            {
                o.MinSentenceChars = 1;
                o.PlaybackPreRoll = TimeSpan.Zero;
                o.PlaybackTailBuffer = TimeSpan.Zero;
                o.ListeningMinDuration = TimeSpan.Zero;
                o.ListeningMinRms = 0f;
            })
            .BuildForBenchmark(clock, probe, playbackBargeInDetectorFactory: new FixedBargeInDetectorFactory(detector));

        var speakingTcs = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        assistant.StateChanged += (_, e) =>
        {
            if (e.To == AssistantState.Speaking)
                speakingTcs.TrySetResult(true);
        };

        try
        {
            await assistant.StartAsync();

            duplex.HoldPlaying = true;
            EmitDuplexUtterance(duplex, vad, CreateSpeechWave(3200));
            await speakingTcs.Task.WaitAsync(TimeSpan.FromSeconds(5));
            await tts.PlaybackEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));
            await firstWriteAdvanced.Task.WaitAsync(TimeSpan.FromSeconds(5));
            await WaitUntilAsync(() => detector.ResetDecisionCount > Volatile.Read(ref resetsBeforeTransport), TimeSpan.FromSeconds(5));
            await Task.Delay(30);

            duplex.EmitDuplexAndProcessed(CreateSpeechWave(320), CreateSpeechWave(320, 0.1f));
            bool? decisionEnabledAt250ms = detector.LastPushDecisionEnabled;

            tts.HoldPlayback = false;
            duplex.HoldPlaying = false;
            await assistant.StopAsync();

            Assert.Equal(true, decisionEnabledAt250ms);
        }
        finally
        {
            tts.HoldPlayback = false;
            duplex.HoldPlaying = false;
        }
    }

    [Fact]
    public async Task Bug20_AssistantTaskSupervisor_ShutdownBarrier_RejectsLateTasksAndObservesFaults()
    {
        var supervisor = new AssistantTaskSupervisor(NullLogger.Instance);
        await supervisor.CloseAndWaitForCompletionAsync();

        var lateFaulted = Task.FromException(new InvalidOperationException("late-fault"));
        Assert.False(supervisor.TryTrack(lateFaulted, "late-after-shutdown"));
        await Task.Yield();
    }

    [Fact]
    public async Task Round1P1_NormalBackgroundCompletion_OperationFence_StaleUtterance_WakeCas_AndBargeInRollback_AreEnforced()
    {
        // Build a lightweight real TurnCoordinator + ControlLoop harness to black-box verify P1-2, P1-3, P1-4, P1-6, P1-7 directly.
        var clock = new ManualTimeProvider();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        using var stopSignal = new AssistantStopSignal();
        var format = new PcmFormat(SampleRate, 1);
        var assistantContext = new AssistantContext(format, clock, NullLoggerFactory.Instance, tasks, stopSignal);
        var stateStore = new StateStore();
        Assert.True(stateStore.TryAdvancePhase(LifecyclePhase.Starting, out _, out _));
        Assert.True(stateStore.TryAdvancePhase(LifecyclePhase.Running, out _, out _));
        var audioBuffer = new AudioBuffer(SampleRate * 4);
        var gate = new InputGate();
        gate.Open();
        var faults = new RuntimeFaultSignal(stateStore, gate, stopSignal, NullLogger.Instance);
        using var control = new ControlChannel();
        var runtime = new RuntimeContext(assistantContext, stateStore, audioBuffer, gate, faults, control);
        using var activeTurn = new ActiveTurnHolder();

        var options = new VoiceAssistantOptions();
        options.ListeningMinDuration = TimeSpan.Zero;
        options.ListeningMinRms = 0f;
        options.BargeIn.StartupGuard = TimeSpan.Zero;
        options.PlaybackPreRoll = TimeSpan.Zero;
        options.PlaybackTailBuffer = TimeSpan.Zero;
        options.Users.AllowContinuousConversationSwitch = false;

        var sessionFactory = new FakeConversationSessionFactory(_ => new FakeConversationSession { ReplyChunks = ["好的。"] });
        await using var userSlots = new UserSlotRegistry(
            runtime,
            options,
            voiceprintMode: true,
            [new AssistantUserProfile("alice", "Alice"), new AssistantUserProfile("bob", "Bob")],
            borrowedDefaultSession: null,
            sessionFactory,
            NullLogger.Instance);
        await userSlots.StartAsync(CancellationToken.None);

        await using var events = new AssistantEventDispatcher(new object(), stateStore, NullLogger.Instance, control, faults, userSlots, startWorker: true);
        int wakeModeEventCount = 0;
        events.WakeModeChanged += (_, _) => Interlocked.Increment(ref wakeModeEventCount);

        var startupGuard = new PlaybackStartupGuard(clock);
        var echoGuard = new PlaybackTextEchoGuard();
        var journal = new BargeInDecisionJournal(0, 0f, format, NullLogger.Instance);
        var bargeInObserver = new BargeInRuntimeObserver(control, events, faults);
        var detector = new ScriptedPlaybackBargeInDetector { EmitSpeakerQuality = false, TriggerInterrupt = true };
        var accumulator = new SpeechCandidateAccumulator(audioBuffer.Processed, 180, 0.01f, SampleRate, 1);
        var candidates = new SpeechCandidateGate(accumulator, new BargeInConfirmationSettings(180, 0.01f), listeningGate: null);
        var conversationView = new ActiveNearEndConversationView(stateStore, candidates);

        var asr = new FakeAsrService { ResultText = "测试" };
        var recognitionObserver = new RecognitionRuntimeObserver(control, activeTurn, events);
        var recognition = new RecognitionPipeline(assistantContext, asr, recognitionObserver, audioBuffer.Processed, captureAudio: false, NullLogger.Instance);

        var audioOutput = new HookableAudioOutput();
        var playbackConfig = PlaybackConfig.Create(format, minSentenceChars: 1, preRollMs: 0, tailBufferMs: 0, startupGuardMs: 0);
        var playbackObserver = new PlaybackRuntimeObserver(control, startupGuard, echoGuard);
        await using var playback = new PlaybackCoordinator(
            assistantContext,
            playbackConfig,
            new FakeTtsService(),
            audioOutput,
            startupGuard,
            playbackObserver,
            logger: NullLogger.Instance);
        await playback.StartAsync(CancellationToken.None);

        var responseHost = new ResponseRuntimeHost(runtime, activeTurn, events);
        var responses = new ResponseCoordinator(assistantContext, userSlots, playback, responseHost, NullLogger.Instance);
        await using var backgroundDelivery = new BackgroundDeliveryController(
            runtime,
            userSlots,
            responses,
            options,
            voiceprintMode: true,
            logger: NullLogger.Instance);
        await backgroundDelivery.StartAsync(CancellationToken.None);

        var nearEnd = BargeInSessionCoordinator.Create(
            options.BargeIn,
            assistantContext,
            audioBuffer.Processed,
            conversationView,
            detector,
            bargeInObserver,
            new RecognitionNearEndFeedAdapter(recognition),
            playback,
            logger: NullLogger.Instance);
        var speakerGate = new VadSpeakerGate(runtime, session: null, singleTalkEffective: false, NullLogger.Instance);
        var vadIngress = new VadIngressBridge(control, stateStore, nearEnd, speakerGate, audioBuffer.Processed, format);
        var vad = new FakeVadService();
        var captureRouter = new CaptureConversationRouter(
            runtime,
            vad,
            wakeup: null,
            conversationView,
            startupGuard,
            vadIngress,
            nearEnd,
            NullLogger.Instance,
            playback);

        await using var coordinator = new TurnCoordinator(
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
            nearEnd,
            logger: NullLogger.Instance);
        using var controlLoop = new ControlLoop(control, coordinator);
        await controlLoop.StartAsync(CancellationToken.None);

        // --- 1. P1-7: WakeMode CAS & AllowsUserSwitch checked BEFORE WakeMode mutation ---
        ControlVerdict initWake = await control.EnqueueAsync(
            ControlMessage.WakeModeChanged(AssistantWakeMode.Disabled, AssistantWakeMode.WaitingForWakeWord));
        Assert.True(initWake.Accepted);
        await events.DrainAsync();
        Assert.Equal(1, Volatile.Read(ref wakeModeEventCount));

        // Stale CAS transition (expected ContinuousConversation while in WaitingForWakeWord) must be rejected.
        ControlVerdict staleWake = await control.EnqueueAsync(
            ControlMessage.WakeModeChanged(AssistantWakeMode.ContinuousConversation, AssistantWakeMode.WaitingForWakeWord));
        Assert.False(staleWake.Accepted);
        Assert.Equal(AssistantWakeMode.WaitingForWakeWord, stateStore.Current.PublicWakeMode);

        // Rejected unknown user on WaitingForWakeWord -> ContinuousConversation MUST NOT mutate WakeMode.
        var badUserDecision = new WakeupAudioDecision(
            WakeupAudioRoute.Conversation,
            AudioSegment.Empty,
            AudioSegment.Empty,
            new WakeupEventArgs("你好小智", 95, 50, 400, 0),
            WakeupTriggerKind.InitialWakeup,
            AssistantWakeMode.WaitingForWakeWord,
            AssistantWakeMode.ContinuousConversation,
            ModeChanged: true,
            MatchedUserId: "mallory");
        ControlVerdict rejectedWakeup = await control.EnqueueAsync(ControlMessage.WakeupObserved(badUserDecision));
        Assert.False(rejectedWakeup.Accepted);
        Assert.Equal(AssistantWakeMode.WaitingForWakeWord, stateStore.Current.PublicWakeMode);
        await events.DrainAsync();
        Assert.Equal(1, Volatile.Read(ref wakeModeEventCount));

        // BUG-13: Stale WakeMode CAS in WakeupObserved (OldMode=Disabled while current=WaitingForWakeWord) MUST reject without WakeupDetected or focus change!
        int wakeupDetectedCount = 0;
        events.WakeupDetected += (_, _) => Interlocked.Increment(ref wakeupDetectedCount);
        var staleCasWakeDecision = badUserDecision with
        {
            OldMode = AssistantWakeMode.Disabled,
            NewMode = AssistantWakeMode.ContinuousConversation,
            MatchedUserId = "alice",
        };
        ControlVerdict staleCasVerdict = await control.EnqueueAsync(ControlMessage.WakeupObserved(staleCasWakeDecision));
        Assert.False(staleCasVerdict.Accepted);
        Assert.Equal(AssistantWakeMode.WaitingForWakeWord, stateStore.Current.PublicWakeMode);
        Assert.Null(stateStore.Current.SessionFocusUserId);
        await events.DrainAsync();
        Assert.Equal(0, Volatile.Read(ref wakeupDetectedCount));

        // Valid alice wakeup advances WaitingForWakeWord -> ContinuousConversation & sets focus to alice.
        var aliceWakeDecision = badUserDecision with { MatchedUserId = "alice" };
        Assert.True((await control.EnqueueAsync(ControlMessage.WakeupObserved(aliceWakeDecision))).Accepted);
        Assert.Equal(AssistantWakeMode.ContinuousConversation, stateStore.Current.PublicWakeMode);
        Assert.Equal("alice", stateStore.Current.SessionFocusUserId);
        await events.DrainAsync();
        Assert.Equal(1, Volatile.Read(ref wakeupDetectedCount));

        // --- 2. P1-3: Normal background playback completion returns Played (NOT Interrupted) ---
        BackgroundDeliveryOutcome bgOutcome = await backgroundDelivery.PlayAsync("alice", "正常后台播报。", requireOwnerFocus: true, CancellationToken.None);
        Assert.Equal(BackgroundDeliveryOutcome.Played, bgOutcome);
        Assert.Equal(AssistantState.Idle, stateStore.Current.ConversationState);

        // --- 3. P1-4: Stale (TurnId, OperationId) rejected across ResponseRuntimeHost & ResponseTurnFlow ---
        long fencedTurnId = stateStore.Current.NextTurnOrdinal;
        Assert.True((await control.EnqueueAsync(ControlMessage.BackgroundResponseStarted(fencedTurnId, 500, "alice", requireOwnerFocus: true))).Accepted);
        Assert.True(responseHost.TryAcquireOperationToken(fencedTurnId, operationId: 500, out IDisposable? opLease, out CancellationToken opToken));
        using (opLease)
        {
            Assert.False(await responseHost.TryTransitionToSpeakingAsync(fencedTurnId, operationId: 499, CancellationToken.None));
            Assert.False((await control.EnqueueAsync(ControlMessage.ResponseSpeakableStarted(fencedTurnId, operationId: 499))).Accepted);
            Assert.False((await control.EnqueueAsync(ControlMessage.ResponseGenerated(fencedTurnId, operationId: 499, "stale"))).Accepted);
            Assert.False((await control.EnqueueAsync(ControlMessage.PlaybackCompleted(fencedTurnId, operationId: 499, "stale", TimeSpan.Zero))).Accepted);
            Assert.False((await control.EnqueueAsync(ControlMessage.ResponseTerminated(fencedTurnId, operationId: 499))).Accepted);
            Assert.Equal(AssistantState.Thinking, stateStore.Current.ConversationState);

            Assert.True(await responseHost.TryTransitionToSpeakingAsync(fencedTurnId, operationId: 500, CancellationToken.None));
            Assert.Equal(AssistantState.Speaking, stateStore.Current.ConversationState);
            await responseHost.PublishPlaybackCompletedAsync(fencedTurnId, operationId: 500, "ok", TimeSpan.FromMilliseconds(10), opToken);
            Assert.False(opToken.IsCancellationRequested);
        }
        Assert.Equal(AssistantState.Idle, stateStore.Current.ConversationState);

        // --- 4. P1-6: Stale utteranceId on same AdmissionEpoch rejected by HandleSpeechEnded ---
        long currentEpoch = vadIngress.AdmissionEpoch;
        Assert.True((await control.EnqueueAsync(
            ControlMessage.SpeechStarted(false, currentEpoch, wakeupReplayAuthorized: true, utteranceId: 1, "alice"))).Accepted);
        long uttTurnId = stateStore.Current.ActiveTurn.TurnId;
        Assert.True(uttTurnId > 0);
        Assert.True((await control.EnqueueAsync(
            ControlMessage.SpeechStarted(false, currentEpoch, wakeupReplayAuthorized: true, utteranceId: 2, "alice"))).Accepted);
        // Stale utterance 1 end must be ignored (does NOT close gate or mark speech ended on turn).
        _ = await control.EnqueueAsync(
            ControlMessage.SpeechEnded(TimeSpan.FromMilliseconds(100), endpointObservationApplied: false, currentEpoch, utteranceId: 1));
        Assert.True(gate.IsOpen);
        // Matching utterance 2 end closes gate / advances recognition finish and returns cleanly to Idle.
        _ = await control.EnqueueAsync(
            ControlMessage.SpeechEnded(TimeSpan.FromMilliseconds(100), endpointObservationApplied: false, currentEpoch, utteranceId: 2));
        Assert.False(gate.IsOpen);
        await WaitUntilAsync(() => stateStore.Current.ConversationState == AssistantState.Idle, TimeSpan.FromSeconds(5));
        Assert.Equal(AssistantState.Idle, stateStore.Current.ConversationState);

        await controlLoop.StopAsync();
        await tasks.CloseAndWaitForCompletionAsync();
    }

    [Fact]
    public async Task Bug15_BargeInTurnFlow_Step7TryCommitRejected_RollsBackStateToIdleAndAbandonsAsr()
    {
        // Arrange (P1-2): Real TurnCoordinator + BargeInSessionCoordinator where Step 3 ClearQueue resets NearEnd,
        // causing Step 7 TryCommit to return false after Step 5 (Listening) and Step 6 (StartRecognitionTurn).
        var clock = new ManualTimeProvider();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        using var stopSignal = new AssistantStopSignal();
        var format = new PcmFormat(SampleRate, 1);
        var assistantContext = new AssistantContext(format, clock, NullLoggerFactory.Instance, tasks, stopSignal);
        var stateStore = new StateStore();
        Assert.True(stateStore.TryAdvancePhase(LifecyclePhase.Starting, out _, out _));
        Assert.True(stateStore.TryAdvancePhase(LifecyclePhase.Running, out _, out _));
        var audioBuffer = new AudioBuffer(SampleRate * 4);
        var gate = new InputGate();
        gate.Open();
        var faults = new RuntimeFaultSignal(stateStore, gate, stopSignal, NullLogger.Instance);
        using var control = new ControlChannel();
        var runtime = new RuntimeContext(assistantContext, stateStore, audioBuffer, gate, faults, control);
        using var activeTurn = new ActiveTurnHolder();

        var options = new VoiceAssistantOptions();
        options.BargeIn.StartupGuard = TimeSpan.Zero;
        options.BargeIn.MinDuration = TimeSpan.FromMilliseconds(180);
        options.PlaybackPreRoll = TimeSpan.Zero;
        options.PlaybackTailBuffer = TimeSpan.Zero;

        await using var userSlots = new UserSlotRegistry(
            runtime,
            options,
            voiceprintMode: false,
            [options.Users.DefaultUser],
            borrowedDefaultSession: new FakeConversationSession(),
            sessionFactory: null,
            NullLogger.Instance);
        await userSlots.StartAsync(CancellationToken.None);

        await using var events = new AssistantEventDispatcher(new object(), stateStore, NullLogger.Instance, control, faults, userSlots, startWorker: true);
        var startupGuard = new PlaybackStartupGuard(clock);
        var echoGuard = new PlaybackTextEchoGuard();
        var journal = new BargeInDecisionJournal(0, 0f, format, NullLogger.Instance);
        var detector = new ScriptedPlaybackBargeInDetector { EmitSpeakerQuality = false, TriggerInterrupt = true };
        var bargeSubmitted = new TaskCompletionSource<long>(TaskCreationOptions.RunContinuationsAsynchronously);
        var interceptingObserver = new InterceptingBargeInObserver(control, events, faults, opId => bargeSubmitted.TrySetResult(opId));
        var accumulator = new SpeechCandidateAccumulator(audioBuffer.Processed, 180, 0.01f, SampleRate, 1);
        var candidates = new SpeechCandidateGate(accumulator, new BargeInConfirmationSettings(180, 0.01f), listeningGate: null);
        var conversationView = new ActiveNearEndConversationView(stateStore, candidates);

        var asr = new FakeAsrService();
        var recognition = new RecognitionPipeline(
            assistantContext,
            asr,
            new RecognitionRuntimeObserver(control, activeTurn, events),
            audioBuffer.Processed,
            logger: NullLogger.Instance);
        var audioOutput = new HookableAudioOutput { AutoComplete = false };
        var playbackConfig = PlaybackConfig.Create(format, minSentenceChars: 1, preRollMs: 0, tailBufferMs: 0, startupGuardMs: 0);
        await using var playback = new PlaybackCoordinator(
            assistantContext,
            playbackConfig,
            new FakeTtsService(),
            audioOutput,
            startupGuard,
            new PlaybackRuntimeObserver(control, startupGuard, echoGuard),
            logger: NullLogger.Instance);
        await playback.StartAsync(CancellationToken.None);

        var responseHost = new ResponseRuntimeHost(runtime, activeTurn, events);
        var responses = new ResponseCoordinator(assistantContext, userSlots, playback, responseHost, NullLogger.Instance);
        await using var backgroundDelivery = new BackgroundDeliveryController(
            runtime,
            userSlots,
            responses,
            options,
            voiceprintMode: false,
            logger: NullLogger.Instance);
        await backgroundDelivery.StartAsync(CancellationToken.None);

        var nearEnd = BargeInSessionCoordinator.Create(
            options.BargeIn,
            assistantContext,
            audioBuffer.Processed,
            conversationView,
            detector,
            interceptingObserver,
            new RecognitionNearEndFeedAdapter(recognition),
            playback,
            logger: NullLogger.Instance);
        var speakerGate = new VadSpeakerGate(runtime, session: null, singleTalkEffective: false, NullLogger.Instance);
        var vadIngress = new VadIngressBridge(control, stateStore, nearEnd, speakerGate, audioBuffer.Processed, format);
        var captureRouter = new CaptureConversationRouter(
            runtime,
            new FakeVadService(),
            wakeup: null,
            conversationView,
            startupGuard,
            vadIngress,
            nearEnd,
            NullLogger.Instance,
            playback);

        await using var coordinator = new TurnCoordinator(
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
            identityRequired: false,
            nearEnd,
            logger: NullLogger.Instance);

        // Move StateStore directly into Speaking(turnId: 1) and start an owned playback so Step 3 invokes audioOutput.ClearQueue().
        AssistantSnapshot runningSnap = stateStore.Current;
        Assert.True(stateStore.TryCommitTurnState(runningSnap.TurnVersion, TurnState.Initial with
        {
            ConversationState = AssistantState.Speaking,
            TurnId = 1,
            NextTurnOrdinal = 2,
            ActiveUserId = options.Users.DefaultUser.UserId,
        }, out _, out _));
        SpeechPlaybackHandle playHandle = await playback.EnqueueAsync(1, EmitHoldAsync(), CancellationToken.None);
        await WaitUntilAsync(() => playback.IsPlaybackActive, TimeSpan.FromSeconds(5));

        // Feed audio to trigger NearEnd confirmation lease (without starting ControlLoop so we invoke HandleMessage synchronously).
        float[] samples = CreateSpeechWave(3200, 0.25f);
        float[] render = CreateSpeechWave(3200, 0.1f);
        var seg = new AudioSegment(1, 0, samples.Length);
        AudioWriteResult written = audioBuffer.Processed.Write(samples, in seg);
        AudioSegment writtenSeg = written.RetainedSegment;
        _ = nearEnd.ObserveRecognitionAudio(in writtenSeg, written.TimelineGeneration, hasDiscontinuity: false);
        var duplexFrame = new DuplexAudioFrame(
            1,
            1000,
            SampleRate,
            1,
            (uint)samples.Length,
            true,
            render,
            samples,
            samples,
            samples,
            StreamEpoch: 1,
            StartSample: 0);
        _ = detector.Push(in duplexFrame, primaryAecDelay: null, decisionEnabled: true, echoLearningEnabled: true);
        nearEnd.ObserveDuplexAudio(
            in duplexFrame,
            playbackStartupGuardActive: false,
            latestNearEndSpeech: true,
            acousticPathChangeGuardActive: false,
            out _,
            out _,
            playbackTransportActive: true);
        long opId = await bargeSubmitted.Task.WaitAsync(TimeSpan.FromSeconds(5));

        // Inject Step 7 failure: when Step 3 clears playback queue, reset NearEnd so TryCommit(lease) returns false.
        int resetOnce = 0;
        audioOutput.OnClearQueue = () =>
        {
            if (Interlocked.Exchange(ref resetOnce, 1) == 0)
                nearEnd.Reset();
        };

        // Act: Run the 7-step handler synchronously.
        ControlVerdict verdict = coordinator.HandleMessage(ControlMessage.BargeInConfirmed(opId));
        try { await playHandle.Completion; } catch (OperationCanceledException) { }
        control.FailAllPending();
        stopSignal.SignalStop();
        await tasks.CloseAndWaitForCompletionAsync().WaitAsync(TimeSpan.FromSeconds(5));

        // Assert: Must NOT wedge in Listening; must roll back to Idle and leave no orphaned ASR session for turn 2.
        Assert.False(verdict.Accepted);
        Assert.Equal(AssistantState.Idle, stateStore.Current.ConversationState);
        Assert.Null(recognition.GetActiveSession(2));
        Assert.False(nearEnd.HasActiveCapture);
    }

    private static async IAsyncEnumerable<SpeakableTextDelta> EmitHoldAsync([EnumeratorCancellation] CancellationToken ct = default)
    {
        yield return new SpeakableTextDelta("测试播报。");
        await Task.Delay(Timeout.InfiniteTimeSpan, ct).ConfigureAwait(false);
    }

    private sealed class HookableAudioOutput : IAssistantAudioOutput
    {
        private readonly ControllableAudioOutput _inner = new();

        public bool AutoComplete
        {
            get => _inner.AutoComplete;
            set => _inner.AutoComplete = value;
        }

        public Action? OnClearQueue { get; set; }

        public AudioServiceState State => _inner.State;
        public uint SampleRate => _inner.SampleRate;
        public uint ChannelCount => _inner.ChannelCount;
        public SampleFormat SampleFormat => _inner.SampleFormat;
        public int QueueSize => _inner.QueueSize;
        public bool IsPlaying => _inner.IsPlaying;

        public bool TryEnqueue(ReadOnlySpan<float> samples, out int droppedSamples) => _inner.TryEnqueue(samples, out droppedSamples);

        public void ClearQueue()
        {
            OnClearQueue?.Invoke();
            _inner.ClearQueue();
        }

        public void SetGain(float gain) => _inner.SetGain(gain);
    }

    private sealed class InterceptingBargeInObserver(
        ControlChannel control,
        AssistantEventDispatcher events,
        RuntimeFaultSignal faults,
        Action<long> onSubmitted) : Capabilities.BargeIn.Session.Contracts.IBargeInSessionObserver
    {
        private readonly BargeInRuntimeObserver _inner = new(control, events, faults);

        public long NextOperationId() => _inner.NextOperationId();

        public bool TrySubmitBargeInConfirmed(long operationId)
        {
            onSubmitted(operationId);
            return _inner.TrySubmitBargeInConfirmed(operationId);
        }

        public void NotifyNearEndSpeechEnded(long turnId, TimeSpan speechDuration) => _inner.NotifyNearEndSpeechEnded(turnId, speechDuration);
        public void NotifyDataPlaneFault(AssistantFailure failure) => _inner.NotifyDataPlaneFault(failure);
        public void NotifySpeakerRejected(in SpeakerVerificationResult verdict) => _inner.NotifySpeakerRejected(in verdict);
    }

    private sealed class CountingLeaseOwner : IUserSlotLeaseOwner
    {
        private int _releaseCount;
        public int ReleaseCount => Volatile.Read(ref _releaseCount);
        public void ReleaseLease() => Interlocked.Increment(ref _releaseCount);
    }

    private sealed class NoOpControlMessageHandler : IControlMessageHandler
    {
        public ControlVerdict HandleMessage(ControlMessage message) => ControlVerdict.Rejected;
        public void HandleTerminalFault(AssistantFailure failure) { }
    }

    private sealed class CountingWakeupService : IWakeupService
    {
        private int _feedCount;
        public int FeedCount => Volatile.Read(ref _feedCount);
        public bool IsListening { get; private set; }
        public event EventHandler<WakeupEventArgs>? WakeupDetected { add { } remove { } }
        public void Start() => IsListening = true;
        public void Stop() => IsListening = false;
        public void FeedAudio(ReadOnlySpan<float> audioData) => Interlocked.Increment(ref _feedCount);
        public void Dispose() { }
    }

    private sealed class RelativeSampleWakeupService : IWakeupService
    {
        private long _fedSamplesSinceStart;

        public bool EmitOnNextFeed { get; set; }
        public string Keyword { get; set; } = "你好小智";
        public long DurationMs { get; set; } = 400;
        public bool IsListening { get; private set; }
        public event EventHandler<WakeupEventArgs>? WakeupDetected;

        public void Start()
        {
            IsListening = true;
            _fedSamplesSinceStart = 0;
        }

        public void Stop()
        {
            IsListening = false;
            _fedSamplesSinceStart = 0;
        }

        public void FeedAudio(ReadOnlySpan<float> audioData)
        {
            long startMs = _fedSamplesSinceStart * 1000L / SampleRate;
            _fedSamplesSinceStart += audioData.Length;
            if (EmitOnNextFeed)
            {
                EmitOnNextFeed = false;
                WakeupDetected?.Invoke(this, new WakeupEventArgs(Keyword, 95, 50, DurationMs, startMs));
            }
        }

        public void Dispose() { }
    }

    private sealed class ThrowingIdentitySink : IIdentityCaptureSink
    {
        public void OnIdentityCapture(in IdentityCaptureFrame frame) => throw new InvalidOperationException("identity-sink-boom");
    }

    private sealed class ThrowingQualitySpeakerVerifier : ISpeakerVerifier
    {
        private int _qualityCalls;
        public int QualityCalls => Volatile.Read(ref _qualityCalls);
        public IdentityCaptureDescriptor Descriptor { get; } = IdentityCaptureDescriptor.Create(SampleRate, 1, SampleFormat.Float32, false, false, null);
        public SpeakerDecisionPolicy Policy { get; } = CreateStubPolicy();
        public AudioRetentionRequirement RetentionRequirement => Policy.RetentionRequirement;
        public IReadOnlyList<AssistantUserProfile> EnrolledUsers { get; } = [new AssistantUserProfile("alice", "Alice")];
        public bool TryGetConditioningEmbedding(string userId, out ReadOnlyMemory<float> embedding) { embedding = default; return false; }
        public void Start() { }
        public Task StopAsync(CancellationToken cancellationToken = default) => Task.CompletedTask;
        public void SetPlaybackActive(bool active) { }
        public void OnIdentityCapture(in IdentityCaptureFrame frame) { }

        public void ObserveNearEndQuality(in ResolvedNearEndQuality quality)
        {
            Interlocked.Increment(ref _qualityCalls);
            throw new InvalidOperationException("speaker-quality-boom");
        }

        public SpeakerCandidateId NewCandidateId() => new(1);
        public SpeakerVerificationResult Evaluate(in SpeakerEvidenceQuery query)
            => SpeakerVerificationResult.Unavailable(0f, in query, SpeakerVerificationReason.None);
        public Task<SpeakerVerificationResult> WaitForDecisionAsync(SpeakerEvidenceQuery query, TimeSpan timeout, CancellationToken cancellationToken = default)
            => Task.FromResult(SpeakerVerificationResult.Unavailable(0f, in query, SpeakerVerificationReason.None));
        public void Cancel(SpeakerCandidateId candidateId) { }
        public TimeSpan GetInferenceTimeout(SpeakerVerificationPurpose purpose) => TimeSpan.FromMilliseconds(500);
        public void Dispose() { }

        private static SpeakerDecisionPolicy CreateStubPolicy()
        {
            using var fake = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
            return SpeakerDecisionPolicy.Create(fake, new VoiceAssistantSpeakerOptions(), SampleRate, 1, new SpeakerPurposeSet(false, true, false));
        }
    }

    private sealed class NoOpNearEndRecognitionFeed : Capabilities.BargeIn.Session.Contracts.INearEndRecognitionFeed
    {
        public bool HasAttachedSession(long turnId) => false;
        public bool TryAdvanceAudio(long turnId, in AudioSegment segment, long expectedTrackGeneration = 0) => false;
        public void ResetAudio(long turnId) { }
    }

    private sealed class FixedDtdService : IRenderAwareDtdService
    {
        public int HopLength => 320;
        public int WindowLength => 640;
        public uint SampleRate => Wave0TestHelpers.SampleRate;
        public uint ChannelCount => 1;

        public RenderAwareDtdObservation? Process(ReadOnlySpan<float> microphone, ReadOnlySpan<float> render, uint channels, uint sampleRate)
            => new(0.1f, 0.1f, false, 1, TimeSpan.Zero, TimeSpan.FromMilliseconds(20));

        public void Reset() { }
        public void Dispose() { }
    }

    private sealed class StaleDeltaConversationSession : IConversationSession
    {
        private readonly TaskCompletionSource<bool> _releaseStale = new(TaskCreationOptions.RunContinuationsAsynchronously);
        private int _turnIndex;

        public string ConversationId => "stale-delta-session";
        public TaskCompletionSource<bool> PausedAtGate { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);
        public TaskCompletionSource<bool> StaleDeltaYielded { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);
        public void ReleaseStaleDelta() => _releaseStale.TrySetResult(true);

        public async IAsyncEnumerable<ConversationEvent> StreamAsync(
            ConversationRequest request,
            [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            int turn = Interlocked.Increment(ref _turnIndex);
            if (turn == 1)
            {
                yield return new ConversationTextDelta("今天我们要讲一个非常非常有趣的故事。");
                PausedAtGate.TrySetResult(true);
                await _releaseStale.Task.ConfigureAwait(false);
                StaleDeltaYielded.TrySetResult(true);
                yield return new ConversationTextDelta("过期尾句。");
                yield return new ConversationCompleted("今天我们要讲一个非常非常有趣的故事。过期尾句。");
            }
            else
            {
                yield return new ConversationTextDelta("新回合回复。");
                yield return new ConversationCompleted("新回合回复。");
            }
        }

        public ValueTask DisposeAsync() => ValueTask.CompletedTask;
    }
}
