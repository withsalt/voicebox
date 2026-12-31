using System.Collections.Concurrent;
using System.Runtime.CompilerServices;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.Playback;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Assistant.Runtime.Diagnostics;
using VoiceBox.Core.Services.TtsService;
using VoiceBox.Core.Services.TtsService.Models;
using Xunit;
using static VoiceBox.Assistant.Tests.Fakes.Wave0TestHelpers;

namespace VoiceBox.Assistant.Tests;

public sealed class Wave0BlackBoxCoverageTests
{
    private static readonly float[] AliceEmbedding = FakeSpeakerService.Normalize([1f, 0f, 0f, 0f]);
    private static readonly float[] StrangerEmbedding = FakeSpeakerService.Normalize([0f, 0f, 1f, 0f]);

    [Fact]
    public async Task EndConversationKeywords_MatchingUtterance_ExitsContinuousConversationAndBlocksUnwakedSpeech()
    {
        var record = new FakeAudioRecordService();
        var play = new FakeAudioPlayService();
        var vad = new FakeVadService { WriteAudioToPipeline = samples => record.EmitData(samples) };
        var asr = new FakeAsrService { ResultText = "好了退下吧" };
        var wakeup = new FakeWakeupService { Keyword = "你好小智" };
        var conversation = new FakeConversationSession { ReplyChunks = ["好的，再见。"] };

        using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
            .UseAudio(record, play)
            .UseVad(vad)
            .UseAsr(asr)
            .UseConversation(conversation)
            .UseTts(new FakeTtsService())
            .AddWakeup(wakeup)
            .UseOptions(o =>
            {
                o.ListeningMinDuration = TimeSpan.Zero;
                o.ListeningMinRms = 0f;
                o.Wakeup.EnableContinuousConversation = true;
                o.Wakeup.IdleTimeout = TimeSpan.FromMinutes(2);
                o.Wakeup.EndConversationKeywords = ["退下吧"];
            })
            .Build();

        var enteredContinuous = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        var exitedToWakeWait = new TaskCompletionSource<AssistantWakeModeChangedEventArgs>(TaskCreationOptions.RunContinuationsAsynchronously);
        var wakeReplied = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        int responseCount = 0;

        assistant.WakeModeChanged += (_, e) =>
        {
            if (e.To == AssistantWakeMode.ContinuousConversation)
                enteredContinuous.TrySetResult(true);
            else if (e.From == AssistantWakeMode.ContinuousConversation && e.To == AssistantWakeMode.WaitingForWakeWord)
                exitedToWakeWait.TrySetResult(e);
        };
        assistant.ResponsePlayed += (_, _) =>
        {
            Interlocked.Increment(ref responseCount);
            wakeReplied.TrySetResult(true);
        };

        await assistant.StartAsync();

        wakeup.EmitOnNextFeed = true;
        record.EmitData(CreateSpeechWave(6400));
        await enteredContinuous.Task.WaitAsync(TimeSpan.FromSeconds(5));
        record.EmitData(new float[16000]);
        await wakeReplied.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await WaitUntilAsync(() => assistant.State == AssistantState.Idle, TimeSpan.FromSeconds(5));

        EmitVadUtterance(vad, CreateSpeechWave(3200));
        AssistantWakeModeChangedEventArgs exitEvent = await exitedToWakeWait.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await WaitUntilAsync(() => assistant.State == AssistantState.Idle, TimeSpan.FromSeconds(5));

        int vadPredictBefore = vad.PredictCount;
        int asrCountBefore = asr.StartCount;
        record.EmitData(CreateSpeechWave(3200));
        int vadPredictAfterRawFrame = vad.PredictCount;

        EmitVadUtterance(vad, CreateSpeechWave(3200));
        AssistantWakeMode wakeModeBeforeStop = assistant.WakeMode;
        await assistant.StopAsync();

        Assert.Equal(AssistantWakeMode.ContinuousConversation, exitEvent.From);
        Assert.Equal(AssistantWakeMode.WaitingForWakeWord, exitEvent.To);
        Assert.Equal(AssistantWakeMode.WaitingForWakeWord, wakeModeBeforeStop);
        Assert.Equal(1, Volatile.Read(ref responseCount));
        Assert.Equal(vadPredictBefore, vadPredictAfterRawFrame);
        Assert.Equal(asrCountBefore, asr.StartCount);
    }

    [Fact]
    public async Task WakeupIdleTimeout_BoundaryBeforeAndAfterThreshold_ExitsOnlyAfterTimeoutElapsed()
    {
        var clock = new ManualTimeProvider();
        var record = new FakeAudioRecordService();
        var play = new FakeAudioPlayService();
        var vad = new FakeVadService { WriteAudioToPipeline = samples => record.EmitData(samples) };
        var wakeup = new FakeWakeupService { Keyword = "你好小智" };
        var probe = new VoiceAssistantBenchmarkProbe();

        using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
            .UseAudio(record, play)
            .UseVad(vad)
            .UseAsr(new FakeAsrService())
            .UseConversation(new FakeConversationSession { ReplyChunks = ["我在。"] })
            .UseTts(new FakeTtsService())
            .AddWakeup(wakeup)
            .UseOptions(o =>
            {
                o.ListeningMinDuration = TimeSpan.Zero;
                o.ListeningMinRms = 0f;
                o.Wakeup.EnableContinuousConversation = true;
                o.Wakeup.IdleTimeout = TimeSpan.FromSeconds(5);
            })
            .BuildForBenchmark(clock, probe);

        var enteredContinuous = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        var wakeReplied = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        var timedOut = new TaskCompletionSource<AssistantWakeModeChangedEventArgs>(TaskCreationOptions.RunContinuationsAsynchronously);

        assistant.WakeModeChanged += (_, e) =>
        {
            if (e.To == AssistantWakeMode.ContinuousConversation)
                enteredContinuous.TrySetResult(true);
            else if (e.From == AssistantWakeMode.ContinuousConversation && e.To == AssistantWakeMode.WaitingForWakeWord)
                timedOut.TrySetResult(e);
        };
        assistant.ResponsePlayed += (_, _) => wakeReplied.TrySetResult(true);

        await assistant.StartAsync();

        wakeup.EmitOnNextFeed = true;
        record.EmitData(CreateSpeechWave(6400));
        await enteredContinuous.Task.WaitAsync(TimeSpan.FromSeconds(5));
        record.EmitData(new float[16000]);
        await wakeReplied.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await WaitUntilAsync(() => assistant.State == AssistantState.Idle, TimeSpan.FromSeconds(5));

        clock.Advance(TimeSpan.FromSeconds(4));
        record.EmitData(new float[320]);
        AssistantWakeMode modeBeforeExpiry = assistant.WakeMode;
        bool timedOutEarly = timedOut.Task.IsCompleted;

        clock.Advance(TimeSpan.FromSeconds(2));
        record.EmitData(new float[320]);
        AssistantWakeModeChangedEventArgs timeoutEvent = await timedOut.Task.WaitAsync(TimeSpan.FromSeconds(5));
        AssistantWakeMode modeAfterExpiry = assistant.WakeMode;
        await assistant.StopAsync();

        Assert.False(timedOutEarly);
        Assert.Equal(AssistantWakeMode.ContinuousConversation, modeBeforeExpiry);
        Assert.Equal(AssistantWakeMode.ContinuousConversation, timeoutEvent.From);
        Assert.Equal(AssistantWakeMode.WaitingForWakeWord, timeoutEvent.To);
        Assert.Equal(AssistantWakeMode.WaitingForWakeWord, modeAfterExpiry);
    }

    [Fact]
    public async Task ScriptedAcousticBargeIn_DuringPlayback_EmitsHeardAcceptedAudioConfirmedAndCompletesNextTurn()
    {
        var duplex = new ControllableDuplexService();
        var vad = new FakeVadService();
        var asr = new FakeAsrService { ResultText = "讲个故事" };
        var tts = new ControllableTtsService { HoldPlayback = true };
        var detector = new ScriptedPlaybackBargeInDetector { EmitSpeakerQuality = false };
        var conversation = new SequencedConversationSession(["这是一个很长的故事。", "好的，已切换到天气预报。"]);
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
                o.PlaybackPreRoll = TimeSpan.Zero;
                o.PlaybackTailBuffer = TimeSpan.Zero;
                o.ListeningMinDuration = TimeSpan.Zero;
                o.ListeningMinRms = 0f;
            })
            .BuildForBenchmark(TimeProvider.System, probe, playbackBargeInDetectorFactory: new FixedBargeInDetectorFactory(detector));

        var orderedEvents = new List<string>();
        var eventLock = new Lock();
        var firstSpeaking = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        var bargeInAccepted = new TaskCompletionSource<BargeInStateChangedEventArgs>(TaskCreationOptions.RunContinuationsAsynchronously);
        var bargeInListeningReached = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        var secondReply = new TaskCompletionSource<ResponsePlayedEventArgs>(TaskCreationOptions.RunContinuationsAsynchronously);

        assistant.StateChanged += (_, e) =>
        {
            lock (eventLock)
                orderedEvents.Add($"State:{e.From}->{e.To}");
            if (e.To == AssistantState.Speaking)
                firstSpeaking.TrySetResult(true);
            if (bargeInAccepted.Task.IsCompleted && e.To == AssistantState.Listening)
                bargeInListeningReached.TrySetResult(true);
        };
        assistant.BargeInStateChanged += (_, e) =>
        {
            lock (eventLock)
                orderedEvents.Add($"BargeIn:{e.Stage}:{e.Reason?.ToString() ?? "null"}");
            if (e.Stage == BargeInStage.Accepted)
                bargeInAccepted.TrySetResult(e);
        };
        assistant.ResponsePlayed += (_, e) =>
        {
            lock (eventLock)
                orderedEvents.Add($"Played:{e.Text}");
            if (e.Text == "好的，已切换到天气预报。")
                secondReply.TrySetResult(e);
        };

        try
        {
            await assistant.StartAsync();

            duplex.HoldPlaying = true;
            EmitDuplexUtterance(duplex, vad, CreateSpeechWave(3200));
            await firstSpeaking.Task.WaitAsync(TimeSpan.FromSeconds(5));
            await tts.PlaybackEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));

            asr.ResultText = "明天天气怎么样";
            tts.HoldPlayback = false;
            duplex.HoldPlaying = false;
            detector.TriggerInterrupt = true;

            duplex.EmitDuplexAndProcessed(CreateSpeechWave(3200), CreateSpeechWave(3200, 0.1f));
            BargeInStateChangedEventArgs accepted = await bargeInAccepted.Task.WaitAsync(TimeSpan.FromSeconds(5));
            await bargeInListeningReached.Task.WaitAsync(TimeSpan.FromSeconds(5));

            detector.TriggerInterrupt = false;
            vad.EmitSpeechEnded(TimeSpan.FromMilliseconds(200));
            ResponsePlayedEventArgs reply = await secondReply.Task.WaitAsync(TimeSpan.FromSeconds(5));
            await assistant.StopAsync();

            Assert.Equal(BargeInStage.Accepted, accepted.Stage);
            Assert.Equal(BargeInAcceptReason.AudioConfirmed, accepted.Reason);
            Assert.True(duplex.ClearQueueCount >= 1);
            Assert.Equal("好的，已切换到天气预报。", reply.Text);
            Assert.Equal(2, asr.StartCount);
            lock (eventLock)
            {
                int heardIdx = orderedEvents.IndexOf("BargeIn:Heard:null");
                int acceptedIdx = orderedEvents.IndexOf("BargeIn:Accepted:AudioConfirmed");
                int listeningIdx = orderedEvents.IndexOf("State:Speaking->Listening");
                Assert.True(heardIdx >= 0 && acceptedIdx > heardIdx && listeningIdx > acceptedIdx, $"Unexpected order: {string.Join(", ", orderedEvents)}");
            }
        }
        finally
        {
            tts.HoldPlayback = false;
            duplex.HoldPlaying = false;
        }
    }

    [Fact]
    public async Task ConversationThinkingDelta_BeforeAnswer_EmitsThinkingDeltaBeforeSpeakingAndContentDeltas()
    {
        var record = new FakeAudioRecordService();
        var play = new FakeAudioPlayService();
        var vad = new FakeVadService { WriteAudioToPipeline = samples => record.EmitData(samples) };
        var asr = new FakeAsrService { ResultText = "算一下" };
        var conversation = new ThinkingConversationSession(["先思考第一步。", "再验证结果。"], ["最终答案是四十二。"]);

        using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
            .UseAudio(record, play)
            .UseVad(vad)
            .UseAsr(asr)
            .UseConversation(conversation)
            .UseTts(new FakeTtsService())
            .UseOptions(o =>
            {
                o.ListeningMinDuration = TimeSpan.Zero;
                o.ListeningMinRms = 0f;
            })
            .Build();

        var trace = new List<string>();
        var traceLock = new Lock();
        var done = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);

        assistant.StateChanged += (_, e) =>
        {
            lock (traceLock)
                trace.Add($"State:{e.From}->{e.To}");
            if (e.From == AssistantState.Speaking && e.To == AssistantState.Idle)
                done.TrySetResult(true);
        };
        assistant.ResponseTextDelta += (_, e) =>
        {
            lock (traceLock)
                trace.Add($"Delta:{(e.IsThinking ? "Thinking" : "Answer")}:{e.Text}");
        };

        await assistant.StartAsync();

        EmitVadUtterance(vad, CreateSpeechWave(3200));
        await done.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await assistant.StopAsync();

        lock (traceLock)
        {
            int think1 = trace.IndexOf("Delta:Thinking:先思考第一步。");
            int think2 = trace.IndexOf("Delta:Thinking:再验证结果。");
            int speaking = trace.IndexOf("State:Thinking->Speaking");
            int answer = trace.IndexOf("Delta:Answer:最终答案是四十二。");
            Assert.True(think1 >= 0 && think2 > think1, $"Thinking deltas missing or out of order: {string.Join(", ", trace)}");
            Assert.True(speaking > think2, $"Thinking->Speaking must follow thinking deltas: {string.Join(", ", trace)}");
            Assert.True(answer > speaking, $"Answer delta must follow Thinking->Speaking: {string.Join(", ", trace)}");
        }
    }

    [Fact]
    public async Task HostEnqueueSpeech_HeadPreemptsTailOrder_AndStopCurrentSpeechAdvancesToNextItem()
    {
        var record = new FakeAudioRecordService();
        var play = new FakeAudioPlayService { AutoCompletePlayback = false };
        var vad = new FakeVadService { WriteAudioToPipeline = samples => record.EmitData(samples) };
        var tts = new GatePerTextTtsService();

        using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
            .UseAudio(record, play)
            .UseVad(vad)
            .UseAsr(new FakeAsrService())
            .UseConversation(new FakeConversationSession())
            .UseTts(tts)
            .UseOptions(o =>
            {
                o.PlaybackPreRoll = TimeSpan.Zero;
                o.PlaybackTailBuffer = TimeSpan.Zero;
            })
            .Build();

        await assistant.StartAsync();

        tts.HoldText("第一条播报。");
        SpeechPlaybackHandle handleA = await assistant.EnqueueSpeechAsync("第一条播报。");
        await tts.WaitUntilSynthesizingAsync("第一条播报。", TimeSpan.FromSeconds(5));

        SpeechPlaybackHandle handleB = await assistant.EnqueueSpeechAsync("尾队播报。", SpeechQueuePosition.Tail);
        SpeechPlaybackHandle handleC = await assistant.EnqueueSpeechAsync("插队播报。", SpeechQueuePosition.Head);

        play.AutoCompletePlayback = true;
        assistant.StopCurrentSpeech();

        await Assert.ThrowsAnyAsync<OperationCanceledException>(async () => await handleA.Completion.WaitAsync(TimeSpan.FromSeconds(5)));
        await handleC.Completion.WaitAsync(TimeSpan.FromSeconds(5));
        await handleB.Completion.WaitAsync(TimeSpan.FromSeconds(5));
        await assistant.StopAsync();

        string[] order = tts.ObservedTexts.ToArray();
        int idxA = Array.IndexOf(order, "第一条播报。");
        int idxC = Array.IndexOf(order, "插队播报。");
        int idxB = Array.IndexOf(order, "尾队播报。");
        Assert.True(idxA == 0 && idxC == 1 && idxB == 2, $"Expected order [A, C, B], got [{string.Join(", ", order)}]");
    }

    [Fact]
    public async Task PlaybackTextEchoGuard_BargeInTranscriptMatchingRecentTts_IsDroppedAfterAsrWithoutCallingConversation()
    {
        var duplex = new ControllableDuplexService();
        var vad = new FakeVadService();
        var asr = new FakeAsrService { ResultText = "讲个故事" };
        var tts = new ControllableTtsService { HoldPlayback = true };
        var detector = new ScriptedPlaybackBargeInDetector { EmitSpeakerQuality = false };
        var conversation = new SequencedConversationSession(["今天北京天气晴朗温暖适合外出散步。", "不应被触发的二次回复。"]);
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
                o.PlaybackPreRoll = TimeSpan.Zero;
                o.PlaybackTailBuffer = TimeSpan.Zero;
                o.ListeningMinDuration = TimeSpan.Zero;
                o.ListeningMinRms = 0f;
            })
            .BuildForBenchmark(TimeProvider.System, probe, playbackBargeInDetectorFactory: new FixedBargeInDetectorFactory(detector));

        var firstSpeaking = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        var bargeInAccepted = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        var returnedIdleAfterEcho = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        var userSpokeTexts = new ConcurrentQueue<string>();
        int thinkingCount = 0;

        assistant.StateChanged += (_, e) =>
        {
            if (e.To == AssistantState.Thinking)
                Interlocked.Increment(ref thinkingCount);
            if (e.To == AssistantState.Speaking)
                firstSpeaking.TrySetResult(true);
            if (bargeInAccepted.Task.IsCompleted && e.To == AssistantState.Idle)
                returnedIdleAfterEcho.TrySetResult(true);
        };
        assistant.BargeInStateChanged += (_, e) =>
        {
            if (e.Stage == BargeInStage.Accepted)
                bargeInAccepted.TrySetResult(true);
        };
        assistant.UserSpoke += (_, e) => userSpokeTexts.Enqueue(e.Text);

        try
        {
            await assistant.StartAsync();

            duplex.HoldPlaying = true;
            EmitDuplexUtterance(duplex, vad, CreateSpeechWave(3200));
            await firstSpeaking.Task.WaitAsync(TimeSpan.FromSeconds(5));
            await tts.PlaybackEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));

            asr.ResultText = "今天北京天气晴朗温暖";
            tts.HoldPlayback = false;
            duplex.HoldPlaying = false;
            detector.TriggerInterrupt = true;
            duplex.EmitDuplexAndProcessed(CreateSpeechWave(3200), CreateSpeechWave(3200, 0.1f));
            await bargeInAccepted.Task.WaitAsync(TimeSpan.FromSeconds(5));

            detector.TriggerInterrupt = false;
            vad.EmitSpeechEnded(TimeSpan.FromMilliseconds(200));
            await returnedIdleAfterEcho.Task.WaitAsync(TimeSpan.FromSeconds(5));
            await assistant.StopAsync();

            Assert.Equal(2, asr.StartCount);
            Assert.Equal(2, asr.FinishCount);
            Assert.Equal(1, Volatile.Read(ref thinkingCount));
            Assert.Equal(1, conversation.CallCount);
            Assert.Equal(["讲个故事"], userSpokeTexts.ToArray());
        }
        finally
        {
            tts.HoldPlayback = false;
            duplex.HoldPlaying = false;
        }
    }

    [Fact]
    public async Task MultiUser_StrangerWakeup_EmitsSpeakerRejectedWakeupStageAndStaysWaitingForWakeWord()
    {
        string registryDir = CreateTempDirectory("w0-stranger-wakeup");
        try
        {
            using var speaker = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
            var duplex = new ControllableDuplexService();
            await SeedUsersAsync(registryDir, speaker, duplex, [(new AssistantUserProfile("alice", "Alice"), AliceEmbedding)]);

            var vad = new FakeVadService();
            var wakeup = new FakeWakeupService { Keyword = "你好小智" };
            var factory = new FakeConversationSessionFactory(_ => new FakeConversationSession());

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

            var rejectedTcs = new TaskCompletionSource<SpeakerRejectedEventArgs>(TaskCreationOptions.RunContinuationsAsynchronously);
            int wakeupDetectedCount = 0;
            assistant.SpeakerRejected += (_, e) => rejectedTcs.TrySetResult(e);
            assistant.WakeupDetected += (_, _) => Interlocked.Increment(ref wakeupDetectedCount);

            await assistant.StartAsync();

            speaker.SetCaptureEmbedding(StrangerEmbedding);
            wakeup.EmitOnNextFeed = true;
            duplex.EmitIdentityAndProcessed(CreateSpeechWave(14400));
            SpeakerRejectedEventArgs rejected = await PumpUntilAsync(
                rejectedTcs.Task,
                () => duplex.EmitIdentityAndProcessed(CreateSpeechWave(3200)),
                TimeSpan.FromSeconds(5));

            AssistantWakeMode wakeModeAfterReject = assistant.WakeMode;
            await assistant.StopAsync();

            Assert.Equal(SpeakerRejectionStage.Wakeup, rejected.Stage);
            Assert.Equal(0, Volatile.Read(ref wakeupDetectedCount));
            Assert.Equal(AssistantWakeMode.WaitingForWakeWord, wakeModeAfterReject);
        }
        finally
        {
            DeleteDirectorySafe(registryDir);
        }
    }

    [Fact]
    public async Task MultiUser_StrangerBargeInDuringPlayback_EmitsSpeakerRejectedBargeInStageAndPreservesPlayback()
    {
        string registryDir = CreateTempDirectory("w0-stranger-bargein");
        try
        {
            using var speaker = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
            var duplex = new ControllableDuplexService();
            await SeedUsersAsync(registryDir, speaker, duplex, [(new AssistantUserProfile("alice", "Alice"), AliceEmbedding)]);

            var vad = new FakeVadService();
            var asr = new FakeAsrService { ResultText = "爱丽丝讲个故事" };
            var tts = new ControllableTtsService { HoldPlayback = true };
            var detector = new ScriptedPlaybackBargeInDetector { EmitSpeakerQuality = true };
            var factory = new FakeConversationSessionFactory(_ => new FakeConversationSession { ReplyChunks = ["从前有座山。"] });
            var probe = new VoiceAssistantBenchmarkProbe();

            using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
                .UseAudio(duplex)
                .UseVad(vad)
                .UseAsr(asr)
                .UseConversation(factory)
                .UseTts(tts)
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
                })
                .BuildForBenchmark(TimeProvider.System, probe, playbackBargeInDetectorFactory: new FixedBargeInDetectorFactory(detector));

            var speakingTcs = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            var rejectedTcs = new TaskCompletionSource<SpeakerRejectedEventArgs>(TaskCreationOptions.RunContinuationsAsynchronously);
            int acceptedCount = 0;

            assistant.StateChanged += (_, e) =>
            {
                if (e.To == AssistantState.Speaking)
                    speakingTcs.TrySetResult(true);
            };
            assistant.SpeakerRejected += (_, e) => rejectedTcs.TrySetResult(e);
            assistant.BargeInStateChanged += (_, e) =>
            {
                if (e.Stage == BargeInStage.Accepted)
                    Interlocked.Increment(ref acceptedCount);
            };

            try
            {
                await assistant.StartAsync();

                speaker.SetCaptureEmbedding(AliceEmbedding);
                duplex.HoldPlaying = true;
                EmitDuplexUtterance(duplex, vad, CreateSpeechWave(14400));
                await speakingTcs.Task.WaitAsync(TimeSpan.FromSeconds(5));
                await tts.PlaybackEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));

                speaker.SetCaptureEmbedding(StrangerEmbedding);
                detector.TriggerInterrupt = true;
                float[] render = CreateSpeechWave(3200, 0.1f);
                SpeakerRejectedEventArgs rejected = await PumpUntilAsync(
                    rejectedTcs.Task,
                    () => duplex.EmitDuplexAndProcessed(CreateSpeechWave(3200), render),
                    TimeSpan.FromSeconds(5));

                AssistantState stateAfterReject = assistant.State;
                string? activeUserAfterReject = assistant.ActiveUser?.UserId;
                int clearCountAfterReject = duplex.ClearQueueCount;

                tts.HoldPlayback = false;
                duplex.HoldPlaying = false;
                await assistant.StopAsync();

                Assert.Equal(SpeakerRejectionStage.BargeIn, rejected.Stage);
                Assert.Equal(0, Volatile.Read(ref acceptedCount));
                Assert.Equal(AssistantState.Speaking, stateAfterReject);
                Assert.Equal("alice", activeUserAfterReject);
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

    private sealed class SequencedConversationSession(IReadOnlyList<string> replies) : IConversationSession
    {
        private int _callIndex = -1;

        public string ConversationId => "sequenced-conversation";
        public int CallCount => Volatile.Read(ref _callIndex) + 1;

        public async IAsyncEnumerable<ConversationEvent> StreamAsync(
            ConversationRequest request,
            [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            int idx = Interlocked.Increment(ref _callIndex);
            string reply = replies[Math.Min(idx, replies.Count - 1)];
            await Task.Yield();
            cancellationToken.ThrowIfCancellationRequested();
            yield return new ConversationTextDelta(reply);
            yield return new ConversationCompleted(reply);
        }

        public ValueTask DisposeAsync() => ValueTask.CompletedTask;
    }

    private sealed class ThinkingConversationSession(IReadOnlyList<string> thinkingDeltas, IReadOnlyList<string> answerDeltas) : IConversationSession
    {
        public string ConversationId => "thinking-conversation";

        public async IAsyncEnumerable<ConversationEvent> StreamAsync(
            ConversationRequest request,
            [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            foreach (string chunk in thinkingDeltas)
            {
                cancellationToken.ThrowIfCancellationRequested();
                await Task.Yield();
                yield return new ConversationThinkingDelta(chunk);
            }

            foreach (string chunk in answerDeltas)
            {
                cancellationToken.ThrowIfCancellationRequested();
                await Task.Yield();
                yield return new ConversationTextDelta(chunk);
            }

            yield return new ConversationCompleted(string.Concat(answerDeltas));
        }

        public ValueTask DisposeAsync() => ValueTask.CompletedTask;
    }

    private sealed class GatePerTextTtsService : IStreamingTtsService
    {
        private readonly ConcurrentQueue<string> _observed = new();
        private readonly ConcurrentDictionary<string, TaskCompletionSource<bool>> _entered = new(StringComparer.Ordinal);
        private readonly ConcurrentDictionary<string, bool> _held = new(StringComparer.Ordinal);

        public int OutputSampleRate => SampleRate;
        public int OutputChannels => 1;
        public IReadOnlyCollection<string> ObservedTexts => _observed;
        public void HoldText(string text) => _held[text] = true;

        public Task WaitUntilSynthesizingAsync(string text, TimeSpan timeout)
            => _entered.GetOrAdd(text, static _ => new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously)).Task.WaitAsync(timeout);

        public IReadOnlyList<TtsVoice> ListVoices() => [new TtsVoice { Name = "test" }];
        public TtsVoice? GetDefaultVoice() => new TtsVoice { Name = "test" };

        public Task<TtsResult> SynthesizeAsync(string text, TtsSynthesisOptions? options = null, CancellationToken ct = default)
            => Task.FromResult(new TtsResult { Samples = new float[320], SampleRate = OutputSampleRate, Channels = 1, Voice = "test" });

        public async IAsyncEnumerable<TtsAudioChunk> SynthesizeStreamAsync(
            string text,
            TtsSynthesisOptions? options = null,
            [EnumeratorCancellation] CancellationToken ct = default)
        {
            _observed.Enqueue(text);
            _entered.GetOrAdd(text, static _ => new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously)).TrySetResult(true);
            bool hold = _held.TryGetValue(text, out bool h) && h;
            yield return new TtsAudioChunk
            {
                Samples = new float[320],
                SampleRate = OutputSampleRate,
                Channels = 1,
                IsFinal = !hold,
                EmittedSeconds = 0.02,
            };
            if (hold)
                await Task.Delay(Timeout.InfiniteTimeSpan, ct).ConfigureAwait(false);
        }

        public void Dispose() { }
    }
}
