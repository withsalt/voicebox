using System.Runtime.CompilerServices;
using System.Threading.Channels;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Kernel.Models;
using VoiceBox.Assistant.Runtime;
using VoiceBox.Assistant.Runtime.Control.Contracts;
using VoiceBox.Assistant.Tests.ASR;
using VoiceBox.Core.Services.ASRService.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed partial class VoiceAssistantLifecycleTests
{
    [Fact]
    public async Task StopWhileListeningWithNeverEndingStream_CompletesWithoutDeadlockAndCancelsProvider()
    {
        var services = TestServices.Create();
        var streamEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        services.Asr.CompleteStart("session-never-end");
        services.Asr.SetStreamHandler("session-never-end", ct => NeverEndingStreamAsync(streamEntered, ct));
        using var assistant = services.CreateAssistant();

        await assistant.StartAsync();
        services.Vad.EmitSpeechStarted();
        services.Vad.EmitSpeaking([0.1f, 0.2f]);
        await streamEntered.Task.WaitAsync(TimeSpan.FromSeconds(2));

        // StopAsync must cancel the linked stream reader before WaitForCompletionAsync, then CancelSessionAsync.
        await assistant.StopAsync().WaitAsync(TimeSpan.FromSeconds(2));

        Assert.Equal(1, services.Asr.CancelCount);
        Assert.Equal(0, services.Asr.FinishCount);
        Assert.Equal(AssistantState.Stopped, assistant.State);
    }

    [Fact]
    public async Task StopRacingInFlightCancelSession_ConvergesWithSingleProviderCancel()
    {
        var services = TestServices.Create();
        var streamEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var cancelEntered = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
        services.Asr.CompleteStart("session-race-cancel");
        services.Asr.SetStreamHandler("session-race-cancel", ct => NeverEndingStreamAsync(streamEntered, ct));
        services.Asr.CancelEntered = cancelEntered;
        TaskCompletionSource cancelGate = services.Asr.BlockCancel("session-race-cancel");
        using var assistant = services.CreateAssistant(
            enableWakeWord: true,
            continuousConversationIdleTimeout: TimeSpan.FromSeconds(10),
            configure: options => options.Speaker.Confirmation.Enable = false);

        await assistant.StartAsync();
        services.Wakeup.EmitWakeup();
        services.Audio.Emit(new float[320]);
        await WaitUntilAsync(() => assistant.WakeMode == AssistantWakeMode.ContinuousConversation);
        services.Vad.EmitSpeechStarted();
        services.Vad.EmitSpeaking([0.1f, 0.2f]);
        await streamEntered.Task.WaitAsync(TimeSpan.FromSeconds(2));

        // Trigger wakeup-interrupt cancellation and race StopAsync while CancelSessionAsync is in flight.
        services.Wakeup.EmitWakeup();
        services.Audio.Emit(new float[320]);
        await cancelEntered.Task.WaitAsync(TimeSpan.FromSeconds(2));
        Task stopTask = assistant.StopAsync();
        cancelGate.SetResult();
        await stopTask.WaitAsync(TimeSpan.FromSeconds(2));

        Assert.Equal(1, services.Asr.CancelCount);
        Assert.Equal(0, services.Asr.FinishCount);
        Assert.Equal(AssistantState.Stopped, assistant.State);
    }

    [Fact]
    public async Task DualChannelFaultDuringFinish_DoesNotSelfDeadlockAndRestoresInputForNextTurn()
    {
        var services = TestServices.Create();
        var streamEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var streamFaultGate = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var finishEntered = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
        var transitions = new List<(AssistantState From, AssistantState To)>();
        var gateLock = new object();

        services.Asr.CompleteStart("session-1");
        services.Asr.SetStreamHandler("session-1", ct => FaultOnGateStreamAsync(streamEntered, streamFaultGate.Task, ct));
        services.Asr.FinishEntered = finishEntered;
        TaskCompletionSource finishBlock = services.Asr.BlockFinish("session-1");
        services.Asr.SetFinishException("session-1", new InvalidOperationException("dual-channel-finish-fault"));

        using var assistant = services.CreateAssistant();
        assistant.StateChanged += (_, e) =>
        {
            lock (gateLock)
                transitions.Add((e.From, e.To));
        };

        await assistant.StartAsync();
        services.Vad.EmitSpeechStarted();
        services.Vad.EmitSpeaking([0.1f, 0.2f]);
        await streamEntered.Task.WaitAsync(TimeSpan.FromSeconds(2));

        services.Vad.EmitSpeechEnded(TimeSpan.FromMilliseconds(150));
        await finishEntered.Task.WaitAsync(TimeSpan.FromSeconds(2));

        // Simulate FireRed2/Doubao failing both stream channel and FinishSessionAsync simultaneously.
        streamFaultGate.SetResult();
        finishBlock.SetResult();

        await WaitUntilAsync(() => assistant.State == AssistantState.Idle);
        lock (gateLock)
        {
            Assert.DoesNotContain(transitions, t => t.From == AssistantState.Idle && t.To == AssistantState.Idle);
            Assert.Equal(1, transitions.Count(t => t.From == AssistantState.Recognizing && t.To == AssistantState.Idle));
        }

        // Next utterance succeeds, proving InputGate and turn state recovered cleanly.
        var replied = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
        assistant.AssistantReplied += (_, e) => replied.TrySetResult(e.Text);
        services.Asr.CompleteStart("session-2");
        services.Vad.EmitSpeechStarted();
        services.Vad.EmitSpeaking([0.2f, 0.3f]);
        services.Vad.EmitSpeechEnded(TimeSpan.FromMilliseconds(120));
        Assert.Equal("好的。", await replied.Task.WaitAsync(TimeSpan.FromSeconds(2)));
    }

    [Fact]
    public async Task MidUtteranceStreamFaultFollowedBySpeechEnded_TransitionsToIdleOnceWithZeroIdleToIdle()
    {
        var services = TestServices.Create();
        var streamEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var streamFaultGate = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var cancelEntered = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
        var transitions = new List<(AssistantState From, AssistantState To)>();
        var gateLock = new object();

        services.Asr.CompleteStart("session-mid-1");
        services.Asr.SetStreamHandler("session-mid-1", ct => FaultOnGateStreamAsync(streamEntered, streamFaultGate.Task, ct));
        services.Asr.CancelEntered = cancelEntered;
        TaskCompletionSource cancelGate = services.Asr.BlockCancel("session-mid-1");
        using var assistant = services.CreateAssistant();
        assistant.StateChanged += (_, e) =>
        {
            lock (gateLock)
                transitions.Add((e.From, e.To));
        };

        await assistant.StartAsync();
        services.Vad.EmitSpeechStarted();
        services.Vad.EmitSpeaking([0.1f, 0.2f]);
        await streamEntered.Task.WaitAsync(TimeSpan.FromSeconds(2));

        // Trigger mid-utterance stream fault and pause inside CancelSessionAsync so SpeechEnded
        // deterministically enters Recognizing (closing InputGate) and races the same terminal op.
        streamFaultGate.SetResult();
        await cancelEntered.Task.WaitAsync(TimeSpan.FromSeconds(2));
        services.Vad.EmitSpeechEnded(TimeSpan.FromMilliseconds(150));
        await WaitUntilAsync(() => assistant.State == AssistantState.Recognizing);
        cancelGate.SetResult();

        await WaitUntilAsync(() => assistant.State == AssistantState.Idle && services.Asr.CancelCount == 1);
        await Task.Delay(50);

        Assert.Equal(1, services.Asr.CancelCount);
        Assert.Equal(0, services.Asr.FinishCount);
        lock (gateLock)
        {
            Assert.DoesNotContain(transitions, t => t.From == AssistantState.Idle && t.To == AssistantState.Idle);
            Assert.Equal(1, transitions.Count(t => t.To == AssistantState.Idle && t.From != AssistantState.Stopped));
        }

        // Next utterance works normally, proving InputGate reopened after Recognizing stream fault.
        var replied = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
        assistant.AssistantReplied += (_, e) => replied.TrySetResult(e.Text);
        services.Asr.CompleteStart("session-mid-2");
        services.Vad.EmitSpeechStarted();
        services.Vad.EmitSpeaking([0.2f, 0.3f]);
        services.Vad.EmitSpeechEnded(TimeSpan.FromMilliseconds(120));
        Assert.Equal("好的。", await replied.Task.WaitAsync(TimeSpan.FromSeconds(2)));
    }

    [Fact]
    public async Task ValidationTurnMidUtteranceStreamFault_ConvergesUniquelyToIdleAndRestoresInput()
    {
        var services = TestServices.Create();
        var validationStreamEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var validationFaultGate = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var transitions = new List<(AssistantState From, AssistantState To)>();
        var gateLock = new object();

        services.Asr.CompleteStart("session-1");
        services.Asr.CompleteStart("session-val-2");
        services.Asr.SetStreamHandler("session-val-2", ct => FaultOnGateStreamAsync(validationStreamEntered, validationFaultGate.Task, ct));
        services.Tts.BlockAfterFirstChunk = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

        using var assistant = services.CreateAssistant(
            enableBargeIn: true,
            configure: options =>
            {
                options.PlaybackPrerollMs = 0;
                options.BargeIn.MinDurationMs = 120;
                options.BargeIn.PlaybackStartupGuardMs = 0;
                options.BargeIn.ActiveNearEndWindowMs = 160;
                options.BargeIn.ActiveNearEndPreRollMs = 160;
                options.BargeIn.ActiveNearEndEndSilenceMs = 40;
            });
        assistant.StateChanged += (_, e) =>
        {
            lock (gateLock)
                transitions.Add((e.From, e.To));
        };
        var accepted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        assistant.BargeInValidation += (_, e) =>
        {
            if (e.Kind == BargeInValidationKind.Accepted)
                accepted.TrySetResult();
        };

        await assistant.StartAsync();
        services.Vad.EmitSpeechStarted();
        services.Vad.EmitSpeaking([0.1f, 0.2f]);
        services.Vad.EmitSpeechEnded(TimeSpan.FromMilliseconds(120));
        await WaitUntilAsync(() => assistant.State == AssistantState.Speaking && services.Audio.AcceptedSamples > 0);
        services.Tts.BlockAfterFirstChunk = null;

        EmitPlaybackEchoFrames(services, 20, 0.08, 0.02);
        EmitNearEndFrames(services, 8, 0.08, 0.12, emitMainAudio: true);
        await accepted.Task.WaitAsync(TimeSpan.FromSeconds(2));
        await validationStreamEntered.Task.WaitAsync(TimeSpan.FromSeconds(2));

        // Fault the validation turn's stream mid-utterance.
        validationFaultGate.SetResult();
        await WaitUntilAsync(() => assistant.State == AssistantState.Idle && services.Asr.CancelCount >= 1);
        await Task.Delay(50);

        Assert.Equal(1, services.Asr.CancelCount);
        lock (gateLock)
            Assert.DoesNotContain(transitions, t => t.From == AssistantState.Idle && t.To == AssistantState.Idle);

        // Next utterance works cleanly after validation fault recovery.
        var replied = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
        assistant.AssistantReplied += (_, e) => replied.TrySetResult(e.Text);
        services.Asr.CompleteStart("session-3");
        services.Vad.EmitSpeechStarted();
        services.Vad.EmitSpeaking([0.1f, 0.2f]);
        services.Vad.EmitSpeechEnded(TimeSpan.FromMilliseconds(120));
        Assert.Equal("好的。", await replied.Task.WaitAsync(TimeSpan.FromSeconds(2)));
    }

    [Fact]
    public async Task UserSpeaking_EmitsCumulativeDedupedSnapshotsStrictlyBeforeUserSpoke()
    {
        var services = TestServices.Create();
        var channel = Channel.CreateUnbounded<AsrResult>();
        var timeline = new List<string>();
        var senders = new List<object?>();
        var secondPreview = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var replied = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
        var timelineLock = new object();

        services.Asr.CompleteStart("session-stream-1");
        services.Asr.SetResult("session-stream-1", "你好呀");
        services.Asr.SetStreamHandler("session-stream-1", ct => channel.Reader.ReadAllAsync(ct));

        using var assistant = services.CreateAssistant();
        assistant.UserSpeaking += (_, _) => throw new InvalidOperationException("subscriber error must be isolated");
        assistant.UserSpeaking += (s, e) =>
        {
            lock (timelineLock)
            {
                senders.Add(s);
                timeline.Add($"speaking:{e.Text}|{e.CommittedText}|{e.UncommittedText}|{e.Language}");
                if (timeline.Count >= 2)
                    secondPreview.TrySetResult();
            }
        };
        assistant.UserSpoke += (s, e) =>
        {
            lock (timelineLock)
            {
                senders.Add(s);
                timeline.Add($"spoke:{e.Text}");
            }
        };
        assistant.AssistantReplied += (_, e) => replied.TrySetResult(e.Text);

        await assistant.StartAsync();
        services.Vad.EmitSpeechStarted();
        services.Vad.EmitSpeaking([0.1f, 0.2f]);
        await WaitUntilAsync(() => services.Asr.FedAudio.ContainsKey("session-stream-1"));

        channel.Writer.TryWrite(new AsrResult { Text = "   ", Language = "zh" });
        channel.Writer.TryWrite(new AsrResult { Text = " 你 ", CommittedText = "", UncommittedText = "你", Language = "zh" });
        channel.Writer.TryWrite(new AsrResult { Text = "你", CommittedText = "", UncommittedText = "你", Language = "zh" });
        channel.Writer.TryWrite(new AsrResult { Text = "你好", CommittedText = "你", UncommittedText = "好", Language = "zh" });
        await secondPreview.Task.WaitAsync(TimeSpan.FromSeconds(2));

        services.Vad.EmitSpeechEnded(TimeSpan.FromMilliseconds(220));
        channel.Writer.TryWrite(new AsrResult { Text = "你好呀", CommittedText = "你好呀", UncommittedText = "", Language = "zh" });
        channel.Writer.Complete();
        Assert.Equal("好的。", await replied.Task.WaitAsync(TimeSpan.FromSeconds(2)));

        lock (timelineLock)
        {
            Assert.Equal("speaking:你||你|zh", timeline[0]);
            Assert.Equal("speaking:你好|你|好|zh", timeline[1]);
            int spokeIndex = timeline.IndexOf("spoke:你好呀");
            Assert.True(spokeIndex >= 2, $"Expected UserSpoke after UserSpeaking previews, actual: [{string.Join(", ", timeline)}]");
            Assert.Equal(timeline.Count - 1, spokeIndex);
            Assert.All(senders, actual => Assert.Same(assistant, actual));
        }
    }

    [Fact]
    public async Task AcceptedBargeIn_EmitsBargeInValidationAcceptedStrictlyBeforeUserSpeaking()
    {
        var services = TestServices.Create();
        var validationChannel = Channel.CreateUnbounded<AsrResult>();
        var timeline = new List<string>();
        var timelineLock = new object();
        var speakingSeen = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var spokeSeen = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

        services.Asr.CompleteStart("session-1");
        services.Asr.CompleteStart("session-val-2");
        services.Asr.SetResult("session-val-2", "停一下换一首");
        services.Asr.SetStreamHandler("session-val-2", ct => validationChannel.Reader.ReadAllAsync(ct));
        services.Tts.BlockAfterFirstChunk = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

        // Pre-populate a preview snapshot so even an eager partial cannot precede BargeInValidation(Accepted).
        validationChannel.Writer.TryWrite(new AsrResult { Text = "停一下", Language = "zh" });

        using var assistant = services.CreateAssistant(
            enableBargeIn: true,
            configure: options =>
            {
                options.PlaybackPrerollMs = 0;
                options.BargeIn.MinDurationMs = 120;
                options.BargeIn.PlaybackStartupGuardMs = 0;
                options.BargeIn.ActiveNearEndWindowMs = 160;
                options.BargeIn.ActiveNearEndPreRollMs = 160;
                options.BargeIn.ActiveNearEndEndSilenceMs = 40;
            });
        assistant.BargeInValidation += (_, e) =>
        {
            lock (timelineLock)
                timeline.Add($"bargein:{e.Kind}");
        };
        assistant.UserSpeaking += (_, e) =>
        {
            lock (timelineLock)
            {
                timeline.Add($"speaking:{e.Text}");
                if (e.Text == "停一下换一首")
                    speakingSeen.TrySetResult();
            }
        };
        assistant.UserSpoke += (_, e) =>
        {
            lock (timelineLock)
            {
                timeline.Add($"spoke:{e.Text}");
                if (e.Text == "停一下换一首")
                    spokeSeen.TrySetResult();
            }
        };

        await assistant.StartAsync();
        services.Vad.EmitSpeechStarted();
        services.Vad.EmitSpeaking([0.1f, 0.2f]);
        services.Vad.EmitSpeechEnded(TimeSpan.FromMilliseconds(120));
        await WaitUntilAsync(() => assistant.State == AssistantState.Speaking && services.Audio.AcceptedSamples > 0);
        services.Tts.BlockAfterFirstChunk = null;

        EmitPlaybackEchoFrames(services, 20, 0.08, 0.02);
        EmitNearEndFrames(services, 8, 0.08, 0.12, emitMainAudio: true);
        await WaitUntilAsync(() => services.Asr.FedAudio.ContainsKey("session-val-2"));

        validationChannel.Writer.TryWrite(new AsrResult { Text = "停一下换一首", Language = "zh" });
        await speakingSeen.Task.WaitAsync(TimeSpan.FromSeconds(2));

        // Finish the validation utterance via VAD endpoint + trailing silence drain.
        services.Vad.EmitSpeechEnded(TimeSpan.FromMilliseconds(220));
        EmitSilenceFrames(services, 8, 0);
        validationChannel.Writer.Complete();
        await spokeSeen.Task.WaitAsync(TimeSpan.FromSeconds(2));

        lock (timelineLock)
        {
            int acceptedIndex = timeline.IndexOf("bargein:Accepted");
            int firstSpeakingIndex = timeline.FindIndex(entry => entry.StartsWith("speaking:", StringComparison.Ordinal));
            int lastSpeakingIndex = timeline.FindLastIndex(entry => entry.StartsWith("speaking:", StringComparison.Ordinal));
            int spokeIndex = timeline.IndexOf("spoke:停一下换一首");
            Assert.True(acceptedIndex >= 0, $"Missing bargein:Accepted in [{string.Join(", ", timeline)}]");
            Assert.True(firstSpeakingIndex > acceptedIndex, $"EO-21 violated: [{string.Join(", ", timeline)}]");
            Assert.True(spokeIndex > lastSpeakingIndex, $"EO-20 violated: [{string.Join(", ", timeline)}]");
        }
    }

    [Fact]
    public async Task SingleTalkPendingSpeakerToAuthorized_SuppressesPreviewUntilAuthorizedAndAllowsSameText()
    {
        var services = TestServices.Create();
        string profilePath = await services.WriteOwnerProfileAsync();
        var channel = Channel.CreateUnbounded<AsrResult>();
        var previews = new List<string>();
        var previewLock = new object();
        var releasedSameText = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var replied = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);

        services.Asr.CompleteStart("session-st-1");
        services.Asr.SetResult("session-st-1", "你好世界");
        services.Asr.SetStreamHandler("session-st-1", ct => channel.Reader.ReadAllAsync(ct));

        using var assistant = CreateSingleTalkAssistant(services, profilePath);
        assistant.UserSpeaking += (_, e) =>
        {
            lock (previewLock)
            {
                previews.Add(e.Text);
                if (e.Text == "你好世界")
                    releasedSameText.TrySetResult();
            }
        };
        assistant.AssistantReplied += (_, e) => replied.TrySetResult(e.Text);

        try
        {
            await assistant.StartAsync();
            await EnterOwnerConversationAsync(services, assistant);

            // Hold speaker verification so the turn stays PendingSpeaker while ASR emits "你好".
            services.Speaker.FeedEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            services.Speaker.FeedBlock = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            float[] ownerWindow = FakeSpeakerService.OwnerAudio(9600);
            services.Vad.PredictAction = () =>
            {
                services.Vad.EmitSpeechStarted();
                services.Vad.EmitSpeaking(ownerWindow);
            };
            services.Audio.Emit(ownerWindow);
            await services.Speaker.FeedEntered.Task.WaitAsync(TimeSpan.FromSeconds(2));
            await WaitUntilAsync(() => services.Asr.FedAudio.ContainsKey("session-st-1"));

            channel.Writer.TryWrite(new AsrResult { Text = "你好", Language = "zh" });
            await Task.Delay(80);
            lock (previewLock)
                Assert.Empty(previews);

            // Release speaker verification and wait until Kernel commits Authorized, then emit the
            // EXACT SAME text "你好" followed by "你好世界" to prove suppression never poisoned dedup.
            AssistantRuntime runtime = GetPrivateField<AssistantRuntime>(assistant, "_runtime");
            ITurnStateView turnState = GetPrivateField<ITurnStateView>(runtime, "_turnState");
            Assert.Equal(TurnAuthorizationStatus.PendingSpeaker, turnState.Snapshot.Authorization);

            services.Speaker.FeedBlock.SetResult();
            float[] continuation = FakeSpeakerService.OwnerAudio(1600);
            services.Vad.PredictAction = () => services.Vad.EmitSpeaking(continuation);
            for (int i = 0; i < 100 && turnState.Snapshot.Authorization != TurnAuthorizationStatus.Authorized; i++)
            {
                services.Audio.Emit(continuation);
                await Task.Delay(10);
            }
            Assert.Equal(TurnAuthorizationStatus.Authorized, turnState.Snapshot.Authorization);

            channel.Writer.TryWrite(new AsrResult { Text = "你好", Language = "zh" });
            channel.Writer.TryWrite(new AsrResult { Text = "你好世界", Language = "zh" });
            await releasedSameText.Task.WaitAsync(TimeSpan.FromSeconds(2));

            services.Vad.PredictAction = () => services.Vad.EmitSpeechEnded(TimeSpan.FromMilliseconds(1000));
            services.Audio.Emit(FakeSpeakerService.OwnerAudio(320));
            channel.Writer.Complete();

            Assert.Equal("好的。", await replied.Task.WaitAsync(TimeSpan.FromSeconds(2)));
            lock (previewLock)
                Assert.Equal(["你好", "你好世界"], previews);
        }
        finally
        {
            services.Speaker.FeedBlock?.TrySetResult();
            TryDelete(profilePath);
        }
    }

    [Fact]
    public async Task FireRed2FinalOnlyService_EndToEndWithVoiceAssistant_EmitsZeroUserSpeakingAndCancelsOnStop()
    {
        var services = TestServices.Create();
        using FireRedStreamAsrServiceTests.TestFixture fireRed = FireRedStreamAsrServiceTests.CreateService(decodedTokens: [5, 6, 4]);
        var speakingEvents = new List<UserSpeakingEventArgs>();
        var spoke = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
        var replied = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);

        using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
            .UseOptions(options =>
            {
                options.MinSentenceChars = 1;
                options.PlaybackPrerollMs = 0;
                options.PlaybackTailBufferMs = 0;
                options.Listening.MinDurationMs = 0;
                options.Listening.MinRms = 0;
            })
            .UseAudio(services.Audio)
            .UseVad(services.Vad)
            .UseAsr(fireRed.Service)
            .UseConversation(TestConversation.Create(services.Llm))
            .UseTts(services.Tts)
            .Build();
        assistant.UserSpeaking += (_, e) => speakingEvents.Add(e);
        assistant.UserSpoke += (_, e) => spoke.TrySetResult(e.Text);
        assistant.AssistantReplied += (_, e) => replied.TrySetResult(e.Text);

        await assistant.StartAsync();

        // Turn 1: full utterance through real FireRed2ASRService (final-only mode).
        float[] speech = ConstantSamples(0.1f, 4000);
        services.Vad.EmitSpeechStarted();
        services.Vad.EmitSpeaking(speech);
        services.Vad.EmitSpeechEnded(TimeSpan.FromMilliseconds(250));

        Assert.Equal("你好", await spoke.Task.WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.Equal("好的。", await replied.Task.WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.Empty(speakingEvents);
        await WaitUntilAsync(() => assistant.State == AssistantState.Idle);

        // Turn 2: stop while listening cancels the active FireRed2 session cleanly without hanging.
        services.Vad.EmitSpeechStarted();
        services.Vad.EmitSpeaking(speech);
        await WaitUntilAsync(() => assistant.State == AssistantState.Listening);
        await assistant.StopAsync().WaitAsync(TimeSpan.FromSeconds(5));

        Assert.Empty(speakingEvents);
        Assert.Equal(AssistantState.Stopped, assistant.State);
    }

    private static async IAsyncEnumerable<AsrResult> NeverEndingStreamAsync(TaskCompletionSource entered, [EnumeratorCancellation] CancellationToken ct)
    {
        entered.TrySetResult();
        await Task.Delay(Timeout.InfiniteTimeSpan, ct);
        yield break;
    }

    private static async IAsyncEnumerable<AsrResult> FaultOnGateStreamAsync(
        TaskCompletionSource entered,
        Task faultGate,
        [EnumeratorCancellation] CancellationToken ct)
    {
        entered.TrySetResult();
        await faultGate.WaitAsync(ct);
        throw new IOException("simulated-asr-stream-fault");
#pragma warning disable CS0162
        yield break;
#pragma warning restore CS0162
    }
}
