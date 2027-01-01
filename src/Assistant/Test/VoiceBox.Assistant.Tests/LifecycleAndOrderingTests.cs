using System.Collections.Concurrent;
using System.Runtime.CompilerServices;
using System.Threading.Channels;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.Playback;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Capabilities.Recognition.Controllers;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Core.Services.TtsService;
using VoiceBox.Core.Services.TtsService.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class LifecycleAndOrderingTests
{
    [Fact]
    public async Task StartAsync_CalledTwice_ThrowsInvalidOperationException()
    {
        using var harness = new TestAssistantHarness();
        await harness.Assistant.StartAsync();

        await Assert.ThrowsAsync<InvalidOperationException>(() => harness.Assistant.StartAsync());
        await harness.Assistant.StopAsync();
    }

    [Fact]
    public async Task StopAsync_BeforeStartAndRepeatedly_IsIdempotent()
    {
        using var harness = new TestAssistantHarness();
        await harness.Assistant.StopAsync();
        await harness.Assistant.StartAsync();
        await harness.Assistant.StopAsync();
        await harness.Assistant.StopAsync();
    }

    [Fact]
    public async Task Dispose_DoesNotDisposeBorrowedProviders()
    {
        var harness = new TestAssistantHarness();
        await harness.Assistant.StartAsync();
        await harness.Assistant.StopAsync();
        harness.Dispose();

        Assert.False(harness.Record.Disposed);
        Assert.False(harness.Play.Disposed);
        Assert.False(harness.Vad.Disposed);
        Assert.False(harness.Asr.Disposed);
        Assert.False(harness.Conversation.Disposed);
        Assert.False(harness.Tts.Disposed);
    }

    [Fact]
    public async Task BasicTurn_EmitsStrictEventOrdering_AndPreviewBeforeUserSpoke()
    {
        using var harness = new TestAssistantHarness();
        var previewSent = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        harness.Asr.PreviewSnapshots = ["你好"];
        harness.Asr.StreamPreviewEmitted = previewSent;
        harness.Asr.ResultText = "你好世界";

        bool throwingSubscriberInvoked = false;
        harness.Assistant.StateChanged += (_, args) =>
        {
            if (args.To == AssistantState.Listening)
            {
                throwingSubscriberInvoked = true;
                throw new InvalidOperationException("Subscriber failure must not break runtime publication.");
            }
        };
        await harness.Assistant.StartAsync();

        float[] voiced = new float[4000];
        Array.Fill(voiced, 0.2f);
        harness.Vad.EmitSpeechStarted();
        harness.Vad.EmitSpeaking(voiced);
        await previewSent.Task.WaitAsync(TimeSpan.FromSeconds(5));
        harness.Vad.EmitSpeechEnded(TimeSpan.FromMilliseconds(250));

        await harness.WaitForIdleAfterReplyAsync(TimeSpan.FromSeconds(5));
        await harness.Assistant.StopAsync();

        IReadOnlyList<string> events = harness.Events;
        int listeningIndex = IndexOf(events, "State:Idle->Listening");
        int userSpeakingIndex = IndexOf(events, "UserSpeaking:你好");
        int recognizingIndex = IndexOf(events, "State:Listening->Recognizing");
        int userSpokeIndex = IndexOf(events, "UserSpoke:你好世界");
        int thinkingIndex = IndexOf(events, "State:Recognizing->Thinking");
        int speakingIndex = IndexOf(events, "State:Thinking->Speaking");
        int assistantTextIndex = IndexOf(events, "ResponseTextDelta:你好，");
        int responseGeneratedIndex = IndexOf(events, "ResponseGenerated:你好，我在。");
        int repliedIndex = IndexOf(events, "ResponsePlayed:你好，我在。");
        int returnIdleIndex = IndexOf(events, "State:Speaking->Idle");

        Assert.True(listeningIndex >= 0);
        Assert.True(userSpeakingIndex > listeningIndex && userSpeakingIndex < userSpokeIndex);
        Assert.True(recognizingIndex > listeningIndex && recognizingIndex < userSpokeIndex);
        Assert.True(userSpokeIndex < thinkingIndex);
        Assert.True(thinkingIndex < speakingIndex);
        Assert.True(speakingIndex < assistantTextIndex);
        Assert.True(assistantTextIndex < responseGeneratedIndex);
        Assert.True(responseGeneratedIndex < repliedIndex);
        Assert.True(repliedIndex < returnIdleIndex);
        Assert.True(throwingSubscriberInvoked);
    }

    [Fact]
    public async Task DisposedAssistant_ThrowsObjectDisposedExceptionWithPublicFacadeName()
    {
        using var harness = new TestAssistantHarness();
        await harness.Assistant.StartAsync();
        harness.Assistant.Dispose();

        ObjectDisposedException startException = await Assert.ThrowsAsync<ObjectDisposedException>(() => harness.Assistant.StartAsync());
        Assert.Contains(nameof(VoiceAssistant), startException.ObjectName, StringComparison.Ordinal);

        ObjectDisposedException enqueueException = await Assert.ThrowsAsync<ObjectDisposedException>(() => harness.Assistant.EnqueueSpeechAsync("测试").AsTask());
        Assert.Contains(nameof(VoiceAssistant), enqueueException.ObjectName, StringComparison.Ordinal);

        ObjectDisposedException stopPlaybackException = Assert.Throws<ObjectDisposedException>(() => harness.Assistant.StopCurrentSpeech());
        Assert.Contains(nameof(VoiceAssistant), stopPlaybackException.ObjectName, StringComparison.Ordinal);
    }

    [Fact]
    public async Task StopAsync_DuringInFlightStartAsync_RollsBackCleanlyAndRemainsIdempotent()
    {
        using var harness = new TestAssistantHarness();
        var startEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var startGate = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        harness.Record.StartEntered = startEntered;
        harness.Record.StartGate = startGate;

        Task startTask = harness.Assistant.StartAsync();
        await startEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));

        Task stopTask = harness.Assistant.StopAsync();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => startTask.WaitAsync(TimeSpan.FromSeconds(5)));
        await stopTask.WaitAsync(TimeSpan.FromSeconds(5));
        await harness.Assistant.StopAsync().WaitAsync(TimeSpan.FromSeconds(5));

        Assert.Equal(AssistantState.Stopped, harness.Assistant.State);
    }

    [Fact]
    public async Task Dispose_InsideStateChangedHandler_ReturnsImmediatelyAndStopsAssistant()
    {
        using var harness = new TestAssistantHarness();
        await harness.Assistant.StartAsync();

        var disposeReturned = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        harness.Assistant.StateChanged += (_, args) =>
        {
            if (args.To != AssistantState.Listening)
                return;

            harness.Assistant.Dispose();
            disposeReturned.TrySetResult();
        };

        float[] voiced = new float[4096];
        Array.Fill(voiced, 0.2f);
        harness.Vad.EmitSpeechStarted();
        harness.Vad.EmitSpeaking(voiced);

        await disposeReturned.Task.WaitAsync(TimeSpan.FromSeconds(3));
        await harness.Assistant.DisposeAsync().AsTask().WaitAsync(TimeSpan.FromSeconds(3));

        Assert.Equal(AssistantState.Stopped, harness.Assistant.State);
        Assert.Equal(1, harness.Play.StopCount);
        Assert.Throws<ObjectDisposedException>(() => harness.Assistant.StopCurrentSpeech());
    }

    [Fact]
    public async Task Dispose_InsideResponsePlayedHandler_ReturnsImmediatelyAndStopsAssistant()
    {
        using var harness = new TestAssistantHarness();
        await harness.Assistant.StartAsync();

        var disposeReturned = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        harness.Assistant.ResponsePlayed += (_, _) =>
        {
            harness.Assistant.Dispose();
            disposeReturned.TrySetResult();
        };

        float[] voiced = new float[4096];
        Array.Fill(voiced, 0.2f);
        harness.Vad.EmitSpeechStarted();
        harness.Vad.EmitSpeaking(voiced);
        harness.Vad.EmitSpeechEnded(TimeSpan.FromMilliseconds(256));

        await disposeReturned.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await harness.Assistant.DisposeAsync().AsTask().WaitAsync(TimeSpan.FromSeconds(5));

        Assert.Equal(AssistantState.Stopped, harness.Assistant.State);
        Assert.Equal(1, harness.Play.StopCount);
    }

    [Fact]
    public async Task Dispose_InsideFaultedHandler_ReturnsImmediatelyAndStopsAssistant()
    {
        using var harness = new TestAssistantHarness(options =>
        {
            options.ListeningMinDuration = TimeSpan.Zero;
            options.ListeningMinRms = 0;
        });
        var startEntered = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        var startGate = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        harness.Asr.StartSessionEntered = startEntered;
        harness.Asr.StartSessionGate = startGate;
        await harness.Assistant.StartAsync();

        var disposeReturned = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        harness.Assistant.Faulted += (_, _) =>
        {
            harness.Assistant.Dispose();
            disposeReturned.TrySetResult();
        };

        harness.Vad.EmitSpeechStarted();
        await startEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));
        float[] chunk = [0.2f];
        for (int i = 0; i < RecognitionSession.ChannelCapacity + 16; i++)
            harness.Vad.EmitSpeaking(chunk);

        await disposeReturned.Task.WaitAsync(TimeSpan.FromSeconds(5));
        startGate.TrySetResult(true);
        await harness.Assistant.DisposeAsync().AsTask().WaitAsync(TimeSpan.FromSeconds(5));

        Assert.Equal(AssistantState.Stopped, harness.Assistant.State);
        Assert.Equal(1, harness.Play.StopCount);
    }

    [Fact]
    public async Task DisposeAsync_InsideStateChangedHandler_CompletesWithoutDeadlock()
    {
        using var harness = new TestAssistantHarness();
        await harness.Assistant.StartAsync();

        var asyncDisposeCompleted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        harness.Assistant.StateChanged += async (_, args) =>
        {
            if (args.To != AssistantState.Listening)
                return;

            await harness.Assistant.DisposeAsync();
            asyncDisposeCompleted.TrySetResult();
        };

        float[] voiced = new float[4096];
        Array.Fill(voiced, 0.2f);
        harness.Vad.EmitSpeechStarted();
        harness.Vad.EmitSpeaking(voiced);

        await asyncDisposeCompleted.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.Equal(AssistantState.Stopped, harness.Assistant.State);
        Assert.Equal(1, harness.Play.StopCount);
    }

    [Fact]
    public async Task DisposeAndDisposeAsync_UnstartedAssistant_RemainIdempotentAndNeverStartAudio()
    {
        using var harness = new TestAssistantHarness();
        await harness.Assistant.DisposeAsync();
        harness.Assistant.Dispose();
        await harness.Assistant.DisposeAsync();

        Assert.Equal(AssistantState.Stopped, harness.Assistant.State);
        Assert.Equal(0, harness.Play.StartCount);
        Assert.Equal(0, harness.Play.StopCount);
        Assert.Throws<ObjectDisposedException>(() => harness.Assistant.StopCurrentSpeech());
    }

    [Fact]
    public async Task Dispose_FromTaskRunInsideEventHandler_WaitsForFullShutdownOffDispatchThread()
    {
        using var harness = new TestAssistantHarness();
        await harness.Assistant.StartAsync();

        var backgroundDisposeDone = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        harness.Assistant.StateChanged += (_, args) =>
        {
            if (args.To != AssistantState.Listening)
                return;

            _ = Task.Run(() =>
            {
                harness.Assistant.Dispose();
                backgroundDisposeDone.TrySetResult(harness.Assistant.State == AssistantState.Stopped && harness.Play.StopCount == 1);
            });
        };

        float[] voiced = new float[4096];
        Array.Fill(voiced, 0.2f);
        harness.Vad.EmitSpeechStarted();
        harness.Vad.EmitSpeaking(voiced);

        Assert.True(await backgroundDisposeDone.Task.WaitAsync(TimeSpan.FromSeconds(5)));
    }

    [Fact]
    public async Task Dispose_ConcurrentExternalAndReentrantEventHandler_BothCompleteCleanly()
    {
        using var harness = new TestAssistantHarness();
        await harness.Assistant.StartAsync();

        var handlerEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var allowHandlerExit = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var reentrantReturned = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        harness.Assistant.StateChanged += (_, args) =>
        {
            if (args.To != AssistantState.Listening)
                return;

            handlerEntered.TrySetResult();
            harness.Assistant.Dispose();
            reentrantReturned.TrySetResult();
            allowHandlerExit.Task.GetAwaiter().GetResult();
        };

        float[] voiced = new float[4096];
        Array.Fill(voiced, 0.2f);
        harness.Vad.EmitSpeechStarted();
        harness.Vad.EmitSpeaking(voiced);

        await handlerEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await reentrantReturned.Task.WaitAsync(TimeSpan.FromSeconds(5));

        Task externalDispose = Task.Run(() => harness.Assistant.Dispose());
        allowHandlerExit.TrySetResult();
        await externalDispose.WaitAsync(TimeSpan.FromSeconds(5));

        Assert.Equal(AssistantState.Stopped, harness.Assistant.State);
        Assert.Equal(1, harness.Play.StopCount);
    }

    [Fact]
    public async Task StartAsync_FailureDuringConcurrentDispose_PreservesOriginalStartupException()
    {
        var harness = new TestAssistantHarness();
        var startEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var startGate = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        harness.Record.StartEntered = startEntered;
        harness.Record.StartGate = startGate;

        Task startTask = harness.Assistant.StartAsync();
        await startEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));

        Task disposeTask = Task.Run(() => harness.Assistant.Dispose());
        await Task.Delay(20);
        startGate.TrySetException(new InvalidOperationException("Simulated audio hardware failure."));

        Exception ex = await Assert.ThrowsAnyAsync<Exception>(() => startTask.WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.True(ex is InvalidOperationException or OperationCanceledException, $"Unexpected exception type: {ex.GetType().FullName}");
        Assert.IsNotType<ObjectDisposedException>(ex);
        await disposeTask.WaitAsync(TimeSpan.FromSeconds(5));
    }

    [Fact]
    public async Task HostEnqueueSpeechAndStopCurrentSpeechPlayback_ReservedPublicApi_WorksEndToEnd()
    {
        using var harness = new TestAssistantHarness();
        await harness.Assistant.StartAsync();

        SpeechPlaybackHandle result = await harness.Assistant.EnqueueSpeechAsync("系统播报测试");
        Assert.True(result.RequestId > 0);
        await result.Completion.WaitAsync(TimeSpan.FromSeconds(5));

        harness.Assistant.StopCurrentSpeech();
        await harness.Assistant.StopAsync();
    }

    [Fact]
    public async Task VoiceAssistantBuilder_SplitAudioWithWakeup_BuildsAndProcessesWakeupEndToEnd()
    {
        using var harness = new TestAssistantHarness(useDuplex: false, enableWakeup: true);
        var wakeEnteredConversation = new TaskCompletionSource<AssistantWakeMode>(TaskCreationOptions.RunContinuationsAsynchronously);
        harness.Assistant.WakeModeChanged += (_, e) =>
        {
            if (e.To == AssistantWakeMode.ContinuousConversation)
                wakeEnteredConversation.TrySetResult(e.To);
        };

        await harness.Assistant.StartAsync();
        Assert.Equal(AssistantWakeMode.WaitingForWakeWord, harness.Assistant.WakeMode);
        harness.Wakeup!.EmitOnNextFeed = true;
        harness.Record.EmitData(Wave0TestHelpers.CreateSpeechWave(1600, 0.25f));

        AssistantWakeMode nextMode = await wakeEnteredConversation.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.Equal(AssistantWakeMode.ContinuousConversation, nextMode);
        Assert.Equal(AssistantWakeMode.ContinuousConversation, harness.Assistant.WakeMode);
        await harness.Assistant.StopAsync();
    }

    [Fact]
    public async Task VoiceAssistant_UnownedEnqueueSpeechInIdle_SuppressesVadSelfEcho()
    {
        using var harness = new TestAssistantHarness(configureOptions: o =>
        {
            o.MinSentenceChars = 1;
            o.PlaybackPreRoll = TimeSpan.Zero;
            o.PlaybackTailBuffer = TimeSpan.Zero;
            o.BargeIn.StartupGuard = TimeSpan.Zero;
        });
        harness.Play.AutoCompletePlayback = false;
        await harness.Assistant.StartAsync();

        SpeechPlaybackHandle hostSpeech = await harness.Assistant.EnqueueSpeechAsync("系统主动播报。");
        Assert.True(SpinWait.SpinUntil(() => harness.Play.IsPlaying, TimeSpan.FromSeconds(5)));

        harness.Record.EmitData(Wave0TestHelpers.CreateSpeechWave(320, 0.25f));
        harness.Record.EmitData(Wave0TestHelpers.CreateSpeechWave(320, 0.25f));
        await Task.Delay(30);

        Assert.Equal(0, harness.Vad.PredictCount);

        harness.Play.CompletePlayback();
        await hostSpeech.Completion.WaitAsync(TimeSpan.FromSeconds(5));
        harness.Record.EmitData(Wave0TestHelpers.CreateSpeechWave(320, 0.25f));
        Assert.True(SpinWait.SpinUntil(() => harness.Vad.PredictCount > 0, TimeSpan.FromSeconds(5)));

        await harness.Assistant.StopAsync();
    }

    [Fact]
    public async Task BackgroundResponse_AssistantText_StrictlyFollowsForegroundRepliedAndSpeakingState()
    {
        var record = new FakeAudioRecordService();
        var play = new FakeAudioPlayService();
        var vad = new FakeVadService { WriteAudioToPipeline = samples => record.EmitData(samples) };
        var asr = new FakeAsrService();
        var conversation = new ForegroundAndBackgroundConversationSession();
        var tts = new SequentialGatedTtsService();
        var timeline = new ConcurrentQueue<string>();
        var bgReplied = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

        using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
            .UseAudio(record, play)
            .UseVad(vad)
            .UseAsr(asr)
            .UseConversation(conversation)
            .UseTts(tts)
            .UseOptions(o =>
            {
                o.MinSentenceChars = 1;
                o.PlaybackPreRoll = TimeSpan.Zero;
                o.PlaybackTailBuffer = TimeSpan.Zero;
                o.ListeningMinDuration = TimeSpan.Zero;
                o.ListeningMinRms = 0;
            })
            .Build();

        assistant.StateChanged += (_, e) => timeline.Enqueue($"state:{e.From}->{e.To}");
        assistant.ResponseTextDelta += (_, e) => timeline.Enqueue($"text:{e.Text}");
        assistant.ResponsePlayed += (_, e) =>
        {
            timeline.Enqueue($"replied:{e.Text}");
            if (e.Text == "后台完成通知")
                bgReplied.TrySetResult();
        };

        await assistant.StartAsync();

        asr.ResultText = "测试";
        vad.EmitSpeechStarted();
        vad.EmitSpeaking(Wave0TestHelpers.CreateSpeechWave(1600, 0.2f));
        vad.EmitSpeechEnded(TimeSpan.FromMilliseconds(100));

        await tts.WaitSynthesisCountAsync(1).WaitAsync(TimeSpan.FromSeconds(5));
        await conversation.ForegroundCompleted.WaitAsync(TimeSpan.FromSeconds(5));

        conversation.PublishBackground("后台完成通知");
        await Task.Delay(50);

        tts.ReleaseCurrent();
        await tts.WaitSynthesisCountAsync(2).WaitAsync(TimeSpan.FromSeconds(5));
        tts.ReleaseCurrent();

        await bgReplied.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await assistant.StopAsync();

        string[] events = timeline.ToArray();
        int fgRepliedIdx = Array.IndexOf(events, "replied:前台回复");
        int bgTextIdx = Array.IndexOf(events, "text:后台完成通知");
        int bgRepliedIdx = Array.IndexOf(events, "replied:后台完成通知");
        Assert.True(fgRepliedIdx >= 0, $"Missing foreground replied event: {string.Join(", ", events)}");
        Assert.True(bgTextIdx > fgRepliedIdx, $"Background text leaked before foreground replied: {string.Join(", ", events)}");
        Assert.True(bgRepliedIdx > bgTextIdx, $"Background replied preceded background text: {string.Join(", ", events)}");
        int bgSpeakingIdx = Array.IndexOf(events, "state:Thinking->Speaking", fgRepliedIdx + 1);
        Assert.True(bgSpeakingIdx > fgRepliedIdx && bgSpeakingIdx < bgTextIdx, $"Background text preceded Thinking->Speaking: {string.Join(", ", events)}");
    }

    private static int IndexOf(IReadOnlyList<string> events, string value)
    {
        for (int i = 0; i < events.Count; i++)
        {
            if (string.Equals(events[i], value, StringComparison.Ordinal))
                return i;
        }

        return -1;
    }

    private sealed class ForegroundAndBackgroundConversationSession : IConversationSession, IConversationBackgroundOutput
    {
        private readonly Channel<ConversationBackgroundMessage> _channel = Channel.CreateUnbounded<ConversationBackgroundMessage>();
        private readonly TaskCompletionSource _fgCompleted = new(TaskCreationOptions.RunContinuationsAsynchronously);

        public string ConversationId => "fg-bg-conv";
        public Task ForegroundCompleted => _fgCompleted.Task;
        public Task StartAsync(CancellationToken cancellationToken = default) => Task.CompletedTask;

        public Task StopAsync()
        {
            _channel.Writer.TryComplete();
            return Task.CompletedTask;
        }

        public void PublishBackground(string text)
            => _channel.Writer.TryWrite(new ConversationBackgroundMessage(Guid.NewGuid(), ConversationId, Guid.NewGuid(), text));

        public async IAsyncEnumerable<ConversationEvent> StreamAsync(
            ConversationRequest request,
            [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            await Task.Yield();
            yield return new ConversationTextDelta("前台回复");
            yield return new ConversationCompleted("前台回复");
            _fgCompleted.TrySetResult();
        }

        public IAsyncEnumerable<ConversationBackgroundMessage> ReadBackgroundMessagesAsync(CancellationToken cancellationToken = default)
            => _channel.Reader.ReadAllAsync(cancellationToken);

        public ValueTask DisposeAsync()
        {
            _channel.Writer.TryComplete();
            return ValueTask.CompletedTask;
        }
    }

    private sealed class SequentialGatedTtsService : IStreamingTtsService
    {
        private readonly Lock _sync = new();
        private readonly List<TaskCompletionSource> _countWaiters = [];
        private TaskCompletionSource _currentGate = new(TaskCreationOptions.RunContinuationsAsynchronously);
        private int _count;

        public int OutputSampleRate => 16000;
        public int OutputChannels => 1;
        public IReadOnlyList<TtsVoice> ListVoices() => [new TtsVoice { Name = "test" }];
        public TtsVoice? GetDefaultVoice() => new TtsVoice { Name = "test" };

        public Task WaitSynthesisCountAsync(int target)
        {
            lock (_sync)
            {
                if (_count >= target)
                    return Task.CompletedTask;
                while (_countWaiters.Count < target)
                    _countWaiters.Add(new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously));
                return _countWaiters[target - 1].Task;
            }
        }

        public void ReleaseCurrent()
        {
            TaskCompletionSource gate;
            lock (_sync)
            {
                gate = _currentGate;
                _currentGate = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            }

            gate.TrySetResult();
        }

        public Task<TtsResult> SynthesizeAsync(string text, TtsSynthesisOptions? options = null, CancellationToken ct = default)
            => Task.FromResult(new TtsResult { Samples = new float[320], SampleRate = OutputSampleRate, Channels = 1, Voice = "test" });

        public async IAsyncEnumerable<TtsAudioChunk> SynthesizeStreamAsync(
            string text,
            TtsSynthesisOptions? options = null,
            [EnumeratorCancellation] CancellationToken ct = default)
        {
            TaskCompletionSource gate;
            lock (_sync)
            {
                int current = ++_count;
                gate = _currentGate;
                if (current <= _countWaiters.Count)
                    _countWaiters[current - 1].TrySetResult();
            }

            await gate.Task.WaitAsync(ct).ConfigureAwait(false);
            yield return new TtsAudioChunk
            {
                Samples = new float[320],
                SampleRate = OutputSampleRate,
                Channels = 1,
                IsFinal = true,
                EmittedSeconds = 0.02,
            };
        }

        public void Dispose() { }
    }
}
