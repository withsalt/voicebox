using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.Playback;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Diagnostics.Benchmarking;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Contracts;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Models;
using VoiceBox.Assistant.Runtime.Control;
using VoiceBox.Assistant.Runtime.Control.Models;
using VoiceBox.Assistant.Runtime.Control.State;
using VoiceBox.Assistant.Runtime.Publications.Dispatching;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Core.Services.ASRService;
using VoiceBox.Core.Services.ASRService.Models;
using VoiceBox.Core.Services.AudioService;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.WakeupService;
using VoiceBox.Core.Services.WakeupService.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class ControlPlaneOrderingAndBargeInTests
{
    [Fact]
    public async Task HostEnqueueSpeech_IsIsolatedFromOwnerScopedTurnStop()
    {
        using var harness = new TestAssistantHarness();
        await harness.Assistant.StartAsync();

        SpeechEnqueueResult hostSpeech = await harness.Assistant.EnqueueSpeechAsync("宿主主动播报");
        await hostSpeech.Completion.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.True(hostSpeech.RequestId > 0);

        await harness.Assistant.StopAsync();
    }

    [Fact]
    public async Task AsrStartFailure_ReturnsToIdleAndRestoresWakeWordMode_WithoutEmittingRejected()
    {
        var duplex = new MinimalFakeDuplexAudioService();
        var vad = new FakeVadService();
        var failingAsr = new FailingStartAsrService();
        var conversation = new FakeConversationSession();
        var tts = new FakeTtsService();
        var wakeup = new FakeWakeupService();

        var events = new List<string>();
        var returnedToWakeWord = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);

        using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
            .UseOptions(o =>
            {
                o.Conversation.ContinuousConversationEnabled = false;
                o.Listening.MinDurationMs = 0;
                o.Listening.MinRms = 0;
            })
            .UseAudio(duplex)
            .UseVad(vad)
            .UseAsr(failingAsr)
            .UseConversation(conversation)
            .UseTts(tts)
            .AddWakeup(wakeup)
            .Build();

        assistant.StateChanged += (_, e) => events.Add($"State:{e.From}->{e.To}");
        assistant.BargeInValidation += (_, e) => events.Add($"BargeIn:{e.Kind}");
        assistant.WakeModeChanged += (_, e) =>
        {
            events.Add($"Wake:{e.From}->{e.To}");
            if (e.From == AssistantWakeMode.ContinuousConversation && e.To == AssistantWakeMode.WaitingForWakeWord)
                returnedToWakeWord.TrySetResult(true);
        };

        await assistant.StartAsync();

        // Trigger initial wake word to enter conversation, then emit speech -> ASR start throws.
        wakeup.EmitOnNextFeed = true;
        duplex.EmitProcessedCapture(new float[1600]);
        vad.EmitSpeechStarted();

        await returnedToWakeWord.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await assistant.StopAsync();

        Assert.Contains("State:Idle->Listening", events);
        Assert.Contains("State:Listening->Idle", events);
        Assert.Contains("Wake:ContinuousConversation->WaitingForWakeWord", events);
        Assert.DoesNotContain(events, static e => e.StartsWith("BargeIn:", StringComparison.Ordinal));
    }

    [Fact]
    public async Task ThinkingBargeIn_MinDurationMsZero_UsesDefault180MsThreshold()
    {
        var conversationEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var conversationCancelled = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var thinkingEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var interruptedToListening = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var duplex = new MinimalFakeDuplexAudioService();
        var vad = new FakeVadService();
        var asr = new FakeAsrService();
        var tts = new FakeTtsService();
        var conversation = new BlockingThinkingConversationSession(conversationEntered, conversationCancelled);
        using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
            .UseOptions(o =>
            {
                o.Listening.MinDurationMs = 0;
                o.Listening.MinRms = 0;
            })
            .UseAudio(duplex)
            .UseVad(vad)
            .UseAsr(asr)
            .UseConversation(conversation)
            .UseTts(tts)
            .AddBargeIn(new FakeDelayEstimatorFactory(), b =>
            {
                b.MinDurationMs = 0;
                b.MinRms = 0.03f;
            })
            .BuildForBenchmark(TimeProvider.System, new VoiceAssistantBenchmarkProbe(), playbackBargeInDetectorFactory: new StubBargeInDetectorFactory());

        int listeningTransitions = 0;
        assistant.StateChanged += (_, e) =>
        {
            if (e.To == AssistantState.Thinking)
                thinkingEntered.TrySetResult();
            else if (e.To == AssistantState.Listening && Interlocked.Increment(ref listeningTransitions) == 2)
                interruptedToListening.TrySetResult();
        };

        await assistant.StartAsync();

        // Turn 1: enter Thinking and hold conversation open.
        vad.EmitSpeechStarted();
        vad.EmitSpeaking(Enumerable.Repeat(0.2f, 1600).ToArray());
        vad.EmitSpeechEnded(TimeSpan.FromMilliseconds(100));
        await thinkingEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await conversationEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));

        // 80 ms (1280 samples @ 16 kHz) < 180 ms default: must NOT interrupt Thinking when MinDurationMs == 0.
        vad.EmitSpeechStarted();
        vad.EmitSpeaking(Enumerable.Repeat(0.2f, 1280).ToArray());
        vad.EmitSpeechEnded(TimeSpan.FromMilliseconds(80));
        await Task.Delay(150);
        Assert.Equal(AssistantState.Thinking, assistant.State);
        Assert.False(conversationCancelled.Task.IsCompleted);

        // 200 ms (3200 samples @ 16 kHz) >= 180 ms default: MUST interrupt Thinking.
        vad.EmitSpeechStarted();
        vad.EmitSpeaking(Enumerable.Repeat(0.2f, 3200).ToArray());
        await interruptedToListening.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await conversationCancelled.Task.WaitAsync(TimeSpan.FromSeconds(5));

        await assistant.StopAsync();
    }

    [Fact]
    public async Task EventPublisher_ConcurrentPreviewPublish_PreservesDirectStateChangeFifoOrderAndDrain()
    {
        var snapshots = new TurnStateStore();
        await using var events = new AssistantEventPublisher(new object(), snapshots, NullLogger.Instance, startWorker: true);
        var observedStates = new List<AssistantState>();
        events.StateChanged += (_, args) => observedStates.Add(args.To);

        using var previewCts = new CancellationTokenSource();
        Task backgroundPreview = Task.Run(() =>
        {
            while (!previewCts.IsCancellationRequested)
                events.PublishUserSpeaking(new UserSpeakingEventArgs { Text = "并发预览" });
        });

        try
        {
            AssistantState[] expected =
            [
                AssistantState.Listening,
                AssistantState.Recognizing,
                AssistantState.Thinking,
                AssistantState.Speaking,
                AssistantState.Idle,
            ];
            for (int round = 0; round < 4; round++)
            {
                foreach (AssistantState next in expected)
                    events.PublishStateChanged(AssistantState.Idle, next);
            }

            await events.DrainAsync().WaitAsync(TimeSpan.FromSeconds(5));
            Assert.Equal(expected.Length * 4, observedStates.Count);
            for (int i = 0; i < observedStates.Count; i++)
                Assert.Equal(expected[i % expected.Length], observedStates[i]);
        }
        finally
        {
            previewCts.Cancel();
            await backgroundPreview.WaitAsync(TimeSpan.FromSeconds(5));
        }
    }

    [Fact]
    public void VoiceAssistantBuilder_WithBargeIn_UsesDedicatedDetectorLoggerCategory()
    {
        var loggerFactory = new RecordingLoggerFactory();
        var duplex = new MinimalFakeDuplexAudioService();
        using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
            .UseLoggerFactory(loggerFactory)
            .UseAudio(duplex)
            .UseVad(new FakeVadService())
            .UseAsr(new FakeAsrService())
            .UseConversation(new FakeConversationSession())
            .UseTts(new FakeTtsService())
            .AddBargeIn(new FakeDelayEstimatorFactory())
            .BuildForBenchmark(TimeProvider.System, new VoiceAssistantBenchmarkProbe(), playbackBargeInDetectorFactory: new StubBargeInDetectorFactory());

        Assert.NotNull(assistant);
        Assert.Contains(loggerFactory.Categories, static name => name.Contains("RenderAwarePlaybackBargeInDetector", StringComparison.Ordinal));
    }

    [Fact]
    public async Task CancelledResponse_OnNonBargeInAssistant_ReopensInputGateAndAllowsNextTurn()
    {
        var record = new FakeAudioRecordService();
        var play = new FakeAudioPlayService();
        var vad = new FakeVadService();
        var asr = new FakeAsrService { ResultText = "第一句" };
        var conversation = new CancelFirstTurnConversationSession();
        var tts = new FakeTtsService();

        var firstIdle = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        var secondReply = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
        bool sawThinking = false;

        using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
            .UseOptions(o =>
            {
                o.Listening.MinDurationMs = 0;
                o.Listening.MinRms = 0;
            })
            .UseAudio(record, play)
            .UseVad(vad)
            .UseAsr(asr)
            .UseConversation(conversation)
            .UseTts(tts)
            .Build();

        assistant.StateChanged += (_, e) =>
        {
            if (e.To == AssistantState.Thinking)
                sawThinking = true;
            if (sawThinking && e.From == AssistantState.Thinking && e.To == AssistantState.Idle)
                firstIdle.TrySetResult(true);
        };
        assistant.AssistantReplied += (_, e) => secondReply.TrySetResult(e.Text);

        await assistant.StartAsync();

        // Turn 1: ends in OperationCanceledException inside ConversationSession while InputGate is closed.
        float[] voiced = new float[1600];
        Array.Fill(voiced, 0.2f);
        vad.EmitSpeechStarted();
        vad.EmitSpeaking(voiced);
        vad.EmitSpeechEnded(TimeSpan.FromMilliseconds(100));

        await firstIdle.Task.WaitAsync(TimeSpan.FromSeconds(5));

        // Verify InputGate reopened by driving Turn 2 audio through the capture pipeline (InputGate -> VAD).
        int vadFeedBefore = vad.PredictCount;
        record.EmitData(voiced);
        Assert.True(vad.PredictCount > vadFeedBefore, "InputGate remained closed after cancelled response returned to Idle.");

        asr.ResultText = "第二句";
        vad.EmitSpeechStarted();
        vad.EmitSpeaking(voiced);
        vad.EmitSpeechEnded(TimeSpan.FromMilliseconds(100));

        string reply = await secondReply.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.Equal("恢复正常。", reply);
        await assistant.StopAsync();
    }

    [Fact]
    public async Task BackgroundResponse_OnNonBargeInAssistant_ClosesInputGateDuringPlaybackAndReopensOnIdle()
    {
        var record = new FakeAudioRecordService();
        var play = new FakeAudioPlayService();
        var vad = new FakeVadService();
        var asr = new FakeAsrService();
        var conversation = new BackgroundMessageConversationSession();
        var tts = new GatedTtsService();

        var enteredSpeaking = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        var returnedIdle = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        var replied = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);

        using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
            .UseAudio(record, play)
            .UseVad(vad)
            .UseAsr(asr)
            .UseConversation(conversation)
            .UseTts(tts)
            .Build();

        assistant.StateChanged += (_, e) =>
        {
            if (e.To == AssistantState.Speaking)
                enteredSpeaking.TrySetResult(true);
            if (e.From == AssistantState.Speaking && e.To == AssistantState.Idle)
                returnedIdle.TrySetResult(true);
        };
        assistant.AssistantReplied += (_, e) => replied.TrySetResult(e.Text);

        await assistant.StartAsync();

        conversation.PublishBackground("后台任务已完成。");
        await enteredSpeaking.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await tts.SynthesisStarted.WaitAsync(TimeSpan.FromSeconds(5));

        float[] voiced = new float[1600];
        Array.Fill(voiced, 0.2f);
        int vadFeedDuringSpeaking = vad.PredictCount;
        record.EmitData(voiced);
        Assert.Equal(vadFeedDuringSpeaking, vad.PredictCount);

        tts.ReleaseSynthesis();
        string reply = await replied.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.Equal("后台任务已完成。", reply);
        await returnedIdle.Task.WaitAsync(TimeSpan.FromSeconds(5));

        int vadFeedAfterIdle = vad.PredictCount;
        record.EmitData(voiced);
        Assert.True(vad.PredictCount > vadFeedAfterIdle, "InputGate should reopen after background playback returns to Idle.");
        await assistant.StopAsync();
    }

    private sealed class BackgroundMessageConversationSession
        : Conversation.Abstractions.IConversationSession,
          Conversation.Abstractions.IConversationBackgroundOutput
    {
        private readonly System.Threading.Channels.Channel<Conversation.Abstractions.ConversationBackgroundMessage> _channel =
            System.Threading.Channels.Channel.CreateUnbounded<Conversation.Abstractions.ConversationBackgroundMessage>();

        public string ConversationId => "bg-gate-test";

        public Task StartAsync(CancellationToken cancellationToken = default) => Task.CompletedTask;

        public Task StopAsync()
        {
            _channel.Writer.TryComplete();
            return Task.CompletedTask;
        }

        public void PublishBackground(string text)
            => _channel.Writer.TryWrite(new Conversation.Abstractions.ConversationBackgroundMessage(Guid.NewGuid(), ConversationId, Guid.NewGuid(), text));

        public async IAsyncEnumerable<Conversation.Abstractions.ConversationEvent> StreamAsync(
            Conversation.Abstractions.ConversationRequest request,
            [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            await Task.Yield();
            yield return new Conversation.Abstractions.ConversationCompleted(string.Empty);
        }

        public IAsyncEnumerable<Conversation.Abstractions.ConversationBackgroundMessage> ReadBackgroundMessagesAsync(
            CancellationToken cancellationToken = default) => _channel.Reader.ReadAllAsync(cancellationToken);

        public ValueTask DisposeAsync()
        {
            _channel.Writer.TryComplete();
            return ValueTask.CompletedTask;
        }
    }

    private sealed class GatedTtsService : VoiceBox.Core.Services.TTSService.IStreamTTSService
    {
        private readonly TaskCompletionSource _started = new(TaskCreationOptions.RunContinuationsAsynchronously);
        private readonly TaskCompletionSource _release = new(TaskCreationOptions.RunContinuationsAsynchronously);

        public int OutputSampleRate => 16000;
        public int OutputChannels => 1;
        public Task SynthesisStarted => _started.Task;

        public void ReleaseSynthesis() => _release.TrySetResult();

        public IReadOnlyList<VoiceBox.Core.Services.TTSService.Models.TtsVoice> ListVoices() =>
            [new VoiceBox.Core.Services.TTSService.Models.TtsVoice { Name = "test" }];

        public VoiceBox.Core.Services.TTSService.Models.TtsVoice? GetDefaultVoice() => new VoiceBox.Core.Services.TTSService.Models.TtsVoice { Name = "test" };

        public Task<VoiceBox.Core.Services.TTSService.Models.TtsResult> GetAudioAsync(
            string text,
            VoiceBox.Core.Services.TTSService.Models.TtsSynthesisOptions? options = null,
            CancellationToken ct = default) => Task.FromResult(new VoiceBox.Core.Services.TTSService.Models.TtsResult
        {
            Samples = new float[320],
            SampleRate = OutputSampleRate,
            Channels = OutputChannels,
            Voice = "test",
        });

        public async IAsyncEnumerable<VoiceBox.Core.Services.TTSService.Models.TtsAudioChunk> GetStreamAudioAsync(
            string text,
            VoiceBox.Core.Services.TTSService.Models.TtsSynthesisOptions? options = null,
            [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken ct = default)
        {
            _started.TrySetResult();
            await _release.Task.WaitAsync(ct).ConfigureAwait(false);
            float[] samples = new float[320];
            yield return new VoiceBox.Core.Services.TTSService.Models.TtsAudioChunk
            {
                Samples = samples,
                SampleRate = OutputSampleRate,
                Channels = OutputChannels,
                IsFinal = true,
                EmittedSeconds = samples.Length / (double)OutputSampleRate,
            };
        }

        public void Dispose() { }
    }

    private sealed class BlockingThinkingConversationSession(
        TaskCompletionSource entered,
        TaskCompletionSource cancelled) : Conversation.Abstractions.IConversationSession
    {
        public string ConversationId => "blocking-thinking";

        public async IAsyncEnumerable<Conversation.Abstractions.ConversationEvent> StreamAsync(
            Conversation.Abstractions.ConversationRequest request,
            [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            entered.TrySetResult();
            try
            {
                await Task.Delay(Timeout.InfiniteTimeSpan, cancellationToken);
            }
            catch (OperationCanceledException)
            {
                cancelled.TrySetResult();
                throw;
            }

            yield break;
        }

        public ValueTask DisposeAsync() => ValueTask.CompletedTask;
    }

    private sealed class CancelFirstTurnConversationSession : Conversation.Abstractions.IConversationSession
    {
        private int _turnCount;

        public string ConversationId => "cancel-first";

        public async IAsyncEnumerable<Conversation.Abstractions.ConversationEvent> StreamAsync(
            Conversation.Abstractions.ConversationRequest request,
            [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            await Task.Yield();
            if (Interlocked.Increment(ref _turnCount) == 1)
                throw new OperationCanceledException("Simulated provider cancellation.");

            yield return new Conversation.Abstractions.ConversationTextDelta("恢复正常。");
            yield return new Conversation.Abstractions.ConversationCompleted("恢复正常。");
        }

        public ValueTask DisposeAsync() => ValueTask.CompletedTask;
    }

    private sealed class FailingStartAsrService : IStreamASRService
    {
        public Task<SessionInfo> StartSessionAsync(CancellationToken ct = default) => throw new InvalidOperationException("Simulated ASR startup failure.");
        public void FeedAudio(string sessionId, ReadOnlySpan<float> audioData) { }
        public async IAsyncEnumerable<AsrResult> GetStreamResultAsync(string sessionId, [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken ct = default) { await Task.CompletedTask; yield break; }
        public Task<AsrResult?> FinishSessionAsync(string sessionId, CancellationToken ct = default) => Task.FromResult<AsrResult?>(null);
        public Task CancelSessionAsync(string sessionId, CancellationToken ct = default) => Task.CompletedTask;
        public void Dispose() { }
    }

    private sealed class FakeWakeupService : IWakeupService
    {
        public bool EmitOnNextFeed { get; set; }
        public bool IsListening { get; private set; }
        public event EventHandler<WakeupEventArgs>? OnWakeup;
        public void Start() => IsListening = true;
        public void Stop() => IsListening = false;
        public void FeedAudio(ReadOnlySpan<float> audioData)
        {
            if (EmitOnNextFeed)
            {
                EmitOnNextFeed = false;
                OnWakeup?.Invoke(this, new WakeupEventArgs("你好小智", 95, 50, 400, 0));
            }
        }
        public void Dispose() { }
    }

    private sealed class StubBargeInDetectorFactory : IPlaybackBargeInDetectorFactory
    {
        public IPlaybackBargeInDetector Create() => new StubBargeInDetector();
    }

    private sealed class StubBargeInDetector : IPlaybackBargeInDetector
    {
        public DtdProcessBatch Push(
            in DuplexAudioFrame frame,
            RenderDelayHint? primaryAecDelay,
            bool decisionEnabled,
            bool echoLearningEnabled,
            bool qualityObservationEnabled = false) => default;
        public RenderAwareBargeInSnapshot GetSnapshot() => default;
        public BargeInDecision GetRecentDecision(TimeSpan window, int minDurationMs, float minRms) => default;
        public void ResetDecisionState() { }
        public void ResetStream() { }
        public void Dispose() { }
    }

    private sealed class RecordingLoggerFactory : ILoggerFactory
    {
        private readonly object _lock = new();
        private readonly List<string> _categories = [];

        public IReadOnlyList<string> Categories
        {
            get
            {
                lock (_lock)
                    return _categories.ToArray();
            }
        }

        public void AddProvider(ILoggerProvider provider) { }

        public ILogger CreateLogger(string categoryName)
        {
            lock (_lock)
                _categories.Add(categoryName);
            return NullLogger.Instance;
        }

        public void Dispose() { }
    }

    private sealed class MinimalFakeDuplexAudioService : IAudioDuplexService
    {
        public AudioOptionsBase Options { get; } = new TestAudioOptions();
        public bool IsRecording { get; private set; }
        public bool IsPlaying { get; private set; }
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

        public void EmitProcessedCapture(float[] audio)
        {
            var range = new CaptureRange(1, 1, 1, 0, audio.Length, 1);
            var frame = new ProcessedCaptureFrame(range, 16000, 1, audio, DelaySamples: 0, HasDiscontinuity: false);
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
        public Task StartAsync(int inputDeviceIndex = -1, int outputDeviceIndex = -1, CancellationToken cancellationToken = default) { IsRecording = true; return Task.CompletedTask; }
        public Task StopAsync(CancellationToken cancellationToken = default) { IsRecording = false; IsPlaying = false; return Task.CompletedTask; }
        public void Dispose() { }
    }
}
