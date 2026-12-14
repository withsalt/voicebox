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
        public DtdProcessBatch Push(in DuplexAudioFrame frame, RenderDelayHint? primaryAecDelay, bool decisionEnabled, bool echoLearningEnabled) => default;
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
