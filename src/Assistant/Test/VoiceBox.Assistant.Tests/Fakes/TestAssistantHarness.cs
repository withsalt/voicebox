using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Composition.Builder;
using VoiceBox.Assistant.Diagnostics.Benchmarking;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Contracts;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class TestAssistantHarness : IDisposable
{
    private readonly object _eventLock = new();
    private readonly List<string> _events = [];
    private readonly List<AssistantFaultedEventArgs> _faults = [];
    private readonly List<(AssistantState Target, TaskCompletionSource<bool> Tcs)> _stateWaiters = [];
    private TaskCompletionSource<bool> _idleAfterReply = new(TaskCreationOptions.RunContinuationsAsynchronously);
    private bool _replied;

    public FakeAudioRecordService Record { get; } = new();
    public FakeAudioPlayService Play { get; } = new();
    public FakeAudioDuplexService? Duplex { get; }
    public FakeVadService Vad { get; } = new();
    public FakeAsrService Asr { get; } = new();
    public FakeConversationSession Conversation { get; } = new();
    public FakeTtsService Tts { get; } = new();
    public FakeWakeupService? Wakeup { get; }
    public VoiceAssistantBenchmarkProbe? Probe { get; }
    public VoiceAssistant Assistant { get; }

    public TestAssistantHarness(Action<VoiceAssistantOptions>? configureOptions = null)
        : this(useDuplex: false, enableWakeup: false, configureOptions: configureOptions)
    {
    }

    public TestAssistantHarness(
        bool useDuplex,
        bool enableWakeup = false,
        TimeProvider? timeProvider = null,
        IPlaybackBargeInDetectorFactory? bargeInDetectorFactory = null,
        Action<VoiceAssistantBargeInOptions>? configureBargeIn = null,
        Action<VoiceAssistantOptions>? configureOptions = null)
    {
        VoiceAssistantBuilder builder = VoiceAssistant.CreateBuilder();
        if (useDuplex)
        {
            Duplex = new FakeAudioDuplexService();
            builder.UseAudio(Duplex);
            Vad.WriteAudioToPipeline = Duplex.EmitProcessedCapture;
        }
        else
        {
            builder.UseAudio(Record, Play);
            Vad.WriteAudioToPipeline = samples => Record.EmitData(samples);
        }

        builder.UseVad(Vad).UseAsr(Asr).UseConversation(Conversation).UseTts(Tts);

        if (enableWakeup)
        {
            Wakeup = new FakeWakeupService();
            builder.AddWakeup(Wakeup);
        }

        if (bargeInDetectorFactory is not null || configureBargeIn is not null)
            builder.AddBargeIn(new FakeDelayEstimatorFactory(), configureBargeIn);

        if (configureOptions is not null)
            builder.UseOptions(configureOptions);

        if (timeProvider is not null || bargeInDetectorFactory is not null)
        {
            Probe = new VoiceAssistantBenchmarkProbe();
            Assistant = builder.BuildForBenchmark(timeProvider ?? TimeProvider.System, Probe, playbackBargeInDetectorFactory: bargeInDetectorFactory);
        }
        else
        {
            Assistant = builder.Build();
        }

        AttachEvents(Assistant);
    }

    public IReadOnlyList<string> Events
    {
        get
        {
            lock (_eventLock)
                return _events.ToArray();
        }
    }

    public IReadOnlyList<AssistantFaultedEventArgs> Faults
    {
        get
        {
            lock (_eventLock)
                return _faults.ToArray();
        }
    }

    public void EmitVadUtterance(int samples = 3200, float amplitude = 0.25f)
    {
        float[] speech = new float[samples];
        for (int i = 0; i < samples; i++)
            speech[i] = amplitude * MathF.Sin(i * 0.08f);
        Vad.EmitSpeechStarted();
        Vad.EmitSpeaking(speech);
        Vad.EmitSpeechEnded(TimeSpan.FromMilliseconds(samples * 1000.0 / 16000.0));
    }

    public Task WaitForIdleAfterReplyAsync(TimeSpan timeout) => _idleAfterReply.Task.WaitAsync(timeout);

    public Task WaitForStateAsync(AssistantState target, TimeSpan timeout)
    {
        TaskCompletionSource<bool> tcs;
        lock (_eventLock)
        {
            if (Assistant.State == target)
                return Task.CompletedTask;
            tcs = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            _stateWaiters.Add((target, tcs));
        }

        return tcs.Task.WaitAsync(timeout);
    }

    public void Dispose()
    {
        Assistant.Dispose();
    }

    private void AttachEvents(VoiceAssistant assistant)
    {
        assistant.StateChanged += (_, e) =>
        {
            lock (_eventLock)
            {
                _events.Add($"State:{e.From}->{e.To}");
                if (_replied && e.To == AssistantState.Idle)
                    _idleAfterReply.TrySetResult(true);
                for (int i = _stateWaiters.Count - 1; i >= 0; i--)
                {
                    if (_stateWaiters[i].Target == e.To)
                    {
                        _stateWaiters[i].Tcs.TrySetResult(true);
                        _stateWaiters.RemoveAt(i);
                    }
                }
            }
        };
        assistant.UserSpeaking += (_, e) => RecordEvent($"UserSpeaking:{e.Text}");
        assistant.UserSpoke += (_, e) => RecordEvent($"UserSpoke:{e.Text}");
        assistant.AssistantText += (_, e) => RecordEvent($"AssistantText:{e.Delta}");
        assistant.AssistantResponseGenerated += (_, e) => RecordEvent($"AssistantResponseGenerated:{e.Text}");
        assistant.AssistantReplied += (_, e) =>
        {
            lock (_eventLock)
            {
                _events.Add($"AssistantReplied:{e.Text}");
                _replied = true;
            }
        };
        assistant.Faulted += (_, e) =>
        {
            lock (_eventLock)
            {
                _events.Add($"Faulted:{e.Component}");
                _faults.Add(e);
            }
        };
    }

    private void RecordEvent(string entry)
    {
        lock (_eventLock)
            _events.Add(entry);
    }
}
