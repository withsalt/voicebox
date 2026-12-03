using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Composition.Builder;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class TestAssistantHarness : IDisposable
{
    private readonly object _eventLock = new();
    private readonly List<string> _events = [];
    private TaskCompletionSource<bool> _idleAfterReply = new(TaskCreationOptions.RunContinuationsAsynchronously);
    private bool _replied;

    public FakeAudioRecordService Record { get; } = new();
    public FakeAudioPlayService Play { get; } = new();
    public FakeVadService Vad { get; } = new();
    public FakeAsrService Asr { get; } = new();
    public FakeConversationSession Conversation { get; } = new();
    public FakeTtsService Tts { get; } = new();
    public VoiceAssistant Assistant { get; }

    public TestAssistantHarness(Action<VoiceAssistantOptions>? configureOptions = null)
    {
        VoiceAssistantBuilder builder = VoiceAssistant.CreateBuilder()
            .UseAudio(Record, Play)
            .UseVad(Vad)
            .UseAsr(Asr)
            .UseConversation(Conversation)
            .UseTts(Tts);

        if (configureOptions is not null)
            builder.UseOptions(configureOptions);

        Assistant = builder.Build();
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

    public Task WaitForIdleAfterReplyAsync(TimeSpan timeout) => _idleAfterReply.Task.WaitAsync(timeout);

    public void Dispose()
    {
        Assistant.Dispose();
    }

    private void AttachEvents(VoiceAssistant assistant)
    {
        assistant.StateChanged += (_, e) =>
        {
            RecordEvent($"State:{e.From}->{e.To}");
            if (_replied && e.To == AssistantState.Idle)
                _idleAfterReply.TrySetResult(true);
        };
        assistant.UserSpeaking += (_, e) => RecordEvent($"UserSpeaking:{e.Text}");
        assistant.UserSpoke += (_, e) => RecordEvent($"UserSpoke:{e.Text}");
        assistant.AssistantText += (_, e) => RecordEvent($"AssistantText:{e.Delta}");
        assistant.AssistantResponseGenerated += (_, e) => RecordEvent($"AssistantResponseGenerated:{e.Text}");
        assistant.AssistantReplied += (_, e) =>
        {
            RecordEvent($"AssistantReplied:{e.Text}");
            _replied = true;
        };
        assistant.Faulted += (_, e) => RecordEvent($"Faulted:{e.Component}");
    }

    private void RecordEvent(string entry)
    {
        lock (_eventLock)
            _events.Add(entry);
    }
}
