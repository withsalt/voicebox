using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;

namespace VoiceBox.Assistant.Hosting.Diagnostics;

/// <summary>
/// Read-only runtime status view for hosted <see cref="VoiceAssistant"/> instances.
/// </summary>
public sealed class VoiceAssistantRuntimeInfo
{
    private readonly VoiceAssistant _assistant;
    private string _lifecycleState = "Created";

    internal VoiceAssistantRuntimeInfo(VoiceAssistant assistant)
        => _assistant = assistant ?? throw new ArgumentNullException(nameof(assistant));

    public string LifecycleState => Volatile.Read(ref _lifecycleState);

    public AssistantState TurnState => _assistant.State;

    public AssistantWakeMode WakeMode => _assistant.WakeMode;

    internal void SetLifecycleState(string state) => Volatile.Write(ref _lifecycleState, state);
}
