using VoiceBox.Assistant.Modules.Playback.Controllers;
using VoiceBox.Assistant.Modules.Recognition.Controllers;
using VoiceBox.Assistant.Modules.TurnBoundary.Controllers;
using VoiceBox.Assistant.Modules.Wakeup.Contracts;
using VoiceBox.Assistant.Runtime.Control.Contracts;
using VoiceBox.Assistant.Runtime.Lifecycle.Controllers;
using VoiceBox.Assistant.Runtime.Publications.Dispatching;
using VoiceBox.Assistant.Runtime.TurnContext;

namespace VoiceBox.Assistant.Composition.Wiring.Models;

/// <summary>
/// The finished collaborator set the Runtime facade receives. It carries only what the facade
/// itself needs; every other collaborator is reachable solely through the object that owns it.
/// </summary>
internal sealed class AssistantRuntimeCompositionServices
{
    public required AssistantRuntimeLifecycle Lifecycle { get; init; }
    public required AssistantEventDispatcher Events { get; init; }
    public required ITurnStateView TurnState { get; init; }
    public required SpeechBoundaryIngress SpeechBoundary { get; init; }
    public required TurnContextStore TurnContexts { get; init; }
    public required RecognitionTurnCoordinator Recognition { get; init; }
    public IWakeupModule? Wakeup { get; init; }
    public required PlaybackModule SpeechPlayback { get; init; }
}
