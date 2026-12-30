using VoiceBox.Assistant.Modules.Playback.Controllers;
using VoiceBox.Assistant.Modules.TurnBoundary.Controllers;
using VoiceBox.Assistant.Modules.Wakeup.Controllers;
using VoiceBox.Assistant.Runtime.Control.Contracts;
using VoiceBox.Assistant.Runtime.Lifecycle;
using VoiceBox.Assistant.Runtime.Publications.Dispatching;
using VoiceBox.Assistant.Runtime.Users;

namespace VoiceBox.Assistant.Composition.Wiring.Models;

/// <summary>
/// The finished collaborator set the public facade receives. It carries only what the facade
/// itself needs; every other collaborator is reachable solely through the object that owns it.
/// </summary>
internal sealed class VoiceAssistantCompositionServices
{
    public required AssistantLifecycle Lifecycle { get; init; }
    public required AssistantEventPublisher Events { get; init; }
    public required ITurnStateView TurnState { get; init; }
    public required SpeechBoundaryIngress SpeechBoundary { get; init; }
    public WakeupSessionGate? Wakeup { get; init; }
    public required SpeechPlaybackCoordinator SpeechPlayback { get; init; }
    public required UserSlotManager UserSlots { get; init; }
}
