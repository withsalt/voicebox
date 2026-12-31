using VoiceBox.Assistant.Capabilities.Playback.Controllers;
using VoiceBox.Assistant.CoreDomain.State;
using VoiceBox.Assistant.Runtime.Events;
using VoiceBox.Assistant.Runtime.Lifecycle;
using VoiceBox.Assistant.Runtime.Users;

namespace VoiceBox.Assistant.Composition.Wiring;

internal sealed class VoiceAssistantRuntimeServices
{
    public required RuntimeLifecycleManager Lifecycle { get; init; }

    public required AssistantEventDispatcher Events { get; init; }

    public required StateStore StateStore { get; init; }

    public required PlaybackCoordinator Playback { get; init; }

    public required UserSlotRegistry UserSlots { get; init; }
}
