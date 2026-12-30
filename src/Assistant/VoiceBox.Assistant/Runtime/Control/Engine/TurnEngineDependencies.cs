using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Diagnostics.Benchmarking;
using VoiceBox.Assistant.Modules.BargeIn.Controllers;
using VoiceBox.Assistant.Modules.BargeIn.Policies;
using VoiceBox.Assistant.Modules.Playback.Controllers;
using VoiceBox.Assistant.Modules.Recognition.Controllers;
using VoiceBox.Assistant.Modules.Response.Controllers;
using VoiceBox.Assistant.Modules.TurnBoundary.Controllers;
using VoiceBox.Assistant.Modules.Wakeup.Controllers;
using VoiceBox.Assistant.Realtime.Buffering;
using VoiceBox.Assistant.Runtime.Control.State;
using VoiceBox.Assistant.Runtime.Gates;
using VoiceBox.Assistant.Runtime.Lifecycle;
using VoiceBox.Assistant.Runtime.Lifecycle.Controllers;
using VoiceBox.Assistant.Runtime.Pipelines;
using VoiceBox.Assistant.Runtime.Publications.Dispatching;
using VoiceBox.Assistant.Runtime.Users;

namespace VoiceBox.Assistant.Runtime.Control.Engine;

internal sealed class TurnEngineDependencies
{
    public required ControlMailbox Mailbox { get; init; }
    public required AudioBuffer AudioBuffer { get; init; }
    public required TurnStateStore StateStore { get; init; }
    public required TurnSlots Slots { get; init; }
    public required AssistantLifecycle Lifecycle { get; init; }
    public required AssistantTaskSupervisor Tasks { get; init; }
    public required AssistantEventPublisher Events { get; init; }
    public required UserSlotManager UserSlots { get; init; }
    public required InputGate Gate { get; init; }
    public required RecognitionPipeline Recognition { get; init; }
    public required ResponseCoordinator Responses { get; init; }
    public required SpeechPlaybackCoordinator Playback { get; init; }
    public required PlaybackStartupGuard StartupGuard { get; init; }
    public required PlaybackTextEchoGuard EchoGuard { get; init; }
    public required SpeechCandidateOwner Candidates { get; init; }
    public required SpeechBoundaryIngress SpeechIngress { get; init; }
    public required CaptureConversationPipeline CapturePipeline { get; init; }
    public required VadSpeakerGate SpeakerGate { get; init; }
    public required BargeInDataPlaneController BargeInDataPlane { get; init; }
    public required BargeInDecisionJournal Journal { get; init; }
    public required VoiceAssistantOptions Options { get; init; }
    public required bool IdentityRequired { get; init; }
    public required ILogger Logger { get; init; }
    public NearEndCoordinator? NearEnd { get; init; }
    public WakeupSessionGate? Wakeup { get; init; }
    public VoiceAssistantBenchmarkProbe? BenchmarkProbe { get; init; }
}
