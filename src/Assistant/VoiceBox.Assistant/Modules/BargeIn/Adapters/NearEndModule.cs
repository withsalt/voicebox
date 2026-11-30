using VoiceBox.Assistant.Modules.BargeIn.Buffering;
using VoiceBox.Assistant.Modules.BargeIn.Controllers;
using VoiceBox.Assistant.Modules.BargeIn.State;

namespace VoiceBox.Assistant.Modules.BargeIn.Adapters;

/// <summary>
/// One composed near-end module: its data plane plus the internal state owners. State-machine
/// invariant tests drive those owners directly without reflection.
/// </summary>
internal sealed class NearEndModule
{
    public required NearEndDataPlane DataPlane { get; init; }

    public required NearEndTimelineBuffer Timeline { get; init; }

    public required NearEndEndpointTracker Endpoint { get; init; }

    public required NearEndCandidateStateMachine Candidate { get; init; }

    public required NearEndCaptureStateMachine Capture { get; init; }

    public required NearEndConfirmationJournal Journal { get; init; }
}
