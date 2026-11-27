using VoiceBox.Assistant.Runtime.Control.Models;

namespace VoiceBox.Assistant.Runtime.Control.Models;

/// <summary>
/// Control-loop handler outcome returned to <see cref="Controllers.AssistantControlLoopRouter"/>
/// so producer signal completion happens uniformly after all handler Apply/compensation steps.
/// </summary>
internal readonly record struct ControlSignalOutcome(bool Accepted, bool StateChanged, long PublicationSequence)
{
    public static ControlSignalOutcome AcceptedOnly => new(true, false, 0);

    public static ControlSignalOutcome Rejected => new(false, false, 0);

    public static ControlSignalOutcome FromKernel(KernelCommitResult kernel) => new(kernel.Accepted, kernel.StateChanged, kernel.PublicationSequence);

    public AssistantControlSignalResult ToSignalResult() => new(Accepted, StateChanged, PublicationSequence);
}
