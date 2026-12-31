using VoiceBox.Assistant.CoreDomain.State;

namespace VoiceBox.Assistant.Runtime.Context;

internal readonly struct ControlDequeueItem
{
    private ControlDequeueItem(
        ControlDequeueKind kind,
        ControlMessage message = default,
        bool trackInterruptionAdmission = false,
        TaskCompletionSource<ControlVerdict>? messageCompletion = null,
        TaskCompletionSource? barrierCompletion = null,
        AssistantFailure terminalFault = default)
    {
        Kind = kind;
        Message = message;
        TrackInterruptionAdmission = trackInterruptionAdmission;
        MessageCompletion = messageCompletion;
        BarrierCompletion = barrierCompletion;
        TerminalFault = terminalFault;
    }

    public ControlDequeueKind Kind { get; }

    public ControlMessage Message { get; }

    public bool TrackInterruptionAdmission { get; }

    public TaskCompletionSource<ControlVerdict>? MessageCompletion { get; }

    public TaskCompletionSource? BarrierCompletion { get; }

    public AssistantFailure TerminalFault { get; }

    public static ControlDequeueItem Stop => new(ControlDequeueKind.Stop);

    public static ControlDequeueItem ForTerminalFault(AssistantFailure failure) => new(ControlDequeueKind.TerminalFault, terminalFault: failure);

    public static ControlDequeueItem ForCritical(ControlMessage message, bool trackInterruptionAdmission)
        => new(ControlDequeueKind.Critical, message: message, trackInterruptionAdmission: trackInterruptionAdmission);

    public static ControlDequeueItem ForNormalMessage(ControlMessage message, TaskCompletionSource<ControlVerdict> completion)
        => new(ControlDequeueKind.NormalMessage, message: message, messageCompletion: completion);

    public static ControlDequeueItem ForBarrier(TaskCompletionSource completion)
        => new(ControlDequeueKind.Barrier, barrierCompletion: completion);
}
