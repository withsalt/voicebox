using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.TurnBoundary.Models;
using VoiceBox.Assistant.Runtime.Control.Models;
using VoiceBox.Assistant.Runtime.Control.Queues;
using VoiceBox.Assistant.Runtime.Lifecycle;
using VoiceBox.Assistant.Runtime.Lifecycle.Controllers;

namespace VoiceBox.Assistant.Runtime.Control;

/// <summary>
/// Admits VAD speaker-gate verdicts to the control mailbox on behalf of <see cref="VadSpeakerGate"/>.
/// </summary>
internal sealed class VadSpeakerGateHost
{
    private const int ObservationCapacity = 8;

    private readonly ControlMailbox _mailbox;
    private readonly AssistantTaskSupervisor _tasks;
    private readonly AssistantLifecycle _lifecycle;
    private readonly object _submitLock = new();
    private readonly CorrelatedObservationQueue<VadSpeakerGateVerdict> _observations;

    public VadSpeakerGateHost(ControlMailbox mailbox, AssistantTaskSupervisor tasks, AssistantLifecycle lifecycle)
    {
        _mailbox = mailbox ?? throw new ArgumentNullException(nameof(mailbox));
        _tasks = tasks ?? throw new ArgumentNullException(nameof(tasks));
        _lifecycle = lifecycle ?? throw new ArgumentNullException(nameof(lifecycle));
        _observations = new CorrelatedObservationQueue<VadSpeakerGateVerdict>(
            mailbox,
            ObservationCapacity,
            "vad-speaker-data-plane",
            overflowCode: "VBX-CTRL-015",
            mismatchCode: "VBX-CTRL-017",
            mismatchMessageKey: "speaker-gate-observation-mismatch");
    }

    public CancellationToken RunToken => _lifecycle.Token;

    public bool IsRunCancelled => _lifecycle.IsCancelled;

    public long NextOperationId() => _mailbox.NextOperationId();

    public void Track(string taskName, Task task) => _tasks.Track(task, taskName, ownerTurnId: null);

    public void SubmitGateResolved(
        long operationId,
        SpeakerVerificationPurpose purpose,
        BargeInSpeakerGateStatus status,
        SpeakerVerificationStatus verificationStatus,
        TimeSpan? pendingSpeechEnd)
    {
        // Serialize paired writes to _observations and _mailbox._critical so concurrent threads
        // cannot invert observation/message order and trigger spurious VBX-CTRL-017 mismatches.
        lock (_submitLock)
        {
            if (!_observations.TryWrite(operationId, new VadSpeakerGateVerdict(purpose, status, verificationStatus, pendingSpeechEnd), "speaker-gate-observation-overflow"))
                return;

            _ = _mailbox.TryEnqueueCritical(ControlMessage.SpeakerGateResolved(operationId));
        }
    }

    public bool TryTakeObservation(long operationId, out SpeakerVerificationPurpose purpose, out BargeInSpeakerGateStatus status, out TimeSpan? pendingSpeechEnd)
        => TryTakeObservation(operationId, out purpose, out status, out _, out pendingSpeechEnd);

    public bool TryTakeObservation(
        long operationId,
        out SpeakerVerificationPurpose purpose,
        out BargeInSpeakerGateStatus status,
        out SpeakerVerificationStatus verificationStatus,
        out TimeSpan? pendingSpeechEnd)
    {
        purpose = default;
        status = default;
        verificationStatus = SpeakerVerificationStatus.Unavailable;
        pendingSpeechEnd = null;
        if (!_observations.TryTake(operationId, out VadSpeakerGateVerdict verdict))
            return false;

        purpose = verdict.Purpose;
        status = verdict.Status;
        verificationStatus = verdict.VerificationStatus;
        pendingSpeechEnd = verdict.PendingSpeechEnd;
        return true;
    }

    private readonly record struct VadSpeakerGateVerdict(
        SpeakerVerificationPurpose Purpose,
        BargeInSpeakerGateStatus Status,
        SpeakerVerificationStatus VerificationStatus,
        TimeSpan? PendingSpeechEnd);
}
