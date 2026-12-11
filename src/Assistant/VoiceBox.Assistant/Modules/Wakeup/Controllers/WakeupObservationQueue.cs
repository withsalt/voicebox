using VoiceBox.Assistant.Modules.Wakeup.Models;
using VoiceBox.Assistant.Runtime.Control;
using VoiceBox.Assistant.Runtime.Control.Models;
using VoiceBox.Assistant.Runtime.Control.Queues;

namespace VoiceBox.Assistant.Modules.Wakeup.Controllers;

/// <summary>
/// Data-plane ingress queue for wakeup observations. Capture callbacks admit typed decisions here
/// without allocating; the control consumer drains them in strict order.
/// </summary>
internal sealed class WakeupObservationQueue
{
    private const int ObservationCapacity = 8;

    private readonly ControlMailbox _mailbox;
    private readonly CorrelatedObservationQueue<WakeupAudioDecision> _observations;
    private long _nextObservationId;

    public WakeupObservationQueue(ControlMailbox mailbox)
    {
        _mailbox = mailbox ?? throw new ArgumentNullException(nameof(mailbox));
        _observations = new CorrelatedObservationQueue<WakeupAudioDecision>(
            mailbox,
            ObservationCapacity,
            "wakeup-data-plane",
            overflowCode: "VBX-CTRL-008",
            mismatchCode: "VBX-CTRL-009",
            mismatchMessageKey: "wakeup-operation-correlation");
    }

    public bool TryEnqueueObservation(WakeupAudioDecision decision)
    {
        long operationId = Interlocked.Increment(ref _nextObservationId);
        if (!_observations.TryWrite(operationId, decision, "wakeup-observation-overflow"))
            return false;

        return _mailbox.TryEnqueueCritical(ControlMessage.WakeupObserved(operationId));
    }

    public bool TryTake(long operationId, out WakeupAudioDecision decision) => _observations.TryTake(operationId, out decision);
}
