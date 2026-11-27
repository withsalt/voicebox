using System.Diagnostics;
using VoiceBox.Assistant.Modules.Wakeup.Models;
using VoiceBox.Assistant.Runtime.Control.Controllers;
using VoiceBox.Assistant.Runtime.Control.Models;
using VoiceBox.Assistant.Runtime.Control.Queues;

namespace VoiceBox.Assistant.Modules.Wakeup.Controllers;

/// <summary>
/// Data-plane ingress queue for wakeup observations. Capture callbacks admit typed decisions here
/// without allocating or touching the TurnKernel; the control-plane <c>WakeupHandler</c> drains
/// them on the single control consumer.
/// </summary>
internal sealed class WakeupObservationQueue
{
    private const int ObservationCapacity = 8;

    private readonly AssistantControlIngress _ingress;
    private readonly CorrelatedObservationQueue<WakeupAudioDecision> _observations;
    private long _nextObservationId;

    public WakeupObservationQueue(AssistantControlIngress ingress)
    {
        _ingress = ingress ?? throw new ArgumentNullException(nameof(ingress));
        _observations = new CorrelatedObservationQueue<WakeupAudioDecision>(
            ingress,
            ObservationCapacity,
            "wakeup-data-plane",
            overflowCode: "VBX-CTRL-008",
            mismatchCode: "VBX-CTRL-009",
            mismatchMessageKey: "wakeup-operation-correlation");
    }

    /// <summary>Admits a wakeup observation from the capture callback. Allocation-free and non-blocking.</summary>
    public bool TryEnqueueObservation(WakeupAudioDecision decision)
    {
        long operationId = Interlocked.Increment(ref _nextObservationId);
        if (!_observations.TryWrite(operationId, decision, "wakeup-observation-overflow"))
            return false;

        return _ingress.TryEnqueueCritical(AssistantSignal.WakeupObserved(operationId), Stopwatch.GetTimestamp(), AssistantSignalSource.CaptureCallback, out _);
    }

    public bool TryTake(long operationId, out WakeupAudioDecision decision) => _observations.TryTake(operationId, out decision);
}
