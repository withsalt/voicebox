using VoiceBox.Assistant.Modules.Speaker.Models;

namespace VoiceBox.Assistant.Modules.BargeIn.Models;

/// <summary>
/// One confirmation transaction. The lease carries every identity the data plane needs to accept
/// or discard a late commit: operation id, candidate, owner turn and the closed capture-start
/// descriptor (ready pre-roll snapshot or pending plan).
/// </summary>
internal readonly record struct NearEndConfirmationLease(
    long OperationId,
    SpeakerCandidateId CandidateId,
    long OwnerTurnId,
    NearEndCaptureStart CaptureStart,
    BargeInDecision Decision,
    bool EndpointVadCandidate,
    bool IdentityRequired,
    bool IdentityAuthorized,
    SpeakerVerificationResult SpeakerResult)
{
    public ActiveNearEndPreRollSelection Selection => CaptureStart.Selection;

    public IReadOnlyList<float[]> InitialAudio => CaptureStart.InitialAudio;

    public NearEndCapturePlan CapturePlan => CaptureStart.Plan;
}
