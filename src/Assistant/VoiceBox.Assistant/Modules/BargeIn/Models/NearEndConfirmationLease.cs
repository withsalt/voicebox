using VoiceBox.Assistant.Modules.Speaker.Models;

namespace VoiceBox.Assistant.Modules.BargeIn.Models;

/// <summary>
/// One confirmation transaction lease carrying operation id, candidate, owner turn, capture plan,
/// pre-roll selection, and initial audio snapshot.
/// </summary>
internal readonly record struct NearEndConfirmationLease(
    long OperationId,
    SpeakerCandidateId CandidateId,
    long OwnerTurnId,
    NearEndCapturePlan CapturePlan,
    ActiveNearEndPreRollSelection Selection,
    IReadOnlyList<float[]> InitialAudio,
    BargeInDecision Decision,
    bool EndpointVadCandidate,
    bool IdentityRequired,
    bool IdentityAuthorized,
    SpeakerVerificationResult SpeakerResult)
{
    public bool IsReady => CapturePlan.Ready;
}
