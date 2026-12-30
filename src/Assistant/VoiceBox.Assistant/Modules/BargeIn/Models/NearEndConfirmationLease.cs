using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Core.Services.AudioService.Buffering;

namespace VoiceBox.Assistant.Modules.BargeIn.Models;

/// <summary>
/// One confirmation transaction lease carrying operation id, candidate, owner turn, capture plan,
/// pre-roll selection, and initial <see cref="AudioSegment"/> coordinates with bound track generation.
/// </summary>
internal readonly record struct NearEndConfirmationLease(
    long OperationId,
    SpeakerCandidateId CandidateId,
    long OwnerTurnId,
    NearEndCapturePlan CapturePlan,
    ActiveNearEndPreRollSelection Selection,
    AudioSegment InitialSegment,
    long InitialTrackGeneration,
    BargeInDecision Decision,
    bool EndpointVadCandidate,
    bool IdentityRequired,
    bool IdentityAuthorized,
    SpeakerVerificationResult SpeakerResult)
{
    public bool IsReady => CapturePlan.Ready;
}
