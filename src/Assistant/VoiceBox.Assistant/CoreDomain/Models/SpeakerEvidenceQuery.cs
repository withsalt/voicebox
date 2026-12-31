namespace VoiceBox.Assistant.CoreDomain.Models;

internal readonly record struct SpeakerEvidenceQuery(
    SpeakerVerificationPurpose Purpose,
    long StreamEpoch,
    long CandidateStartSample,
    long CandidateEndSampleExclusive,
    bool InputComplete = false,
    long FocusStartSample = 0,
    long FocusEndSampleExclusive = 0,
    bool StrongUpstreamEvidence = false,
    SpeakerCandidateId CandidateId = default,
    long OwnerTurnId = 0)
{
    public bool HasFocusInterval => FocusEndSampleExclusive > FocusStartSample;
}
