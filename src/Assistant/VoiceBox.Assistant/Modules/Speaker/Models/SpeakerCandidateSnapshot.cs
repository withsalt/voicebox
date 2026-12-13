namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>Point-in-time snapshot of an active speaker candidate captured under the session lock.</summary>
internal readonly record struct SpeakerCandidateSnapshot(
    long Generation,
    SpeakerCandidateId CandidateId,
    long OwnerTurnId,
    long StreamEpoch,
    long StartSample,
    long EndSampleExclusive,
    SpeakerVerificationResult LastResult);
