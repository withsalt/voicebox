namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>
/// Immutable outcome of evaluating or asynchronously waiting on one versioned speaker candidate.
/// </summary>
internal readonly record struct SpeakerCandidateEvaluation(
    long Generation,
    long OwnerTurnId,
    SpeakerEvidenceQuery Query,
    SpeakerVerificationResult Result,
    TimeSpan RemainingInferenceBudget);
