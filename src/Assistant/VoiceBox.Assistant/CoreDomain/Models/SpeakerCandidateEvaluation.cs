namespace VoiceBox.Assistant.CoreDomain.Models;

/// <summary>声纹候选会话单次评估结果与剩余推理预算。</summary>
internal readonly record struct SpeakerCandidateEvaluation(
    long Generation,
    long OwnerTurnId,
    SpeakerEvidenceQuery Query,
    SpeakerVerificationResult Result,
    TimeSpan RemainingInferenceBudget);
