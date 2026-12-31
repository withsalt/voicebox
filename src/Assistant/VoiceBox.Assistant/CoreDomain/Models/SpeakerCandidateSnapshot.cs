namespace VoiceBox.Assistant.CoreDomain.Models;

/// <summary>声纹候选会话在指定代次下的只读快照。</summary>
internal readonly record struct SpeakerCandidateSnapshot(
    long Generation,
    SpeakerCandidateId CandidateId,
    long OwnerTurnId,
    long StreamEpoch,
    long StartSample,
    long EndSampleExclusive,
    SpeakerVerificationResult LastResult)
{
    public bool HasRange => StreamEpoch > 0 && EndSampleExclusive > StartSample;
}
