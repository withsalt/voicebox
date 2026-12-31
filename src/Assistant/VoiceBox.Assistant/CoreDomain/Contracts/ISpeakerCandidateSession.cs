using VoiceBox.Assistant.CoreDomain.Models;

namespace VoiceBox.Assistant.CoreDomain.Contracts;

/// <summary>
/// 中性版本化声纹候选会话抽象。
/// Wakeup、SingleTalk、BargeIn 各自持有独立隔离的会话实例，通过 <see cref="ExecuteRetirement"/> 在锁外完成退役，
/// 彻底消除三者对 <c>Capabilities.Speaker</c> 内部实现与 <c>ISpeakerVerifier</c> 的跨能力依赖。
/// </summary>
internal interface ISpeakerCandidateSession
{
    bool IsActive { get; }

    SpeakerVerificationPurpose? ActivePurpose { get; }

    SpeakerCandidateId CandidateId { get; }

    long OwnerTurnId { get; }

    int EnrolledUserCount { get; }

    string? SingleEnrolledUserId { get; }

    Task? EvidenceChanged { get; }

    bool IsEnrolledUser(string userId);

    SpeakerCandidateId NewCandidateId();

    long Begin(SpeakerVerificationPurpose purpose, long ownerTurnId = 0);

    long BeginDeferred(SpeakerCandidateId candidateId, in SpeakerCandidateAnchor anchor, out SpeakerCandidateRetirement retirement);

    long UpsertAnchored(in SpeakerCandidateAnchor anchor);

    void Reset();

    SpeakerCandidateRetirement ResetDeferred(bool cancelCandidate = true);

    void ExecuteRetirement(in SpeakerCandidateRetirement retirement);

    bool TryCloseIfCurrent(long generation);

    bool IsCurrent(long generation);

    bool TryGetCurrentGeneration(out long generation);

    bool TryGetSnapshot(long generation, out SpeakerCandidateSnapshot snapshot);

    bool TryExtendRange(long generation, long streamEpoch, long endSampleExclusive, bool hasDiscontinuity, out bool invalidFrame);

    bool TryExtendContiguousRange(long generation, long streamEpoch, long startSample, long endSampleExclusive, out bool rangeInvalid);

    void MarkStrongUpstreamEvidence(long generation);

    void TryMarkInputComplete(long streamEpoch, long endSampleExclusive);

    bool TryCompleteInput(out long generation, out SpeakerVerificationPurpose purpose, out bool hasRange, out SpeakerEvidenceQuery query);

    bool TryEvaluate(long generation, out SpeakerCandidateEvaluation evaluation, bool enforceCompleteBudget = false);

    bool TryStartStreamingWait(
        long generation,
        Task updateSignal,
        TimeSpan initialRemaining,
        CancellationToken linkedToken,
        out Task<SpeakerCandidateEvaluation?> waitTask);

    bool TryStartCompletionWait(long generation, CancellationToken linkedToken, out Task<SpeakerCandidateEvaluation?> waitTask);
}
