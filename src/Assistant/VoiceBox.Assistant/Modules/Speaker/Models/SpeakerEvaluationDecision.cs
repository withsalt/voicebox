namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>
/// Closed decision value returned by <see cref="Policies.SpeakerDecisionPolicy"/>. Constrained
/// factory entry points prevent contradictory combinations such as a terminal decision requesting
/// additional inference.
/// </summary>
internal readonly record struct SpeakerEvaluationDecision
{
    public SpeakerEvaluationDecisionKind Kind { get; init; }
    public SpeakerVerificationStatus Status { get; init; }
    public SpeakerVerificationReason Reason { get; init; }
    public int RequiredMatches { get; init; }
    public bool HighConfidenceMatch { get; init; }
    public bool UsedStrongUpstreamEvidence { get; init; }
    public bool UsedRecentOwnerPrior { get; init; }
    public SpeakerSampleRange SupportingRange { get; init; }
    public long PriorEvidenceEnd { get; init; }
    public SpeakerWindowScore ReportedScore { get; init; }
    public bool HasReportedScore { get; init; }
    public SpeakerSampleRange PendingWindow { get; init; }
    public bool IsExistingCandidateJob { get; init; }
    public SpeakerInferenceMode RequestedMode { get; init; }

    public float Score => HasReportedScore ? ReportedScore.Reported : 0f;

    public static SpeakerEvaluationDecision Match(
        SpeakerVerificationReason reason,
        int requiredMatches,
        SpeakerSampleRange supportingRange,
        long priorEvidenceEnd,
        SpeakerWindowScore score,
        bool highConfidence = false,
        bool usedStrongUpstream = false,
        bool usedRecentOwnerPrior = false)
        => new()
        {
            Kind = SpeakerEvaluationDecisionKind.Final,
            Status = SpeakerVerificationStatus.Match,
            Reason = reason,
            RequiredMatches = requiredMatches,
            HighConfidenceMatch = highConfidence,
            UsedStrongUpstreamEvidence = usedStrongUpstream,
            UsedRecentOwnerPrior = usedRecentOwnerPrior,
            SupportingRange = supportingRange,
            PriorEvidenceEnd = priorEvidenceEnd,
            ReportedScore = score,
            HasReportedScore = true,
            PendingWindow = SpeakerSampleRange.Empty,
        };

    public static SpeakerEvaluationDecision Mismatch(
        SpeakerVerificationReason reason,
        int requiredMatches,
        SpeakerSampleRange supportingRange,
        SpeakerWindowScore score)
        => new()
        {
            Kind = SpeakerEvaluationDecisionKind.Final,
            Status = SpeakerVerificationStatus.Mismatch,
            Reason = reason,
            RequiredMatches = requiredMatches,
            SupportingRange = supportingRange,
            ReportedScore = score,
            HasReportedScore = true,
            PendingWindow = SpeakerSampleRange.Empty,
        };

    public static SpeakerEvaluationDecision InsufficientEvidence(
        SpeakerVerificationReason reason,
        int requiredMatches,
        bool hasReportedScore = false,
        SpeakerWindowScore score = default)
        => new()
        {
            Kind = SpeakerEvaluationDecisionKind.Final,
            Status = SpeakerVerificationStatus.InsufficientEvidence,
            Reason = reason,
            RequiredMatches = requiredMatches,
            SupportingRange = SpeakerSampleRange.Empty,
            ReportedScore = score,
            HasReportedScore = hasReportedScore,
            PendingWindow = SpeakerSampleRange.Empty,
        };

    public static SpeakerEvaluationDecision Unavailable(SpeakerVerificationReason reason, int requiredMatches)
        => new()
        {
            Kind = SpeakerEvaluationDecisionKind.Final,
            Status = SpeakerVerificationStatus.Unavailable,
            Reason = reason,
            RequiredMatches = requiredMatches,
            SupportingRange = SpeakerSampleRange.Empty,
            PendingWindow = SpeakerSampleRange.Empty,
        };

    public static SpeakerEvaluationDecision WaitForAudio(SpeakerVerificationReason reason)
        => new()
        {
            Kind = SpeakerEvaluationDecisionKind.WaitForAudio,
            Status = SpeakerVerificationStatus.Pending,
            Reason = reason,
            SupportingRange = SpeakerSampleRange.Empty,
            PendingWindow = SpeakerSampleRange.Empty,
        };

    public static SpeakerEvaluationDecision WaitForExistingInference(SpeakerSampleRange pendingWindow)
        => new()
        {
            Kind = SpeakerEvaluationDecisionKind.NeedsInference,
            Status = SpeakerVerificationStatus.Pending,
            Reason = SpeakerVerificationReason.WaitingForInference,
            SupportingRange = SpeakerSampleRange.Empty,
            PendingWindow = pendingWindow,
            IsExistingCandidateJob = true,
        };

    public static SpeakerEvaluationDecision ScheduleInference(SpeakerSampleRange requestedWindow, SpeakerInferenceMode mode = SpeakerInferenceMode.RawWindow)
        => new()
        {
            Kind = SpeakerEvaluationDecisionKind.NeedsInference,
            Status = SpeakerVerificationStatus.Pending,
            Reason = SpeakerVerificationReason.WaitingForInference,
            SupportingRange = SpeakerSampleRange.Empty,
            PendingWindow = requestedWindow,
            RequestedMode = mode,
        };
}
