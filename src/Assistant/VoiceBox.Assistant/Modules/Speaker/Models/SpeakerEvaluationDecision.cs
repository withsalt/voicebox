namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>
/// Closed decision value returned by <see cref="Policies.SpeakerDecisionPolicy"/>. Constrained
/// factory entry points prevent contradictory combinations such as a terminal decision requesting
/// additional inference.
/// </summary>
internal readonly record struct SpeakerEvaluationDecision
{
    private SpeakerEvaluationDecision(
        SpeakerEvaluationDecisionKind kind,
        SpeakerVerificationStatus status,
        SpeakerVerificationReason reason,
        int requiredMatches,
        bool highConfidenceMatch,
        bool usedStrongUpstreamEvidence,
        bool usedRecentOwnerPrior,
        SpeakerSampleRange supportingRange,
        long priorEvidenceEnd,
        SpeakerWindowScore reportedScore,
        bool hasReportedScore,
        SpeakerSampleRange pendingWindow,
        bool isExistingCandidateJob,
        bool isPrefixJob,
        SpeakerInferenceMode requestedMode)
    {
        Kind = kind;
        Status = status;
        Reason = reason;
        RequiredMatches = requiredMatches;
        HighConfidenceMatch = highConfidenceMatch;
        UsedStrongUpstreamEvidence = usedStrongUpstreamEvidence;
        UsedRecentOwnerPrior = usedRecentOwnerPrior;
        SupportingRange = supportingRange;
        PriorEvidenceEnd = priorEvidenceEnd;
        ReportedScore = reportedScore;
        HasReportedScore = hasReportedScore;
        PendingWindow = pendingWindow;
        IsExistingCandidateJob = isExistingCandidateJob;
        IsPrefixJob = isPrefixJob;
        RequestedMode = requestedMode;
    }

    public SpeakerEvaluationDecisionKind Kind { get; }
    public SpeakerVerificationStatus Status { get; }
    public SpeakerVerificationReason Reason { get; }
    public int RequiredMatches { get; }
    public bool HighConfidenceMatch { get; }
    public bool UsedStrongUpstreamEvidence { get; }
    public bool UsedRecentOwnerPrior { get; }
    public SpeakerSampleRange SupportingRange { get; }
    public long PriorEvidenceEnd { get; }
    public SpeakerWindowScore ReportedScore { get; }
    public bool HasReportedScore { get; }
    public SpeakerSampleRange PendingWindow { get; }
    public bool IsExistingCandidateJob { get; }
    public bool IsPrefixJob { get; }
    public SpeakerInferenceMode RequestedMode { get; }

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
        => new(
            SpeakerEvaluationDecisionKind.Final,
            SpeakerVerificationStatus.Match,
            reason,
            requiredMatches,
            highConfidence,
            usedStrongUpstream,
            usedRecentOwnerPrior,
            supportingRange,
            priorEvidenceEnd,
            score,
            hasReportedScore: true,
            SpeakerSampleRange.Empty,
            isExistingCandidateJob: false,
            isPrefixJob: false,
            SpeakerInferenceMode.RawWindow);

    public static SpeakerEvaluationDecision Mismatch(
        SpeakerVerificationReason reason,
        int requiredMatches,
        SpeakerSampleRange supportingRange,
        SpeakerWindowScore score)
        => new(
            SpeakerEvaluationDecisionKind.Final,
            SpeakerVerificationStatus.Mismatch,
            reason,
            requiredMatches,
            highConfidenceMatch: false,
            usedStrongUpstreamEvidence: false,
            usedRecentOwnerPrior: false,
            supportingRange,
            priorEvidenceEnd: 0,
            score,
            hasReportedScore: true,
            SpeakerSampleRange.Empty,
            isExistingCandidateJob: false,
            isPrefixJob: false,
            SpeakerInferenceMode.RawWindow);

    public static SpeakerEvaluationDecision InsufficientEvidence(
        SpeakerVerificationReason reason,
        int requiredMatches,
        bool hasReportedScore = false,
        SpeakerWindowScore score = default)
        => new(
            SpeakerEvaluationDecisionKind.Final,
            SpeakerVerificationStatus.InsufficientEvidence,
            reason,
            requiredMatches,
            highConfidenceMatch: false,
            usedStrongUpstreamEvidence: false,
            usedRecentOwnerPrior: false,
            SpeakerSampleRange.Empty,
            priorEvidenceEnd: 0,
            score,
            hasReportedScore: hasReportedScore,
            SpeakerSampleRange.Empty,
            isExistingCandidateJob: false,
            isPrefixJob: false,
            SpeakerInferenceMode.RawWindow);

    public static SpeakerEvaluationDecision Unavailable(SpeakerVerificationReason reason, int requiredMatches)
        => new(
            SpeakerEvaluationDecisionKind.Final,
            SpeakerVerificationStatus.Unavailable,
            reason,
            requiredMatches,
            highConfidenceMatch: false,
            usedStrongUpstreamEvidence: false,
            usedRecentOwnerPrior: false,
            SpeakerSampleRange.Empty,
            priorEvidenceEnd: 0,
            default,
            hasReportedScore: false,
            SpeakerSampleRange.Empty,
            isExistingCandidateJob: false,
            isPrefixJob: false,
            SpeakerInferenceMode.RawWindow);

    public static SpeakerEvaluationDecision WaitForAudio(SpeakerVerificationReason reason)
        => new(
            SpeakerEvaluationDecisionKind.WaitForAudio,
            SpeakerVerificationStatus.Pending,
            reason,
            requiredMatches: 0,
            highConfidenceMatch: false,
            usedStrongUpstreamEvidence: false,
            usedRecentOwnerPrior: false,
            SpeakerSampleRange.Empty,
            priorEvidenceEnd: 0,
            default,
            hasReportedScore: false,
            SpeakerSampleRange.Empty,
            isExistingCandidateJob: false,
            isPrefixJob: false,
            SpeakerInferenceMode.RawWindow);

    public static SpeakerEvaluationDecision WaitForExistingInference(SpeakerSampleRange pendingWindow)
        => new(
            SpeakerEvaluationDecisionKind.NeedsInference,
            SpeakerVerificationStatus.Pending,
            SpeakerVerificationReason.WaitingForInference,
            requiredMatches: 0,
            highConfidenceMatch: false,
            usedStrongUpstreamEvidence: false,
            usedRecentOwnerPrior: false,
            SpeakerSampleRange.Empty,
            priorEvidenceEnd: 0,
            default,
            hasReportedScore: false,
            pendingWindow,
            isExistingCandidateJob: true,
            isPrefixJob: false,
            SpeakerInferenceMode.RawWindow);

    public static SpeakerEvaluationDecision ScheduleInference(
        SpeakerSampleRange requestedWindow,
        bool isPrefixJob,
        SpeakerInferenceMode mode = SpeakerInferenceMode.RawWindow)
        => new(
            SpeakerEvaluationDecisionKind.NeedsInference,
            SpeakerVerificationStatus.Pending,
            SpeakerVerificationReason.WaitingForInference,
            requiredMatches: 0,
            highConfidenceMatch: false,
            usedStrongUpstreamEvidence: false,
            usedRecentOwnerPrior: false,
            SpeakerSampleRange.Empty,
            priorEvidenceEnd: 0,
            default,
            hasReportedScore: false,
            requestedWindow,
            isExistingCandidateJob: false,
            isPrefixJob: isPrefixJob,
            mode);
}
