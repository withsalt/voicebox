namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>Pure decision emitted by <see cref="Policies.ProgressiveDecisionPolicy"/>.</summary>
internal readonly record struct StreamingDecision(
    SpeakerVerificationStatus Status,
    SpeakerVerificationReason Reason,
    SpeakerSampleRange SupportingRange,
    bool HasReportedScore,
    SpeakerWindowScore ReportedScore,
    bool HighConfidenceMatch = false,
    bool UsedStrongUpstreamEvidence = false,
    bool UsedRecentOwnerPrior = false)
{
    public static StreamingDecision Pending(SpeakerVerificationReason reason, bool hasScore, in SpeakerWindowScore score)
        => new(SpeakerVerificationStatus.Pending, reason, SpeakerSampleRange.Empty, hasScore, score);

    public static StreamingDecision Unavailable(SpeakerVerificationReason reason)
        => new(SpeakerVerificationStatus.Unavailable, reason, SpeakerSampleRange.Empty, HasReportedScore: false, default);

    public static StreamingDecision Match(
        SpeakerVerificationReason reason,
        SpeakerSampleRange range,
        in SpeakerWindowScore score,
        bool highConfidence = false,
        bool usedStrongUpstream = false,
        bool usedRecentOwnerPrior = false)
        => new(SpeakerVerificationStatus.Match, reason, range, HasReportedScore: true, score, highConfidence, usedStrongUpstream, usedRecentOwnerPrior);

    public static StreamingDecision Mismatch(SpeakerVerificationReason reason, SpeakerSampleRange range, bool hasScore, in SpeakerWindowScore score)
        => new(SpeakerVerificationStatus.Mismatch, reason, range, hasScore, score);

    public static StreamingDecision InsufficientEvidence(SpeakerVerificationReason reason, bool hasScore, in SpeakerWindowScore score)
        => new(SpeakerVerificationStatus.InsufficientEvidence, reason, SpeakerSampleRange.Empty, hasScore, score);
}
