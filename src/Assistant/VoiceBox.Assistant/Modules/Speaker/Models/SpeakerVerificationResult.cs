namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>
/// Speaker verification outcome on the AS-Norm Z-score scale. <see cref="Score"/>,
/// <see cref="Threshold"/>, <see cref="CentroidScore"/>, <see cref="BestPrototypeScore"/>,
/// <see cref="Top2MeanScore"/>, and <see cref="OrthogonalOwnerScore"/> are symmetric Z-scores.
/// </summary>
internal readonly record struct SpeakerVerificationResult(
    SpeakerVerificationStatus Status,
    float Score,
    float Threshold,
    long StreamEpoch,
    long EvidenceStartSample,
    long EvidenceEndSampleExclusive,
    SpeakerVerificationReason Reason,
    int ObservedWindows = 0,
    int MatchedWindows = 0,
    int RequiredMatches = 0,
    bool HighConfidenceMatch = false,
    int AmbiguousWindows = 0,
    int RejectedWindows = 0,
    bool UsedStrongUpstreamEvidence = false,
    bool UsedRecentSpeakerPrior = false,
    long RequiredEvidenceEndSampleExclusive = 0,
    float CentroidScore = 0,
    float BestPrototypeScore = 0,
    float Top2MeanScore = 0,
    SpeakerCandidateId CandidateId = default,
    long PendingWindowStartSample = -1,
    long PendingWindowEndSampleExclusive = -1,
    float LogLikelihoodRatio = 0f,
    float CompetitorScore = float.NaN,
    float OrthogonalOwnerScore = float.NaN,
    float RawCosineScore = float.NaN,
    string? MatchedUserId = null,
    string? RunnerUpUserId = null,
    float RunnerUpScore = float.NaN,
    float MarginZ = float.NaN)
{
    public bool IsFinal => Status != SpeakerVerificationStatus.Pending;

    /// <summary>Preserves the latest evidence when a caller's inference deadline expires.</summary>
    public SpeakerVerificationResult WithInferenceTimeout()
        => this with
        {
            Status = SpeakerVerificationStatus.Unavailable,
            Reason = SpeakerVerificationReason.InferenceTimeout,
        };

    public static SpeakerVerificationResult Pending(
        float threshold,
        in SpeakerEvidenceQuery query,
        SpeakerVerificationReason reason,
        long requiredEvidenceEndSampleExclusive = 0,
        long pendingWindowStartSample = -1,
        long pendingWindowEndSampleExclusive = -1)
        => new(
            SpeakerVerificationStatus.Pending,
            0,
            threshold,
            query.StreamEpoch,
            query.CandidateStartSample,
            query.CandidateEndSampleExclusive,
            reason,
            RequiredEvidenceEndSampleExclusive: requiredEvidenceEndSampleExclusive,
            CandidateId: query.CandidateId,
            PendingWindowStartSample: pendingWindowStartSample,
            PendingWindowEndSampleExclusive: pendingWindowEndSampleExclusive);

    public static SpeakerVerificationResult Unavailable(
        float threshold,
        in SpeakerEvidenceQuery query,
        SpeakerVerificationReason reason,
        int requiredMatches = 0)
        => new(
            SpeakerVerificationStatus.Unavailable,
            0,
            threshold,
            query.StreamEpoch,
            query.CandidateStartSample,
            query.CandidateEndSampleExclusive,
            reason,
            RequiredMatches: requiredMatches,
            CandidateId: query.CandidateId);
}
