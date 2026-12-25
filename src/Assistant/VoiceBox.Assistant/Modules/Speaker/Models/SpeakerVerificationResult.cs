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
    int InvalidWindows = 0,
    bool UsedStrongUpstreamEvidence = false,
    bool UsedRecentOwnerPrior = false,
    long RequiredEvidenceEndSampleExclusive = 0,
    float CentroidScore = 0,
    float BestPrototypeScore = 0,
    float Top2MeanScore = 0,
    SpeakerCandidateId CandidateId = default,
    long PendingWindowStartSample = -1,
    long PendingWindowEndSampleExclusive = -1,
    int MissingWindows = 0,
    long LatestEvaluatedWindowStartSample = -1,
    float LogLikelihoodRatio = 0f,
    float CompetitorScore = float.NaN,
    float OrthogonalOwnerScore = float.NaN,
    float RawCosineScore = float.NaN)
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
        int observedWindows = 0,
        int matchedWindows = 0,
        int requiredMatches = 0,
        int ambiguousWindows = 0,
        int rejectedWindows = 0,
        int invalidWindows = 0,
        long requiredEvidenceEndSampleExclusive = 0,
        int missingWindows = 0,
        long latestEvaluatedWindowStartSample = -1)
        => new(
            SpeakerVerificationStatus.Pending,
            0,
            threshold,
            query.StreamEpoch,
            query.CandidateStartSample,
            query.CandidateEndSampleExclusive,
            reason,
            observedWindows,
            matchedWindows,
            requiredMatches,
            AmbiguousWindows: ambiguousWindows,
            RejectedWindows: rejectedWindows,
            InvalidWindows: invalidWindows,
            RequiredEvidenceEndSampleExclusive: requiredEvidenceEndSampleExclusive,
            CandidateId: query.CandidateId,
            MissingWindows: missingWindows,
            LatestEvaluatedWindowStartSample: latestEvaluatedWindowStartSample);

    public static SpeakerVerificationResult Unavailable(
        float threshold,
        in SpeakerEvidenceQuery query,
        SpeakerVerificationReason reason,
        int requiredMatches = 0,
        int invalidWindows = 0,
        int missingWindows = 0,
        long requiredEvidenceEndSampleExclusive = 0,
        long latestEvaluatedWindowStartSample = -1)
        => new(
            SpeakerVerificationStatus.Unavailable,
            0,
            threshold,
            query.StreamEpoch,
            query.CandidateStartSample,
            query.CandidateEndSampleExclusive,
            reason,
            RequiredMatches: requiredMatches,
            InvalidWindows: invalidWindows,
            RequiredEvidenceEndSampleExclusive: requiredEvidenceEndSampleExclusive,
            CandidateId: query.CandidateId,
            MissingWindows: missingWindows,
            LatestEvaluatedWindowStartSample: latestEvaluatedWindowStartSample);

    public static SpeakerVerificationResult InsufficientEvidence(
        float threshold,
        in SpeakerEvidenceQuery query,
        SpeakerVerificationReason reason,
        int observedWindows = 0,
        int matchedWindows = 0,
        int requiredMatches = 0,
        int ambiguousWindows = 0,
        int rejectedWindows = 0,
        int invalidWindows = 0,
        long requiredEvidenceEndSampleExclusive = 0,
        int missingWindows = 0,
        float score = 0,
        float centroidScore = 0,
        float bestPrototypeScore = 0,
        float top2MeanScore = 0,
        long latestEvaluatedWindowStartSample = -1)
        => new(
            SpeakerVerificationStatus.InsufficientEvidence,
            score,
            threshold,
            query.StreamEpoch,
            query.CandidateStartSample,
            query.CandidateEndSampleExclusive,
            reason,
            observedWindows,
            matchedWindows,
            requiredMatches,
            AmbiguousWindows: ambiguousWindows,
            RejectedWindows: rejectedWindows,
            InvalidWindows: invalidWindows,
            RequiredEvidenceEndSampleExclusive: requiredEvidenceEndSampleExclusive,
            CentroidScore: centroidScore,
            BestPrototypeScore: bestPrototypeScore,
            Top2MeanScore: top2MeanScore,
            CandidateId: query.CandidateId,
            MissingWindows: missingWindows,
            LatestEvaluatedWindowStartSample: latestEvaluatedWindowStartSample);
}
