namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>
/// Mutually exclusive counts and supporting ranges over the selected standard windows plus the
/// compacted growing-window observation and quality-weighted fused embedding / SPRT LLR evidence.
/// </summary>
internal readonly record struct SpeakerEvidenceSummary(
    int MatchedWindows,
    int RejectedWindows,
    int AmbiguousWindows,
    int MissingWindows,
    int IneligibleWindows,
    int FailedWindows,
    bool HasBestScore,
    SpeakerWindowScore BestWindowScore,
    bool HasLatestScoredWindow,
    bool LatestScoredMatched,
    bool LatestScoredHighConfidence,
    SpeakerSampleRange LatestScoredRange,
    SpeakerSampleRange FirstMatchedRange,
    SpeakerSampleRange LatestMatchedRange,
    SpeakerSampleRange FirstRejectedRange,
    SpeakerSampleRange LatestRejectedRange,
    SpeakerSampleRange NextMissingWindow,
    SpeakerVerificationReason LatestFailureReason,
    long LatestEvaluatedWindowStartSample = -1,
    SpeakerCompactedObservation Compacted = default,
    bool HasFusedScore = false,
    SpeakerWindowScore FusedScore = default,
    bool FusedIsMatch = false,
    bool FusedIsHighConfidence = false,
    float CumulativeLlr = 0f,
    bool HasEchoDominatedEvidence = false,
    bool LatestScoredEchoDominated = false,
    SpeakerWindowScore LatestScoredScore = default,
    bool HasLatestScoredScore = false)
{
    public int ObservedWindows => MatchedWindows + RejectedWindows + AmbiguousWindows;

    /// <summary>Diagnostic projection: Ineligible + Failed (excludes Missing).</summary>
    public int InvalidWindows => IneligibleWindows + FailedWindows;

    public float BestScore => HasBestScore ? BestWindowScore.Reported : 0f;

    public static SpeakerEvidenceSummary Empty => new(
        0,
        0,
        0,
        0,
        0,
        0,
        false,
        default,
        false,
        false,
        false,
        SpeakerSampleRange.Empty,
        SpeakerSampleRange.Empty,
        SpeakerSampleRange.Empty,
        SpeakerSampleRange.Empty,
        SpeakerSampleRange.Empty,
        SpeakerSampleRange.Empty,
        SpeakerVerificationReason.None,
        LatestEvaluatedWindowStartSample: -1,
        Compacted: SpeakerCompactedObservation.NotApplicable);
}
