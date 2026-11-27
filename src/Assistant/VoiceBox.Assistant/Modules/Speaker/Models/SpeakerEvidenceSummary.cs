namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>
/// Mutually exclusive counts and supporting ranges over the selected standard windows plus the
/// explicit prefix observation. Scored windows partition into Matched / Rejected / Ambiguous;
/// non-scored windows partition into Missing / Ineligible / Failed.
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
    SpeakerPrefixObservation Prefix,
    long LatestEvaluatedWindowStartSample = -1)
{
    public int ObservedWindows => MatchedWindows + RejectedWindows + AmbiguousWindows;

    /// <summary>Diagnostic projection: Ineligible + Failed (excludes Missing).</summary>
    public int InvalidWindows => IneligibleWindows + FailedWindows;

    public float BestScore => HasBestScore ? BestWindowScore.Reported : 0f;
}
