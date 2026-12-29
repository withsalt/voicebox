namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>Validated, immutable confirmation parameters shared across enabled online speaker purposes.</summary>
internal sealed record SpeakerPurposePolicy(
    float Threshold,
    float HighConfidenceThreshold,
    float IndeterminateScoreMargin,
    int MinimumSpeechSamples,
    int EarlyExitMinSpeechSamples,
    float EarlyExitShortDurationMarginZ,
    float EarlyExitMinQualityQ,
    float EarlyExitMinRawCosine,
    int HalfSplitMinSpeechSamples,
    float HalfSplitFloorMarginZ,
    TimeSpan InferenceTimeout,
    long RecentOwnerPriorSamples,
    bool AllowStrongUpstreamOneVote);
