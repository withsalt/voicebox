using VoiceBox.Assistant.Api.Configuration;

namespace VoiceBox.Assistant.SpeakerEnrollment;

public sealed record SpeakerEnrollmentResult(
    string UserId,
    string DisplayName,
    string ProfilePath,
    string VariantId,
    string FrontendFingerprint,
    int CleanPrototypeCount,
    int DoubleTalkPrototypeCount,
    int CleanSegmentsRetained,
    int DoubleTalkSegmentsRetained,
    int RetriedSegments,
    int DiscardedSegments,
    double PairwiseMedian,
    double PairwiseP10,
    double ConfirmationMinScore,
    double WithinSpeakerSpread,
    VoiceAssistantSpeakerThresholds Thresholds,
    int WakeupPhrasePrototypeCount = 0,
    int WakeupPhraseSegmentsRetained = 0,
    IReadOnlyList<SpeakerCollisionWarning>? CollisionWarnings = null)
{
    public IReadOnlyList<SpeakerCollisionWarning> CollisionWarnings { get; init; } = CollisionWarnings ?? Array.Empty<SpeakerCollisionWarning>();
}
