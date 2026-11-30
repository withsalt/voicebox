namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>Immutable progress snapshot for one speaker verification candidate query.</summary>
internal readonly record struct SpeakerCandidateProgress(
    bool InputComplete,
    bool RingCaughtUp,
    int SpeechSamples,
    bool SpeechSufficient,
    int SelectedWindowCount,
    int TargetWindowCount,
    long RequiredEvidenceEnd,
    bool HasFocusInterval,
    bool StrongUpstreamEvidence,
    bool HasRecentOwnerPrior,
    SpeakerSampleRange ActiveCandidateJob,
    int FullCoverageSpeechSamples = 0)
{
    public bool CandidateExhausted => InputComplete && RingCaughtUp;

    public bool GeometryComplete => SelectedWindowCount >= TargetWindowCount;
}
