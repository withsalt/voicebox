namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>Immutable facts consumed by <see cref="Policies.ProgressiveDecisionPolicy"/>.</summary>
internal readonly record struct StreamingDecisionInput(
    SpeakerVerificationPurpose Purpose,
    bool InputComplete,
    bool RingCaughtUp,
    bool HasFocusInterval,
    bool StrongUpstreamEvidence,
    bool HasRecentOwnerPrior,
    int EffectiveSpeechSamples,
    int TotalActiveSpeechSamples,
    int EchoMaskedSteps,
    float MeanQualityQ,
    bool UsedLinearAec,
    SpeakerSampleRange EvidenceRange,
    bool HasFullScore,
    SpeakerWindowScore FullScore,
    bool HasHalfSplit,
    SpeakerWindowScore Half1Score,
    SpeakerWindowScore Half2Score,
    float EffectiveMatchThreshold,
    SpeakerVerificationReason FailureReason = SpeakerVerificationReason.None);
