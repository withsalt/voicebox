namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>Typed reason attached to every speaker verdict; diagnostics never branch on strings.</summary>
internal enum SpeakerVerificationReason
{
    None,
    TimelineGap,
    StreamEpochMismatch,
    AudioExpired,
    CandidateRangeInvalid,
    MissingPurposeBank,
    InferenceTimeout,
    ProviderError,
    InvalidEmbedding,
    InsufficientSpeech,
    LowEnergy,
    Clipping,
    DcOffset,
    NotReady,
    CollectingCandidate,
    WaitingForEvidence,
    WaitingForInference,
    AmbiguousEvidence,
    AmbiguousSpeakerConflict,
    HighConfidenceMatch,
    StrongUpstreamMatch,
    RecentSpeakerPriorMatch,
    MajorityMatch,
    MajorityMismatch,
    CompactedUtteranceMatch,
    EchoDominatedMismatch,
    SpeakerConditionedDtdFastConfirm,
}
