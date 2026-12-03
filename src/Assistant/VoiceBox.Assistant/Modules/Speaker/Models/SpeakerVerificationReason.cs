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
    InferenceOverload,
    InferenceTimeout,
    ProviderError,
    InvalidEmbedding,
    InsufficientSpeech,
    LowEnergy,
    Clipping,
    DcOffset,
    RuntimeStopping,
    NotReady,
    CollectingCandidate,
    WaitingForEvidence,
    WaitingForInference,
    AmbiguousEvidence,
    HighConfidenceMatch,
    StrongUpstreamMatch,
    RecentOwnerPriorMatch,
    MajorityMatch,
    MajorityMismatch,
    CompactedUtteranceMatch,
    AggregatedMatch,
    EchoDominatedMismatch,
}
