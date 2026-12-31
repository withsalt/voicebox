namespace VoiceBox.Assistant.CoreDomain.Models;

/// <summary>声纹候选会话锚点参数值对象。</summary>
internal readonly record struct SpeakerCandidateAnchor(
    SpeakerVerificationPurpose Purpose,
    long StreamEpoch,
    long StartSample,
    long EndSampleExclusive,
    long MaxEndSampleExclusive = 0,
    long FocusStartSample = 0,
    long FocusEndSampleExclusive = 0,
    bool StrongUpstreamEvidence = false,
    bool InputComplete = false,
    long OwnerTurnId = 0);
