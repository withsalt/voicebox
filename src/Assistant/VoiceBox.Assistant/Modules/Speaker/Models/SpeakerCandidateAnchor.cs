namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>
/// Candidate interval specification used when opening or updating an anchored speaker candidate
/// (such as playback barge-in or wakeup authorization).
/// </summary>
internal readonly record struct SpeakerCandidateAnchor(
    SpeakerVerificationPurpose Purpose,
    long StreamEpoch,
    long StartSample,
    long EndSampleExclusive,
    long MaxEndSampleExclusive = 0,
    bool InputComplete = false,
    long FocusStartSample = 0,
    long FocusEndSampleExclusive = 0,
    bool StrongUpstreamEvidence = false,
    long OwnerTurnId = 0);
