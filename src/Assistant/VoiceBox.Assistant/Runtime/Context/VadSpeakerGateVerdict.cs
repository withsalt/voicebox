using VoiceBox.Assistant.Capabilities.TurnBoundary.Models;
using VoiceBox.Assistant.CoreDomain.Models;

namespace VoiceBox.Assistant.Runtime.Context;

internal sealed record VadSpeakerGateVerdict(
    SpeakerVerificationPurpose Purpose,
    BargeInSpeakerGateStatus Status,
    SpeakerVerificationStatus VerificationStatus,
    TimeSpan? PendingSpeechEnd,
    long Generation = 0,
    string? MatchedUserId = null,
    SpeakerVerificationReason Reason = SpeakerVerificationReason.None);
