using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.TurnBoundary.Models;

namespace VoiceBox.Assistant.Runtime.Control.Models;

internal sealed record VadSpeakerGateVerdict(
    SpeakerVerificationPurpose Purpose,
    BargeInSpeakerGateStatus Status,
    SpeakerVerificationStatus VerificationStatus,
    TimeSpan? PendingSpeechEnd,
    long Generation = 0,
    string? MatchedUserId = null,
    SpeakerVerificationReason Reason = SpeakerVerificationReason.None);
