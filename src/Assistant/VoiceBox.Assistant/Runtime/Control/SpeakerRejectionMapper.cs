using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.CoreDomain.Models;

namespace VoiceBox.Assistant.Runtime.Control;

internal static class SpeakerRejectionMapper
{
    public static SpeakerRejectionReason Map(SpeakerVerificationStatus status, SpeakerVerificationReason reason)
        => reason switch
        {
            SpeakerVerificationReason.AmbiguousSpeakerConflict => SpeakerRejectionReason.AmbiguousSpeakerConflict,
            SpeakerVerificationReason.EchoDominatedMismatch => SpeakerRejectionReason.EchoDominated,
            SpeakerVerificationReason.InsufficientSpeech or SpeakerVerificationReason.AmbiguousEvidence => SpeakerRejectionReason.InsufficientSpeech,
            _ when status == SpeakerVerificationStatus.Unavailable => SpeakerRejectionReason.Unavailable,
            _ => SpeakerRejectionReason.UnknownSpeaker,
        };
}
