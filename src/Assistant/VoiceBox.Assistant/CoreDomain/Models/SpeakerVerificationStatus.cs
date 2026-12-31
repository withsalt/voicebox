namespace VoiceBox.Assistant.CoreDomain.Models;

internal enum SpeakerVerificationStatus
{
    Pending = 0,
    Match = 1,
    Mismatch = 2,
    InsufficientEvidence = 3,
    Unavailable = 4,
}
