namespace VoiceBox.Assistant.CoreDomain.State;

internal enum TurnAuthorizationStatus
{
    NotRequired = 0,
    PendingSpeaker = 1,
    Authorized = 2,
    DeniedMismatch = 3,
    DeniedInsufficientEvidence = 4,
    DeniedUnavailable = 5,
}
