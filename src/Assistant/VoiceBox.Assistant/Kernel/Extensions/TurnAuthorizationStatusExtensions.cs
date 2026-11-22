using VoiceBox.Assistant.Kernel.Models;

namespace VoiceBox.Assistant.Kernel.Extensions;

internal static class TurnAuthorizationStatusExtensions
{
    public static bool IsDenied(this TurnAuthorizationStatus status)
        => status is TurnAuthorizationStatus.DeniedMismatch
            or TurnAuthorizationStatus.DeniedInsufficientEvidence
            or TurnAuthorizationStatus.DeniedUnavailable;
}
