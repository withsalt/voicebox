using VoiceBox.Assistant.Capabilities.TurnBoundary.Models;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Assistant.CoreDomain.State;

namespace VoiceBox.Assistant.Runtime.Control;

/// <summary>纯无状态单讲声纹裁决策略：统一映射门控状态与连续对话切换准入约束。</summary>
internal static class SingleTalkResolutionPolicy
{
    public static Resolution Resolve(
        BargeInSpeakerGateStatus gateStatus,
        SpeakerVerificationStatus verificationStatus,
        string? matchedUserId,
        SpeakerVerificationReason reason,
        bool allowsUserSwitch)
    {
        TurnAuthorizationStatus resolved = MapStatus(gateStatus, verificationStatus);
        string? effectiveUserId = gateStatus == BargeInSpeakerGateStatus.Match ? matchedUserId : null;
        if (resolved == TurnAuthorizationStatus.Authorized && !allowsUserSwitch)
        {
            return new Resolution(
                TurnAuthorizationStatus.DeniedMismatch,
                SpeakerVerificationStatus.Mismatch,
                SpeakerVerificationReason.MajorityMismatch,
                MatchedUserId: null);
        }

        return new Resolution(resolved, verificationStatus, reason, effectiveUserId);
    }

    public static TurnAuthorizationStatus MapStatus(BargeInSpeakerGateStatus status, SpeakerVerificationStatus verificationStatus)
        => status == BargeInSpeakerGateStatus.Match
            ? TurnAuthorizationStatus.Authorized
            : verificationStatus switch
            {
                SpeakerVerificationStatus.Mismatch => TurnAuthorizationStatus.DeniedMismatch,
                SpeakerVerificationStatus.InsufficientEvidence => TurnAuthorizationStatus.DeniedInsufficientEvidence,
                _ => TurnAuthorizationStatus.DeniedUnavailable,
            };

    public static bool IsDenied(TurnAuthorizationStatus? status)
        => status is TurnAuthorizationStatus.DeniedMismatch
            or TurnAuthorizationStatus.DeniedInsufficientEvidence
            or TurnAuthorizationStatus.DeniedUnavailable;

    internal readonly record struct Resolution(
        TurnAuthorizationStatus Authorization,
        SpeakerVerificationStatus VerificationStatus,
        SpeakerVerificationReason Reason,
        string? MatchedUserId);
}
