using VoiceBox.Assistant.Capabilities.BargeIn.Session.Models;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Capabilities.BargeIn.Session.Policies;

/// <summary>
/// 无状态近端触发与说话人条件三层闸门评估器（替代旧循环策略模式 <c>INearEndTriggerStrategy</c>）。
/// 纯函数实现，零状态、零回指协调器，确保声学/声纹触发与降音路径完全统一。
/// </summary>
internal static class NearEndTriggerEvaluator
{
    public static NearEndSpeakerGateAction EvaluateSpeakerGate(
        in BargeInDecision decision,
        bool candidateActive,
        bool candidateAuthorized,
        bool strongNearEnd,
        int enrolledUserCount)
    {
        if (candidateAuthorized)
            return NearEndSpeakerGateAction.AlreadyAuthorized;

        if (!decision.HasSpeakerConditioning)
            return NearEndSpeakerGateAction.Proceed;

        if (decision.SpeakerTier == SpeakerConditionedDtdTier.FastConfirm)
            return NearEndSpeakerGateAction.FastConfirm;

        if (decision.SpeakerTier == SpeakerConditionedDtdTier.RejectImpostor)
        {
            // 双轨多用户打断：注册用户数 > 1 时，低目标 DTD 分数可能是另一注册用户打断当前播报，
            // 允许强近端/Interrupt 穿透至 1:N 流式声纹完成准确切人识别。
            bool allowOtherEnrolledUserFallback = enrolledUserCount > 1 && (decision.Action == BargeInAction.Interrupt || strongNearEnd);
            return allowOtherEnrolledUserFallback ? NearEndSpeakerGateAction.Proceed : NearEndSpeakerGateAction.SuppressImpostor;
        }

        if (!candidateActive && decision.SpeakerTier == SpeakerConditionedDtdTier.Neutral)
        {
            bool allowNeutralFallback = decision.Action == BargeInAction.Interrupt || (enrolledUserCount > 1 && strongNearEnd);
            return allowNeutralFallback ? NearEndSpeakerGateAction.Proceed : NearEndSpeakerGateAction.SuppressNeutral;
        }

        return NearEndSpeakerGateAction.Proceed;
    }

    public static bool CanStartCandidateFromFrame(in BargeInDecision decision, in DuplexAudioFrame frame)
        => !decision.HasDiscontinuity
            && !frame.HasDiscontinuity
            && decision.StreamEpoch > 0
            && decision.StreamEpoch == frame.StreamEpoch
            && decision.StartSample >= 0
            && decision.EndSampleExclusive > decision.StartSample;

    public static bool ShouldApplySpeculativeDucking(in BargeInDecision decision)
        => !decision.HasSpeakerConditioning
            || decision.SpeakerTier is SpeakerConditionedDtdTier.SpeculativeDuck or SpeakerConditionedDtdTier.FastConfirm;

    public static string ClassifyDenyOutcome(in SpeakerVerificationResult verdict)
        => verdict.Status switch
        {
            SpeakerVerificationStatus.Match => "rejected:unverified-identity",
            SpeakerVerificationStatus.Mismatch => "command-denied-mismatch",
            SpeakerVerificationStatus.InsufficientEvidence => "command-denied-insufficient-evidence",
            _ => $"command-denied-speaker-unavailable:{verdict.Reason}",
        };
}