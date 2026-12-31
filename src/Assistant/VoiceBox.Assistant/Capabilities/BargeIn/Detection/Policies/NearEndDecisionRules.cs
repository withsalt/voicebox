using VoiceBox.Assistant.CoreDomain.Models;

namespace VoiceBox.Assistant.Capabilities.BargeIn.Detection.Policies;

/// <summary>各近端授权策略共享的纯谓词规则。</summary>
internal static class NearEndDecisionRules
{
    public static bool HasUsableTimeline(in BargeInDecision decision)
        => !decision.HasDiscontinuity && decision.StreamEpoch > 0 && decision.StartSample >= 0 && decision.EndSampleExclusive > decision.StartSample;

    public static bool HasNearEndSpeechEvidence(in BargeInDecision decision)
        => HasUsableTimeline(in decision) && decision.LatestFrameAccepted && decision.AcceptedFrameCount > 0 && decision.AcceptedDurationMs > 0;

    public static bool IsStrongNearEndDecision(in BargeInDecision decision)
        => decision.Action == BargeInAction.Interrupt
            && !decision.HasDiscontinuity
            && decision.LatestFrameAccepted
            && decision.EchoLikeFrameCount <= 2
            && decision.AcceptedFrameCount >= decision.EchoLikeFrameCount * 3
            && decision.AcceptedDurationMs >= decision.RequiredDurationMs;
}
