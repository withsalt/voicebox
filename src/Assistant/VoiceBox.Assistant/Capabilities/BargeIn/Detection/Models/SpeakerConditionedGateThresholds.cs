using VoiceBox.Dtd.RenderAware.Models;

namespace VoiceBox.Assistant.Capabilities.BargeIn.Detection.Models;

/// <summary>三档说话人条件化播放期打断门控阈值快照。</summary>
internal readonly record struct SpeakerConditionedGateThresholds(
    float FastConfirmThreshold,
    int FastConfirmMinHops,
    float SpeculativeDuckThreshold,
    float ImpostorRejectThreshold,
    int ImpostorRejectMinHops)
{
    public static SpeakerConditionedGateThresholds Default => new(RenderAwareDtdOptions.DefaultTargetDecisionThreshold, 3, 0.35f, 0.25f, 3);
}
