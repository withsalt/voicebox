using VoiceBox.DTD.RenderAware.Models;

namespace VoiceBox.Assistant.Modules.BargeIn.Models;

/// <summary>Frozen operating thresholds for the 3-tier speaker-conditioned playback barge-in gate.</summary>
internal readonly record struct SpeakerConditionedGateThresholds(
    float FastConfirmThreshold,
    int FastConfirmMinHops,
    float SpeculativeDuckThreshold,
    float ImpostorRejectThreshold,
    int ImpostorRejectMinHops)
{
    public static SpeakerConditionedGateThresholds Default => new(RenderAwareDtdOptions.DefaultTargetDecisionThreshold, 3, 0.35f, 0.25f, 3);
}
