namespace VoiceBox.Assistant.Capabilities.Speaker.Models;

/// <summary>注册阶段质量统计信息（仅用于诊断，绝不参与授权决策）。</summary>
internal sealed record SpeakerProfileQuality(
    int SegmentCount,
    int ConfirmationCount,
    double PairwiseP10,
    double PairwiseMedian,
    double ConfirmationMinScore,
    double WithinSpeakerSpread)
{
    public static SpeakerProfileQuality Empty { get; } = new(0, 0, 0, 0, 0, 0);
}