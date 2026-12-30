namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>本人说话人验证内部调优参数（仅保留测试与离线评测的可变项），不对外暴露。</summary>
internal sealed record SpeakerTuning
{
    public const int DefaultInferenceTimeoutMs = 150;
    public const int DefaultEarlyExitMinSpeechMs = 280;
    public const float DefaultIndeterminateScoreMargin = 0.45f;
    public const float DefaultAsNormMinStd = 1e-3f;
    public const float DefaultShortUtterancePriorThresholdRelaxation = 0.15f;

    public static readonly SpeakerTuning Default = new();

    public float? HighConfidenceThreshold { get; init; }
    public int InferenceTimeoutMs { get; init; } = DefaultInferenceTimeoutMs;
    public int EarlyExitMinSpeechMs { get; init; } = DefaultEarlyExitMinSpeechMs;
    public float IndeterminateScoreMargin { get; init; } = DefaultIndeterminateScoreMargin;
    public int AsNormTopK { get; init; }
    public float AsNormMinStd { get; init; } = DefaultAsNormMinStd;
    public float ShortUtterancePriorThresholdRelaxation { get; init; } = DefaultShortUtterancePriorThresholdRelaxation;
}
