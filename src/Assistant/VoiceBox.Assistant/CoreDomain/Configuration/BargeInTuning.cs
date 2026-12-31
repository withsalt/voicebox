namespace VoiceBox.Assistant.CoreDomain.Configuration;

/// <summary>播放期打断（Barge-In）与 Render-aware DTD 内部调优参数与常量，不对外暴露。</summary>
internal sealed record BargeInTuning
{
    public const int DefaultPlaybackMaxCandidateMs = 1200;
    public const int DefaultPlaybackRecognitionAudioLimitMs = 1000;
    public const float PlaybackDuckGain = 0.15f;
    public const int PlaybackDuckReleaseMs = 200;
    public const float DefaultSpeakerSpeculativeDuckGain = 0.30f;
    public const int DefaultActiveNearEndWindowMs = 360;
    public const int DefaultActiveNearEndPreRollMs = 360;
    public const int DefaultActiveNearEndEndSilenceMs = 520;
    public const int DefaultActiveNearEndAudioDrainTimeoutMs = 1000;
    public const int DefaultActiveNearEndCooldownMs = 100;
    public const int DecisionHistoryMs = 2000;
    public const int DefaultAcousticPathChangeGuardMs = 500;
    // Matches RenderAwareDtdOptions.DefaultTargetDecisionThreshold (0.86f) without coupling CoreDomain to VoiceBox.Dtd.RenderAware / ONNX.
    public const float DefaultSpeakerFastConfirmThreshold = 0.86f;
    public const int DefaultSpeakerFastConfirmMinHops = 3;
    public const float DefaultSpeakerSpeculativeDuckThreshold = 0.35f;
    public const float DefaultSpeakerImpostorRejectThreshold = 0.25f;
    public const int SpeakerImpostorRejectMinHops = 3;

    public static readonly BargeInTuning Default = new();

    public int PlaybackMaxCandidateMs { get; init; } = DefaultPlaybackMaxCandidateMs;
    public int PlaybackRecognitionAudioLimitMs { get; init; } = DefaultPlaybackRecognitionAudioLimitMs;
    public float SpeakerSpeculativeDuckGain { get; init; } = DefaultSpeakerSpeculativeDuckGain;
    public int ActiveNearEndWindowMs { get; init; } = DefaultActiveNearEndWindowMs;
    public int ActiveNearEndPreRollMs { get; init; } = DefaultActiveNearEndPreRollMs;
    public int ActiveNearEndEndSilenceMs { get; init; } = DefaultActiveNearEndEndSilenceMs;
    public int ActiveNearEndAudioDrainTimeoutMs { get; init; } = DefaultActiveNearEndAudioDrainTimeoutMs;
    public int ActiveNearEndCooldownMs { get; init; } = DefaultActiveNearEndCooldownMs;
    public int AcousticPathChangeGuardMs { get; init; } = DefaultAcousticPathChangeGuardMs;
    public bool EnableLinearAecFrontend { get; init; } = true;
    public bool EnableLinearAecForSpeakerVerification { get; init; } = true;
    public float SpeakerFastConfirmThreshold { get; init; } = DefaultSpeakerFastConfirmThreshold;
    public int SpeakerFastConfirmMinHops { get; init; } = DefaultSpeakerFastConfirmMinHops;
    public float SpeakerSpeculativeDuckThreshold { get; init; } = DefaultSpeakerSpeculativeDuckThreshold;
    public float SpeakerImpostorRejectThreshold { get; init; } = DefaultSpeakerImpostorRejectThreshold;
    public RenderAlignmentTuning RenderAlignment { get; init; } = RenderAlignmentTuning.Default;
}
