using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Models;
using VoiceBox.Core.Onnx;
using VoiceBox.Dtd.RenderAware.Models;

namespace VoiceBox.Assistant.Modules.BargeIn.Models;

/// <summary>播放期打断（barge-in）与 Render-aware DTD 内部调优参数与常量，不对外暴露。</summary>
internal sealed record BargeInTuning
{
    public const int DefaultMinDurationMs = 180;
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
    public const float DefaultSpeakerFastConfirmThreshold = RenderAwareDtdOptions.DefaultTargetDecisionThreshold;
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

    public static int NormalizeMinDurationMs(int minDurationMs) => minDurationMs > 0 ? minDurationMs : DefaultMinDurationMs;

    public static RenderAwareDtdOptions CloneModel(RenderAwareDtdOptions source) => new()
    {
        ModelPath = source.ModelPath,
        EnableSpeakerConditioning = source.EnableSpeakerConditioning,
        Threshold = source.Threshold,
        TargetThreshold = source.TargetThreshold,
        ThreadCount = source.ThreadCount,
        ExecutionProvider = source.ExecutionProvider,
        GpuDeviceId = source.GpuDeviceId,
        CudaTuning = source.CudaTuning is { } tuning ? CloneCudaTuning(tuning) : null,
        SessionOptionsFactory = source.SessionOptionsFactory,
    };

    private static CudaExecutionTuning CloneCudaTuning(CudaExecutionTuning source) => new()
    {
        CudnnConvAlgoSearch = source.CudnnConvAlgoSearch,
        ArenaExtendStrategy = source.ArenaExtendStrategy,
        CudnnConvUseMaxWorkspace = source.CudnnConvUseMaxWorkspace,
        DoCopyInDefaultStream = source.DoCopyInDefaultStream,
        GpuMemLimitBytes = source.GpuMemLimitBytes,
        AdditionalOptions = source.AdditionalOptions is { } extra ? new Dictionary<string, string>(extra, extra.Comparer) : null,
    };
}
