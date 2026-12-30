using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Core.Onnx;
using VoiceBox.DTD.RenderAware.Models;

namespace VoiceBox.Assistant.Configuration;

/// <summary>播放期打断（barge-in）与 Render-aware DTD 内部调优参数，不对外暴露。</summary>
internal sealed class BargeInInternalOptions
{
    public const int DefaultMinDurationMs = 180;
    public const int DefaultPlaybackMaxCandidateMs = 1200;
    public const int DefaultPlaybackRecognitionAudioLimitMs = 1000;
    public const float DefaultPlaybackDuckGain = 0.15f;
    public const int DefaultPlaybackDuckReleaseMs = 200;
    public const float DefaultSpeakerSpeculativeDuckGain = 0.30f;
    public const int DefaultActiveNearEndWindowMs = 360;
    public const int DefaultActiveNearEndPreRollMs = 360;
    public const int DefaultActiveNearEndEndSilenceMs = 520;
    public const int DefaultActiveNearEndAudioDrainTimeoutMs = 1000;
    public const int DefaultActiveNearEndCooldownMs = 100;
    public const int DefaultDecisionHistoryMs = 2000;
    public const int DefaultAcousticPathChangeGuardMs = 500;
    public const float DefaultSpeakerFastConfirmThreshold = RenderAwareDtdOptions.DefaultTargetDecisionThreshold;
    public const int DefaultSpeakerFastConfirmMinHops = 3;
    public const float DefaultSpeakerSpeculativeDuckThreshold = 0.35f;
    public const float DefaultSpeakerImpostorRejectThreshold = 0.25f;
    public const int DefaultSpeakerImpostorRejectMinHops = 3;

    public int PlaybackMaxCandidateMs { get; set; } = DefaultPlaybackMaxCandidateMs;
    public int PlaybackRecognitionAudioLimitMs { get; set; } = DefaultPlaybackRecognitionAudioLimitMs;
    public float PlaybackDuckGain { get; set; } = DefaultPlaybackDuckGain;
    public int PlaybackDuckReleaseMs { get; set; } = DefaultPlaybackDuckReleaseMs;
    public float SpeakerSpeculativeDuckGain { get; set; } = DefaultSpeakerSpeculativeDuckGain;
    public int ActiveNearEndWindowMs { get; set; } = DefaultActiveNearEndWindowMs;
    public int ActiveNearEndPreRollMs { get; set; } = DefaultActiveNearEndPreRollMs;
    public int ActiveNearEndEndSilenceMs { get; set; } = DefaultActiveNearEndEndSilenceMs;
    public int ActiveNearEndAudioDrainTimeoutMs { get; set; } = DefaultActiveNearEndAudioDrainTimeoutMs;
    public int ActiveNearEndCooldownMs { get; set; } = DefaultActiveNearEndCooldownMs;
    public int DecisionHistoryMs { get; set; } = DefaultDecisionHistoryMs;
    public int AcousticPathChangeGuardMs { get; set; } = DefaultAcousticPathChangeGuardMs;
    public bool EnableLinearAecFrontend { get; set; } = true;
    public bool EnableLinearAecForSpeakerVerification { get; set; } = true;
    public float SpeakerFastConfirmThreshold { get; set; } = DefaultSpeakerFastConfirmThreshold;
    public int SpeakerFastConfirmMinHops { get; set; } = DefaultSpeakerFastConfirmMinHops;
    public float SpeakerSpeculativeDuckThreshold { get; set; } = DefaultSpeakerSpeculativeDuckThreshold;
    public float SpeakerImpostorRejectThreshold { get; set; } = DefaultSpeakerImpostorRejectThreshold;
    public int SpeakerImpostorRejectMinHops { get; set; } = DefaultSpeakerImpostorRejectMinHops;
    public RenderAlignmentOptions RenderAlignment { get; set; } = new();

    public static int NormalizeMinDurationMs(int minDurationMs) => minDurationMs > 0 ? minDurationMs : DefaultMinDurationMs;

    public BargeInInternalOptions Clone() => new()
    {
        PlaybackMaxCandidateMs = PlaybackMaxCandidateMs,
        PlaybackRecognitionAudioLimitMs = PlaybackRecognitionAudioLimitMs,
        PlaybackDuckGain = PlaybackDuckGain,
        PlaybackDuckReleaseMs = PlaybackDuckReleaseMs,
        SpeakerSpeculativeDuckGain = SpeakerSpeculativeDuckGain,
        ActiveNearEndWindowMs = ActiveNearEndWindowMs,
        ActiveNearEndPreRollMs = ActiveNearEndPreRollMs,
        ActiveNearEndEndSilenceMs = ActiveNearEndEndSilenceMs,
        ActiveNearEndAudioDrainTimeoutMs = ActiveNearEndAudioDrainTimeoutMs,
        ActiveNearEndCooldownMs = ActiveNearEndCooldownMs,
        DecisionHistoryMs = DecisionHistoryMs,
        AcousticPathChangeGuardMs = AcousticPathChangeGuardMs,
        EnableLinearAecFrontend = EnableLinearAecFrontend,
        EnableLinearAecForSpeakerVerification = EnableLinearAecForSpeakerVerification,
        SpeakerFastConfirmThreshold = SpeakerFastConfirmThreshold,
        SpeakerFastConfirmMinHops = SpeakerFastConfirmMinHops,
        SpeakerSpeculativeDuckThreshold = SpeakerSpeculativeDuckThreshold,
        SpeakerImpostorRejectThreshold = SpeakerImpostorRejectThreshold,
        SpeakerImpostorRejectMinHops = SpeakerImpostorRejectMinHops,
        RenderAlignment = RenderAlignment?.Clone()!,
    };

    public static VoiceAssistantBargeInOptions ClonePublic(VoiceAssistantBargeInOptions source)
    {
        ArgumentNullException.ThrowIfNull(source);
        return new VoiceAssistantBargeInOptions
        {
            MinDurationMs = source.MinDurationMs,
            MinRms = source.MinRms,
            StartupGuardMs = source.StartupGuardMs,
            EnableSpeculativeDucking = source.EnableSpeculativeDucking,
            DtdModel = source.DtdModel is null ? null! : CloneModel(source.DtdModel),
        };
    }

    public static RenderAwareDtdOptions CloneModel(RenderAwareDtdOptions source) => new()
    {
        ModelPath = source.ModelPath,
        EnableSpeakerConditioning = source.EnableSpeakerConditioning,
        Threshold = source.Threshold,
        TargetThreshold = source.TargetThreshold,
        ThreadsNum = source.ThreadsNum,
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
